"""Source recipes must register usable generators without a legacy checkout."""
from pathlib import Path

import pytest
import yaml
from test_generator_templates import RESOURCES, make_target, materialize, preflight
from test_provisioning import SIF
from test_provisioning import project as project  # noqa: PLC0414

from bindocracy.onboarding.project import load_project
from bindocracy.onboarding.templates import render_template
from bindocracy.provisioning.install import provision
from bindocracy.provisioning.schema import load_recipe

RECIPES = Path(__file__).resolve().parents[1] / "src/bindocracy/provisioning/recipes"
TOOLS = ("boltzgen", "pxdesign", "protein_hunter", "proteina_complexa")


@pytest.mark.parametrize("tool", TOOLS)
def test_linked_source_recipe_authors_executable_inputs_outside_checkout(
    project, tmp_path, monkeypatch, tool,
):
    """A source-built image can be registered with no site paths or extra files."""
    recipe = load_recipe(RECIPES / f"{tool}-source.yaml")
    image = tmp_path / "shared images" / f"{tool}.sif"
    image.parent.mkdir()
    image.write_bytes(SIF)
    unrelated = tmp_path / "unrelated working directory"
    unrelated.mkdir()
    monkeypatch.chdir(unrelated)

    # Reinstalling a runtime must not overwrite the project's scientific choices.
    document = yaml.safe_load(project.read_text())
    document["tools"][tool] = {"sampling": {"jobs": 3}}
    project.write_text(yaml.safe_dump(document))
    result = provision(
        recipe, project_path=project, local_assets={"image": image},
        text_settings={}, link_only=True, accept_license=True,
    )
    loaded, _ = load_project(project)
    settings = loaded.tools[tool]
    target = make_target(tmp_path)
    campaign = tmp_path / "new campaign"
    config, files, _ = render_template(tool, target, settings, campaign, RESOURCES, 12)
    materialize(campaign, files)
    checked = preflight(tool, target, config)

    assert checked.target_length == 6
    assert config["sampling"]["jobs"] == 3
    assert Path(config["runtime"]["container"]) == image
    assert not result["runtime_qualified"]
    if tool == "protein_hunter":
        # The required offline-MSA companion is supplied by the installation,
        # not discovered relative to CWD or an old user's project.
        driver = Path(config["driver"]["script"])
        assert driver.is_file() and driver == Path(result["assets"]["driver"])
        assert checked.contact_residues == "2,5"
    elif tool == "pxdesign":
        assert checked.binder_length == 12
        assert checked.hotspots == (2, 5)
        assert (campaign / "pxdesign/msa/non_pairing.a3m").read_text() == target.msa.read_text()
    elif tool == "proteina_complexa":
        assert checked.hotspots == target.hotspots


@pytest.mark.parametrize("tool", TOOLS)
def test_source_recipe_requires_build_consent_before_creating_installation(project, tool):
    """Selecting a source recipe cannot execute trusted build code implicitly."""
    recipe = load_recipe(RECIPES / f"{tool}-source.yaml")
    before = project.read_bytes()
    loaded, _ = load_project(project)
    with pytest.raises(ValueError, match="--allow-build"):
        provision(
            recipe, project_path=project, local_assets={}, text_settings={},
            accept_license=True, local_build=True,
        )
    assert project.read_bytes() == before
    assert not list(loaded.images_dir.iterdir())


def test_complexa_license_refusal_preserves_image_and_project(project, tmp_path):
    """A linked existing image does not implicitly accept NVIDIA model terms."""
    recipe = load_recipe(RECIPES / "proteina_complexa-source.yaml")
    image = tmp_path / "authorized locally.sif"
    image.write_bytes(SIF)
    before = project.read_bytes()
    with pytest.raises(ValueError, match="License acceptance required"):
        provision(
            recipe, project_path=project, local_assets={"image": image},
            text_settings={}, link_only=True,
        )
    assert project.read_bytes() == before
    assert image.read_bytes() == SIF
    loaded, _ = load_project(project)
    assert not list(loaded.images_dir.iterdir())
