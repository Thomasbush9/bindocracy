"""User-facing setup paths; unit assets never masquerade as runtime qualification."""
import copy
import json
from pathlib import Path

import pytest
import yaml
from test_provisioning import SIF, mock_download
from test_provisioning import project as project  # noqa: PLC0414 -- expose pytest fixture
from test_provisioning import recipe_data as recipe_data  # noqa: PLC0414 -- expose pytest fixture
from typer.testing import CliRunner

from bindocracy.cli import app
from bindocracy.provisioning.cli import _recipe


def invoke(*args):
    return CliRunner().invoke(app, ["--json", *map(str, args)])


def result_of(response):
    assert response.exit_code == 0, response.output
    return json.loads(response.stdout)["result"]


def rfd4_assets(root):
    root.mkdir()
    (root / "rfd4_proteina.sif").write_bytes(SIF)
    weights = root / "weights"
    weights.mkdir()
    (weights / "config.json").write_text("{}")
    (weights / "model.safetensors").write_bytes(b"unit fixture, not model weights")
    return root


@pytest.mark.parametrize("source", ["repository", "previous-project", "managed-root"])
def test_setup_links_without_copying_and_records_bundled_adapter(project, tmp_path, source):
    shared = rfd4_assets(tmp_path / "shared")
    revision = "a" * 40
    image, weights = shared / "rfd4_proteina.sif", shared / "weights"
    extra = []
    if source == "previous-project":
        previous = yaml.safe_load(project.read_text())
        previous.update(project_dir=str(shared), images_dir=str(shared), tools={"rfd4_proteina": {
            "runtime": {"container": str(image), "checkpoint_dir": str(weights), "checkpoint_revision": revision}}})
        (shared / "bindocracy.yaml").write_text(yaml.safe_dump(previous))
    elif source == "managed-root":
        content = tmp_path / "managed/.bindocracy-installed/rfd4-cu13-test/content"
        content.parent.mkdir(parents=True)
        shared.rename(content)
        image, weights = content / image.name, content / weights.name
        recipe = _recipe("rfd4-cu13")
        revision = recipe.settings["runtime.checkpoint_revision"]
        (content / "installation.json").write_text(json.dumps({"recipe": recipe.model_dump(mode="json"), "local_assets": {}}))
        shared = tmp_path / "managed"
    else:
        extra = ["--set", f"runtime.checkpoint_revision={revision}"]
    args = ["setup", "--project-dir", project.parent, "--link", "rfd4-local", "--directory", shared, *extra]
    first = result_of(invoke(*args))
    second = result_of(invoke(*args))
    assert first["tools"] == second["tools"] == ["rfd4_proteina"]
    runtime = yaml.safe_load(project.read_text())["tools"]["rfd4_proteina"]["runtime"]
    assert runtime["container"] == str(image)
    assert runtime["checkpoint_dir"] == str(weights)
    assert runtime["checkpoint_revision"] == revision
    assert not (Path(first["images_dir"]) / ".bindocracy-installed").exists()
    receipt = json.loads((project.parent / ".bindocracy/tool-installations/rfd4_proteina.json").read_text())
    assert receipt["registration"]["adapter"]["kind"] == "bundled"
    assert receipt["registration"]["assets"]["image"] == str(image)
    assert receipt["registration"]["runtime_qualified"] is False


def test_setup_installs_download_recipe_into_selected_new_directory(project, recipe_data, tmp_path, monkeypatch):
    calls = mock_download(monkeypatch)
    recipe = tmp_path / "download.yaml"
    recipe.write_text(yaml.safe_dump(recipe_data))
    root = tmp_path / "new storage"
    args = ["setup", "--project-dir", project.parent, "--install", recipe, "--root", root]
    first = result_of(invoke(*args))
    again = result_of(invoke(*args))
    image = root / "boltzgen-test-1/content/images/model.sif"
    assert image.read_bytes() == SIF
    assert first["tools"] == ["boltzgen"]
    assert again["installations"][0]["reused"] and len(calls) == 1
    assert yaml.safe_load(project.read_text())["tools"]["boltzgen"]["runtime"]["container"] == str(image)


def test_setup_never_installs_without_required_license_or_build_approval(project, recipe_data, tmp_path, monkeypatch):
    calls = mock_download(monkeypatch)
    before = project.read_bytes()
    recipe = tmp_path / "license.yaml"
    recipe_data["license"]["acceptance_required"] = True
    recipe.write_text(yaml.safe_dump(recipe_data))
    denied = invoke("setup", "--project-dir", project.parent, "--install", recipe)
    assert denied.exit_code != 0 and "License acceptance" in denied.stderr
    assert calls == [] and project.read_bytes() == before
    build = invoke("setup", "--project-dir", project.parent, "--install", "rfd4-cu13")
    assert build.exit_code != 0 and "--allow-build" in build.stderr
    assert not (project.parent / ".bindocracy/installations").exists()
    assert project.read_bytes() == before


@pytest.mark.parametrize("selection", [
    ["--link", "rfd4-local", "--install", "rfd4-cu13"],
    ["--install", "missing-recipe"],
    ["--install", "rfd4-local"],
])
def test_invalid_store_selections_do_not_change_existing_project(project, selection):
    before = project.read_bytes()
    response = invoke("setup", "--project-dir", project.parent, *selection)
    assert response.exit_code != 0
    assert project.read_bytes() == before


def test_interactive_setup_resolves_repository_paths_and_missing_metadata(project, tmp_path, monkeypatch):
    shared = rfd4_assets(tmp_path / "repository")
    (shared / "rfd4-proteina-cu13.sif").write_bytes(SIF + b"other")
    monkeypatch.setattr("bindocracy.onboarding.cli.can_prompt", lambda: True)
    response = CliRunner().invoke(app, ["setup", "--project-dir", str(project.parent)], input=(
        f"link\nrfd4-local\n{shared}\n{shared / 'rfd4_proteina.sif'}\n{'a' * 40}\ndone\n"
    ))
    assert response.exit_code == 0, response.output
    assert "multiple installations" in response.stdout
    assert "paths validated; GPU execution not tested" in response.stdout
    runtime = yaml.safe_load(project.read_text())["tools"]["rfd4_proteina"]["runtime"]
    assert runtime["container"] == str(shared / "rfd4_proteina.sif")
    assert runtime["checkpoint_revision"] == "a" * 40


def test_interactive_install_decline_does_not_download(project, recipe_data, tmp_path, monkeypatch):
    calls = mock_download(monkeypatch)
    monkeypatch.setattr("bindocracy.onboarding.cli.can_prompt", lambda: True)
    response = CliRunner().invoke(app, ["setup", "--project-dir", str(project.parent), "--install", "rfd4-cu13"], input="n\n")
    assert response.exit_code == 0, response.output
    assert "Skipped; build not approved" in response.stdout
    assert calls == [] and yaml.safe_load(project.read_text())["tools"] == {}


def test_managed_ambiguity_requires_explicit_assets_without_mixing_revisions(project, tmp_path):
    from bindocracy.provisioning.discovery import discover_assets

    root = tmp_path / "shared"
    recipe = _recipe("rfd4-cu13")
    contents = []
    for index in range(2):
        content = root / f".bindocracy-installed/version-{index}/content"
        content.parent.mkdir(parents=True)
        rfd4_assets(content)
        data = copy.deepcopy(recipe.model_dump(mode="json"))
        data["settings"]["runtime.checkpoint_revision"] = str(index) * 40
        (content / "installation.json").write_text(json.dumps({"recipe": data, "local_assets": {}}))
        contents.append(content)
    with pytest.raises(ValueError, match="ambiguous"):
        discover_assets(_recipe("rfd4-local"), root, {})
    assets, settings = discover_assets(_recipe("rfd4-local"), root, {
        "image": contents[1] / "rfd4_proteina.sif", "weights": contents[1] / "weights"})
    assert settings["runtime.checkpoint_revision"] == "1" * 40
    assert assets["weights"] == contents[1] / "weights"
    _, mixed = discover_assets(_recipe("rfd4-local"), root, {
        "image": contents[0] / "rfd4_proteina.sif", "weights": contents[1] / "weights"})
    assert "runtime.checkpoint_revision" not in mixed


def test_missing_and_malformed_assets_fail_without_registration(project, tmp_path):
    shared = rfd4_assets(tmp_path / "broken")
    image = shared / "rfd4_proteina.sif"
    before = project.read_bytes()
    args = ["setup", "--project-dir", project.parent, "--link", "rfd4-local", "--directory", shared,
            "--set", f"runtime.checkpoint_revision={'a' * 40}"]
    image.write_bytes(b"not a container")
    bad = invoke(*args)
    assert bad.exit_code != 0 and "SIF" in bad.stderr
    image.unlink()
    missing = invoke(*args)
    assert missing.exit_code != 0 and "not found" in missing.stderr
    assert project.read_bytes() == before
