"""Installer edges only: no network, container builds or model execution."""
import hashlib
import json
import re
import shutil
from pathlib import Path

import pytest
import yaml
from conftest import write_genie3_configs
from pydantic import ValidationError

from bindocracy.config.preflight import ConfigPreflightError
from bindocracy.paths import PACKAGE_ROOT, bundled_asset
from bindocracy.provisioning import install
from bindocracy.provisioning.schema import load_recipe
from bindocracy.tools import launch_spec, load_configs, plan

RECIPES = PACKAGE_ROOT / "provisioning" / "recipes"
OVERLAYS = ("jax_plugin_overlay", "cudnn_overlay", "cuda_nvcc_overlay")
SIF = bytes(32) + b"SIF_MAGIC\0fixture-only"


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project with spaces"
    root.mkdir()
    config = root / "bindocracy.yaml"
    config.write_text(yaml.safe_dump({
        "schema_version": 1, "project_dir": str(root), "images_dir": str(tmp_path / "images"),
        "cluster": {"executor": "slurm", "account": "workers", "default_partition": "gpu"},
        "site": {"controller": {"account": "controllers", "partition": "cpu", "cpus": 1,
                                "memory_gb": 2, "walltime": "00:10:00", "gpus": 0},
                 "max_workers": 1, "max_total_gpus": 1},
        "resources": {"gpus": 1, "cpus": 4, "memory_gb": 32, "walltime": "00:30:00"},
        "tools": {},
    }))
    return config


@pytest.mark.parametrize("recipe_id", ["bindcraft2-cu13", "freebindcraft-cu12", "genie3-cu12"])
def test_install_needs_no_legacy_tree_or_external_companions(project, tmp_path, monkeypatch, recipe_id):
    """A clean project gets all companions from the package, even outside its cwd."""
    recipe = load_recipe(RECIPES / f"{recipe_id}.yaml")
    built = []

    def build(asset, destination, **kwargs):
        built.append(asset.id)
        destination.write_bytes(SIF)
        return hashlib.sha256(SIF).hexdigest()

    monkeypatch.setattr(install, "build", build)
    monkeypatch.chdir(tmp_path)
    options = {"project_path": project, "local_assets": {}, "text_settings": {}, "accept_license": True,
               "allow_build": True, "local_build": True}
    result = install.provision(recipe, **options)
    settings = yaml.safe_load(project.read_text())["tools"][recipe.tool]
    assert Path(settings["runtime"]["container"]).read_bytes() == SIF
    receipt = json.loads(Path(result["receipt"]).read_text())
    for asset in recipe.assets:
        if asset.type == "local":
            path = bundled_asset(asset.bundled)
            assert Path(result["assets"][asset.id]) == path
            assert receipt["companion_sha256"][asset.id] == hashlib.sha256(path.read_bytes()).hexdigest()
    if recipe.tool == "genie3":
        assert not set(OVERLAYS).intersection(settings["runtime"])
    assert install.provision(recipe, **options)["reused"]
    assert built == ["image"]
    assert result["runtime_qualified"] is False


def test_bindcraft_hosting_terms_are_required_before_any_build(project, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("A build must not start without license acceptance")

    monkeypatch.setattr(install, "build", forbidden)
    recipe = load_recipe(RECIPES / "bindcraft2-cu13.yaml")
    before = project.read_bytes()
    with pytest.raises(ValueError, match="License acceptance required.*Hosting-Restricted"):
        install.provision(recipe, project_path=project, local_assets={}, text_settings={},
                          allow_build=True, local_build=True)
    assert project.read_bytes() == before


def test_self_contained_genie_image_preserves_internal_cuda_environment(tmp_path, monkeypatch):
    general, model = write_genie3_configs(tmp_path)
    document = yaml.safe_load(model.read_text())
    for key in OVERLAYS:
        document["runtime"].pop(key)
    model.write_text(yaml.safe_dump(document))
    shutil.rmtree(tmp_path / "overlays")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")

    loaded = load_configs(general, model)
    manifest = plan(loaded, tmp_path / "run")
    spec = launch_spec(manifest, 0)
    assert manifest.workflow["jax_overlays"] == {}
    assert spec.env["SINGULARITYENV_JAX_PLATFORMS"] == "cuda"
    assert spec.env["SINGULARITYENV_CUDA_VISIBLE_DEVICES"] == "2"
    for name in ("PYTHONPATH", "LD_LIBRARY_PATH", "XLA_FLAGS", "PATH"):
        assert f"SINGULARITYENV_{name}" not in spec.env
    assert "None" not in spec.env.values()


@pytest.mark.parametrize("mask", range(1, 7))
def test_partial_legacy_genie_overlays_cannot_be_mistaken_for_self_contained(tmp_path, mask):
    general, model = write_genie3_configs(tmp_path)
    document = yaml.safe_load(model.read_text())
    for index, key in enumerate(OVERLAYS):
        if not mask & (1 << index):
            document["runtime"].pop(key)
    model.write_text(yaml.safe_dump(document))
    with pytest.raises(ValidationError, match="all three paths"):
        load_configs(general, model)


@pytest.mark.parametrize("key,marker", [
    ("jax_plugin_overlay", "jax_plugins"),
    ("cudnn_overlay", "libcudnn.so.9"),
    ("cuda_nvcc_overlay", "bin/ptxas"),
])
def test_optional_genie_overlays_still_reject_missing_marker(tmp_path, key, marker):
    general, model = write_genie3_configs(tmp_path)
    document = yaml.safe_load(model.read_text())
    path = Path(document["runtime"][key]) / marker
    if path.is_dir():
        path.rmdir()
    else:
        path.unlink()
    with pytest.raises(ConfigPreflightError, match="CUDA overlays are incomplete"):
        load_configs(general, model)


def test_freebindcraft_patch_keeps_failed_prediction_without_relaxing_it(tmp_path):
    """Execute only the recipe's file patch, then exercise its output behavior."""
    recipe = load_recipe(RECIPES / "freebindcraft-cu12.yaml")
    definition = recipe.assets[0].definition_contents
    patch = re.search(r"python - <<'PY'\n(.*?)\nPY\n", definition, re.DOTALL).group(1)
    functions = tmp_path / "functions"
    functions.mkdir()
    source = functions / "colabdesign_utils.py"
    source.write_text('''import os

def predict(pass_af2_filters, complex_pdb, pr_relax):
    for model_num in range(1):
        if pass_af2_filters:
            pr_relax(complex_pdb)
        else:
            if os.path.exists(complex_pdb):
                os.remove(complex_pdb)
''')
    (tmp_path / "bindcraft.py").write_text(
        "filters = dict(default='./settings_filters/default.json')\n"
        "advanced = dict(default='./settings_advanced/default.json')\n"
    )
    exec(compile(patch.replace("/opt/freebindcraft", str(tmp_path)), "recipe-patch", "exec"), {})  # noqa: S102 — trusted recipe patch, isolated fixture
    namespace = {}
    exec(compile(source.read_text(), str(source), "exec"), namespace)  # noqa: S102 — execute the patched fixture to verify behavior
    prediction = tmp_path / "complex.pdb"
    prediction.write_bytes(b"exact prediction evidence")
    relaxed = []
    namespace["predict"](False, str(prediction), relaxed.append)
    assert prediction.read_bytes() == b"exact prediction evidence"
    assert relaxed == []
    namespace["predict"](True, str(prediction), relaxed.append)
    assert relaxed == [str(prediction)]
