"""Project scorer authoring, inheritance and offline campaign materialization."""
import json
import subprocess
import sys
from pathlib import Path

import pytest
import test_onboarding_cli as onboarding
import yaml
from test_onboarding_cli import invoke, result_of

from bindocracy.launches.authoring import _evaluator_authoring_model, add_launch, load_launch
from bindocracy.onboarding.project import load_project
from bindocracy.onboarding.scorers import PRESETS, preset_settings
from bindocracy.onboarding.templates import generator_tools
from bindocracy.paths import DRIVER_ROOT
from bindocracy.tools import plugin_for

onboarded = onboarding.onboarded


def change(path, update):
    document = yaml.safe_load(path.read_text())
    update(document)
    path.write_text(yaml.safe_dump(document, sort_keys=False))


def make_campaign(project, tmp_path, name="screen"):
    directory = tmp_path / name
    result_of(invoke("new-campaign", directory, "--project", project, "--target", "target"))
    return directory


def register_scorer(project, assets):
    container = assets / "scorer.sif"
    container.write_bytes(b"\0" * 32 + b"SIF_MAGIC\0")
    weights = assets / "scorer-weights"
    weights.mkdir()
    wrapper = assets / "scorer-exec.sh"
    wrapper.write_text("#!/bin/sh\nexec singularity exec \"$@\"\n")
    runtime = {"container": str(container), "weights": str(weights),
               "exec_wrapper": str(wrapper), "scratch": str(assets / "scratch")}
    change(project / "bindocracy.yaml", lambda doc: doc["tools"].update(scorer={"runtime": runtime}))
    result_of(invoke("setup", "--project-dir", project))
    return runtime


def test_explicit_empty_project_tools_and_evaluator_only_setup(onboarded):
    project, assets = onboarded
    change(project / "bindocracy.yaml", lambda doc: doc.update(tools={}))
    result_of(invoke("setup", "--project-dir", project))
    assert load_project(project)[0].tools == {}
    runtime = register_scorer(project, assets)
    configured = load_project(project)[0]
    assert configured.tools == {"scorer": {"runtime": runtime}}
    assert "scorer" not in generator_tools() and "function" not in generator_tools()
    inventory = result_of(invoke("tools", "list", "--project", project))["installations"]
    assert inventory["scorer"]["configured"] is True


@pytest.mark.parametrize("preset", PRESETS)
def test_explicit_presets_can_be_authored_before_installation(onboarded, preset):
    project, _ = onboarded
    extra = ["--term", "confidence=-1"] if preset == "weighted-objective" else []
    result = result_of(invoke("add", "scorer", "review", "--project", project, "--preset", preset, *extra))
    saved = yaml.safe_load(Path(result["config"]).read_text())
    assert result["preset"] == preset and result["submitted"] is False
    assert saved["stage"] == "score" and "runtime" not in saved["settings"]
    if saved["tool"] == "function":
        if preset != "weighted-objective":
            assert saved["settings"]["builtin"] == preset
        assert saved["resources"]["gpus"] == 0
        assert saved["cluster"] == {"executor": "slurm", "account": "controller-account",
                                     "default_partition": "cpu"}
        assert not result["installation_issues"]
    else:
        protocol = saved["settings"].get("model", saved["settings"].get("protocol"))
        assert protocol["use_target_msa"] is False
        assert saved["resources"]["gpus"] == 1
        assert result["installation_issues"]
        if saved["tool"] == "scorer":
            assert saved["settings"]["save_structures"] is True


def test_preset_and_campaign_edits_are_independent_and_never_overwritten(onboarded, tmp_path):
    project, _ = onboarded
    authored = result_of(invoke("scorer-add", "boltz", "--project", project, "--preset", "boltz2-smoke"))
    preset = Path(authored["config"])
    change(preset, lambda doc: doc["settings"]["model"].update(sampling_steps=17, num_samples=2))
    first = make_campaign(project, tmp_path)
    result = result_of(invoke("score-run", "r0002", "--scorer", "boltz", "--directory", first, "--author-only"))
    config = Path(result["config"])
    assert result["created"] is True
    assert load_launch(first, "boltz").settings["model"]["sampling_steps"] == 17
    assert not list((first / "runs").iterdir())
    change(config, lambda doc: doc["settings"]["model"].update(seed=123))
    before = config.read_bytes()
    change(preset, lambda doc: doc["settings"]["model"].update(sampling_steps=31))
    reused = result_of(invoke("score-run", "r0002", "--scorer", "boltz", "--directory", first, "--author-only"))
    assert reused["created"] is False and config.read_bytes() == before
    second = make_campaign(project, tmp_path, "second")
    result_of(invoke("score-run", "r0002", "--scorer", "boltz", "--directory", second, "--author-only"))
    assert load_launch(second, "boltz").settings["model"]["sampling_steps"] == 31
    assert load_launch(first, "boltz").settings["model"]["seed"] == 123


def test_assets_registered_after_campaign_and_preset_creation_are_inherited(onboarded, tmp_path):
    project, assets = onboarded
    campaign = make_campaign(project, tmp_path)
    authored = result_of(invoke("add", "scorer", "boltz", "--project", project, "--preset", "boltz2-smoke"))
    preset = Path(authored["config"])
    before = preset.read_bytes()
    result = result_of(invoke("score-run", "r0002", "--scorer", "boltz", "--directory", campaign, "--author-only"))
    launch_path = Path(result["config"])
    launch_before = launch_path.read_bytes()
    runtime = register_scorer(project, assets)
    assert load_launch(campaign, "boltz").settings["runtime"] == runtime
    assert launch_path.read_bytes() == launch_before and preset.read_bytes() == before
    assert not (campaign / "runs/r0001").exists()


def test_explicit_preset_paths_override_registered_assets_and_resolve_locally(onboarded, tmp_path):
    project, assets = onboarded
    runtime = register_scorer(project, assets)
    imported = tmp_path / "protocol.yaml"
    _, settings = preset_settings("boltz2-smoke")
    imported.write_text(yaml.safe_dump({"tool": "scorer", **settings, "runtime": {"weights": "my-weights"}}))
    authored = result_of(invoke("add", "scorer", "custom", "--project", project, "--config", imported))
    saved = yaml.safe_load(Path(authored["config"]).read_text())
    assert saved["settings"]["runtime"] == {"weights": str(tmp_path / "my-weights")}
    campaign = make_campaign(project, tmp_path)
    result_of(invoke("score-run", "r0002", "--scorer", "custom", "--directory", campaign, "--author-only"))
    actual = load_launch(campaign, "custom").settings["runtime"]
    assert actual == {**runtime, "weights": str(tmp_path / "my-weights")}


def test_explicit_launch_import_uses_inherited_runtime_and_builtin_driver(onboarded, tmp_path):
    project, assets = onboarded
    runtime = register_scorer(project, assets)
    campaign = make_campaign(project, tmp_path)
    imported = tmp_path / "protocol.yaml"
    _, settings = preset_settings("boltz2-smoke")
    imported.write_text(yaml.safe_dump({"schema_version": 1, "tool": "scorer", "name": "custom", **settings}))
    add_launch(campaign, "explicit", "scorer", config=imported)
    actual = load_launch(campaign, "explicit").settings
    assert {key: actual["runtime"][key] for key in runtime} == runtime
    assert actual["driver"]["script"] == str(DRIVER_ROOT / "scorer/score_designs.py")
    assert actual["model"]["sampling_steps"] == 25


@pytest.mark.parametrize("kind", ["directory", "file", "symlink"])
def test_existing_project_scorer_is_never_replaced(onboarded, tmp_path, kind):
    project, _ = onboarded
    path = project / "scorers" / "mine"
    path.parent.mkdir()
    if kind == "directory":
        path.mkdir()
        sentinel = path / "config.yaml"
        sentinel.write_text("user edits")
    elif kind == "file":
        sentinel = path
        sentinel.write_text("user edits")
    else:
        sentinel = tmp_path / "user.yaml"
        sentinel.write_text("user edits")
        path.symlink_to(sentinel)
    result = invoke("add", "scorer", "mine", "--project", project, "--preset", "sequence")
    assert result.exit_code == 2 and sentinel.read_text() == "user edits"


@pytest.mark.parametrize("options,fragment", [
    (["--preset", "boltz2-smoke", "--gpus", "0"], "requires at least one GPU"),
    (["--preset", "boltz2-smoke", "--gpus", "3"], "max_total_gpus"),
    ([], "Choose exactly one"),
])
def test_invalid_scorer_resources_or_missing_protocol_publish_nothing(onboarded, options, fragment):
    project, _ = onboarded
    result = invoke("add", "scorer", "invalid", "--project", project, *options)
    assert result.exit_code == 2 and fragment in json.loads(result.stderr)["error"]["message"]
    assert not (project / "scorers/invalid").exists()


def test_missing_scientific_knob_is_not_treated_as_missing_installation(onboarded, tmp_path):
    project, _ = onboarded
    _, settings = preset_settings("boltz2-smoke")
    del settings["model"]["recycling_steps"]
    config = tmp_path / "invalid.yaml"
    config.write_text(yaml.safe_dump({"tool": "scorer", **settings}))
    result = invoke("add", "scorer", "invalid", "--project", project, "--config", config)
    assert result.exit_code == 2 and "recycling_steps" in json.loads(result.stderr)["error"]["message"]
    assert not (project / "scorers/invalid").exists()


def test_edited_campaign_gpu_resources_cannot_freeze_cpu_structural_run(onboarded, tmp_path):
    project, _ = onboarded
    campaign = make_campaign(project, tmp_path)
    authored = result_of(invoke("add", "scorer", "boltz", "--project", project, "--preset", "boltz2-smoke"))
    change(Path(authored["config"]), lambda doc: doc["resources"].update(gpus=0))
    failed = invoke("score-run", "r0002", "--scorer", "boltz", "--directory", campaign, "--author-only")
    assert failed.exit_code == 2 and "GPU" in json.loads(failed.stderr)["error"]["message"]
    assert not (campaign / "launches/boltz").exists()


@pytest.mark.parametrize("tool,preset,runtime", [
    ("scorer", "boltz2-smoke", {"container": "/image", "weights": "/weights", "exec_wrapper": "/exec", "scratch": "/tmp/work"}),
    ("chai1", "chai1-smoke", {"container": "/image", "scratch": "/tmp/work"}),
    ("of3_upstream", "of3-upstream-smoke", {"container": "/image", "checkpoint": "/weights", "work_root": "/tmp/work"}),
    ("af3", None, {"container": "/image", "model_dir": "/weights", "work_root": "/tmp/work"}),
])
def test_builtin_structural_drivers_are_discoverable_and_standalone(tool, preset, runtime, tmp_path):
    if preset is None:
        settings = {"protocol": {"num_trunk_recycles": 3, "num_diffn_timesteps": 200,
                                 "num_diffn_samples": 1, "use_target_msa": False}, "sharding": {"jobs": 1}}
    else:
        _, settings = preset_settings(preset)
    model = _evaluator_authoring_model(plugin_for(tool).config_type).model_validate({
        "schema_version": 1, "tool": tool, "name": "default-driver", **settings, "runtime": runtime,
        "resources": {"gpus": 1, "cpus": 1, "memory_gb": 1, "walltime": "00:01:00"},
    })
    driver = model.driver_script
    assert driver.is_relative_to(DRIVER_ROOT) and driver.is_file()
    result = subprocess.run([sys.executable, str(driver), "--help"], cwd=tmp_path,
                            capture_output=True, text=True, timeout=10, check=False)
    assert result.returncode == 0, result.stderr
    assert "--design-set" in result.stdout
