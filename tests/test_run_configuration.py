"""Editable authoring round trips and native budgets, without scheduler calls."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import test_launch_execution as fixtures
import yaml
from test_bindcraft2_launch import setting
from test_generator_templates import make_target, settings_for
from test_launch_execution import change
from test_pxdesign_launch import flag

from bindocracy.launches.authoring import load_campaign
from bindocracy.launches.execution import _materialize, prepare_launch
from bindocracy.launches.run_configuration import (
    new_configuration,
    read_configuration,
    save_configuration,
)
from bindocracy.launches.runs import load_run, new_run
from bindocracy.runs.designset import DesignSet
from bindocracy.runs.manifest import RunManifest
from bindocracy.tools import launch_spec, plugin_for

campaign = fixtures.campaign
onboarded = fixtures.onboarded


@pytest.fixture
def native_campaign(campaign, tmp_path):
    assets = tmp_path / "native-assets"
    assets.mkdir()
    target = make_target(assets)
    tools = {tool: settings_for(tool, assets) for tool in ("bindcraft2", "pxdesign")}
    for settings in tools.values():
        Path(settings["runtime"]["container"]).write_bytes(b"\0" * 32 + b"SIF_MAGIC\0")
    tools["bindcraft2"]["resources"] = {"cpus": 6, "memory_gb": 72, "walltime": "00:50:00"}
    change(campaign / "campaign.yaml", lambda raw: raw.update(target=target.model_dump(mode="json"), tools=tools))
    return campaign


def draft(root, name="draft"):
    return new_configuration(root, name, generators=["rfd4_proteina"], scorers=["sequence"], binder_length=12)


def contents(base):
    return {str(path.relative_to(base)): path.read_bytes() for path in base.rglob("*") if path.is_file()}


def test_defaults_expose_native_science_before_preflight(native_campaign, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("Opening the editor must not run launch preflight")

    monkeypatch.setattr(type(plugin_for("bindcraft2")), "preflight", refuse)
    monkeypatch.setattr(type(plugin_for("pxdesign")), "preflight", refuse)
    change(native_campaign / "campaign.yaml", lambda raw: raw["tools"]["pxdesign"].update(
        sampling={"diffusion_steps": -1}, resources={"gpus": 9},
    ))
    raw = new_configuration(native_campaign, "preview", generators=["bindcraft2", "pxdesign"],
                            scorers=["sequence", "af2-smoke"], binder_length=12)
    bc, px = (raw["generators"][tool] for tool in ("bindcraft2", "pxdesign"))
    assert bc["resources"]["cpus"] == 6
    assert px["settings"]["sampling"]["diffusion_steps"] == -1
    assert px["settings"]["sampling"]["eta_type"] == "piecewise_65"
    assert px["resources"]["gpus"] == 9
    assert raw["scorers"]["af2-smoke"]["settings"]["model"]["recycling_steps"] == 3
    assert raw["scorers"]["sequence"]["resources"]["gpus"] == 0
    assert not (native_campaign / "runs/preview").exists()
    assert "bindocracy-editor-" not in yaml.safe_dump(raw)


def test_stage_settings_survive_native_preparation(native_campaign, tmp_path, write_design_set):
    raw = new_configuration(native_campaign, "distinct", generators=["bindcraft2", "pxdesign"],
                            scorers=["sequence"], binder_length=12)
    bc, px = (raw["generators"][tool] for tool in ("bindcraft2", "pxdesign"))
    bc["resources"].update(cpus=3, memory_gb=48, gpus=1, walltime="00:13:00")
    px["resources"].update(cpus=7, memory_gb=96, gpus=2, walltime="00:29:00")
    bc["settings"]["sampling"].update(jobs=2, designs_per_job=3, max_trajectories=17, seed_base=51)
    bc["settings"]["settings"] = {"contents": {"min_hotspot_contact_final": 0.75}}
    px["settings"]["sampling"].update(jobs=3, designs_per_job=7, diffusion_steps=73, preset="extended", seed_base=91)
    bc["hotspots"], px["hotspots"] = ["A2"], ["A5"]
    bc["cluster"].update(account="bc-account", default_partition="bc-gpu")
    px["cluster"].update(account="px-account", default_partition="px-gpu")
    score = raw["scorers"]["sequence"]
    score["resources"].update(cpus=2, memory_gb=5, walltime="00:07:00")
    score["cluster"].update(account="score-account", default_partition="cpu")
    raw["orchestration"].update(concurrency=1, poll_seconds=19)
    save_configuration(native_campaign, "distinct", raw)
    reopened = read_configuration(native_campaign, "distinct")
    _, _, _, document, launches = load_run(native_campaign, "distinct")
    assert document.orchestration["poll_seconds"] == 19
    assert document.orchestration["concurrency"] == 1
    for role in ("generators", "scorers"):
        for label, expected in raw[role].items():
            actual = reopened[role][label]
            assert actual["resources"] == expected["resources"]
            assert actual["cluster"] == expected["cluster"]
            assert actual["hotspots"] == expected["hotspots"]
    assert reopened["generators"]["bindcraft2"]["settings"]["settings"]["contents"]["min_hotspot_contact_final"] == 0.75
    assert "bindocracy-" not in " ".join(
        str(value) for tool in reopened["generators"].values() for value in tool["settings"].get("spec", {}).values()
    )
    for label, expected in (("bindcraft2", bc), ("pxdesign", px)):
        record = prepare_launch(native_campaign, label, launch_override=launches[label])
        inputs = Path(record["launch_config"]).parent
        model = yaml.safe_load((inputs / "model.yaml").read_text())
        general = yaml.safe_load((inputs / "general.yaml").read_text())
        assert model["resources"] == expected["resources"]
        assert model["sampling"] == expected["settings"]["sampling"]
        assert general["cluster"] == expected["cluster"]
        assert general["target"]["hotspots"] == expected["hotspots"]
        manifest = RunManifest.read(Path(record["result_directory"]) / "run.json")
        argv = launch_spec(manifest, 0).argv
        if label == "bindcraft2":
            assert setting(argv, "number_of_final_designs") == "3"
            assert setting(argv, "max_trajectories") == "17"
            assert setting(argv, "campaign_seed") == "51"
        else:
            assert flag(argv, "--N_sample") == "7"
            assert flag(argv, "--N_step") == "73"
            assert flag(argv, "--preset") == "extended"
    selection = DesignSet.model_validate_json(write_design_set(["ACDEFG"]).read_text())
    campaign_document, _ = load_campaign(native_campaign)
    scoring_inputs = tmp_path / "scoring-inputs"
    _materialize(campaign_document, native_campaign, launches["sequence"], scoring_inputs, None,
                 selection=selection, validate=False)
    scoring = yaml.safe_load((scoring_inputs / "model.yaml").read_text())
    assert scoring["resources"] == score["resources"]
    assert scoring["builtin"] == "sequence"
    assert not (native_campaign / "runs/distinct/execution.json").exists()


def test_edit_persists_and_preserves_unrelated_files(campaign):
    save_configuration(campaign, "draft", draft(campaign))
    base = campaign / "runs/draft"
    (base / "notes.txt").write_text("keep this user file\n")
    original = read_configuration(campaign, "draft")
    updated = copy.deepcopy(original)
    updated["enabled"] = False
    updated["generators"]["rfd4_proteina"]["resources"].update(cpus=3, walltime="00:17:00")
    updated["generators"]["rfd4_proteina"]["settings"]["sampling"].update(seed_base=43)
    updated["orchestration"]["poll_seconds"] = 23
    result = save_configuration(campaign, "draft", updated, original=original)
    assert result["state"] == "DISABLED" and result["submitted"] is False
    reopened = read_configuration(campaign, "draft")
    assert {key: value for key, value in reopened.items() if key != "orchestration"} == {
        key: value for key, value in updated.items() if key != "orchestration"
    }
    assert reopened["orchestration"]["poll_seconds"] == 23
    assert reopened["orchestration"]["deadline_mode"] == "auto"
    assert reopened["orchestration"]["deadline_seconds"] != original["orchestration"]["deadline_seconds"]
    assert (base / "notes.txt").read_text() == "keep this user file\n"
    assert not (base / "execution.json").exists()
    assert not (campaign / "pipelines").exists()


@pytest.mark.parametrize("failure", ["stale", "invalid", "executed", "failed", "receipt-symlink", "tool-symlink", "collision"])
def test_rejected_edit_leaves_every_file_untouched(campaign, tmp_path, failure):
    save_configuration(campaign, "draft", draft(campaign))
    original = read_configuration(campaign, "draft")
    updated = copy.deepcopy(original)
    updated["enabled"] = False
    base = campaign / "runs/draft"
    if failure == "stale":
        change(base / "rfd4_proteina.yaml", lambda raw: raw["resources"].update(cpus=4))
    elif failure == "invalid":
        updated["generators"]["rfd4_proteina"]["settings"]["sampling"]["jobs"] = 0
    elif failure in {"executed", "failed"}:
        (base / "execution.json").write_text(json.dumps({"state": "FAILED" if failure == "failed" else "RUNNING"}))
    elif failure == "receipt-symlink":
        (base / "execution.json").symlink_to(tmp_path / "absent")
    elif failure == "tool-symlink":
        target = tmp_path / "original.yaml"
        target.write_bytes((base / "rfd4_proteina.yaml").read_bytes())
        (base / "rfd4_proteina.yaml").unlink()
        (base / "rfd4_proteina.yaml").symlink_to(target)
    else:
        updated["generators"]["extra"] = copy.deepcopy(updated["generators"]["rfd4_proteina"])
        updated["orchestration"].pop("stages")
        (base / "extra.yaml").write_text("unrelated: true\n")
    before = contents(base)
    with pytest.raises(ValueError):
        save_configuration(campaign, "draft", updated, original=original)
    assert contents(base) == before
    if failure in {"executed", "failed", "receipt-symlink"}:
        with pytest.raises(ValueError, match="cannot be edited"):
            read_configuration(campaign, "draft")


@pytest.mark.parametrize("from_file", [False, True])
def test_relative_paths_keep_the_document_that_supplied_them(campaign, tmp_path, from_file):
    save_configuration(campaign, "draft", draft(campaign))
    original = read_configuration(campaign, "draft")
    updated = copy.deepcopy(original)
    base = tmp_path / "import" if from_file else campaign
    base.mkdir(exist_ok=True)
    script = base / "measure.py"
    script.write_text("def evaluate(candidate):\n    return {'value': 1.0}\n")
    score = updated["scorers"]["sequence"]
    score["settings"] = {"function": {"name": "custom", "script": "measure.py", "inputs": ["sequence"],
                                       "metrics": {"value": {"direction": "max"}}}}
    if from_file:
        scorer_file = base / "score.yaml"
        scorer_file.write_text(yaml.safe_dump(score))
        updated["scorers"]["sequence"] = "score.yaml"
        source = base / "edit.yaml"
        source.write_text(yaml.safe_dump(updated))
    else:
        source = updated
    save_configuration(campaign, "draft", source, original=original)
    reopened = read_configuration(campaign, "draft")
    assert reopened["scorers"]["sequence"]["settings"]["function"]["script"] == str(script)
    assert "bindocracy-run-tool-" not in yaml.safe_dump(reopened)


def test_creation_rejects_existing_run_and_symlink_directory(campaign, tmp_path):
    raw = draft(campaign)
    new_run(campaign, "draft", config=raw)
    before = contents(campaign / "runs/draft")
    with pytest.raises(ValueError, match="already exists"):
        save_configuration(campaign, "draft", raw)
    assert contents(campaign / "runs/draft") == before
    (campaign / "runs/linked").symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        save_configuration(campaign, "linked", {**raw, "name": "linked"})
