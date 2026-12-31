"""Protocol-aware authoring and independent generator execution, without Slurm."""
from __future__ import annotations

from pathlib import Path

import pytest
import test_pipelines as pipeline_fixtures
import yaml
from test_launch_execution import change
from test_onboarding_cli import invoke, result_of
from test_pipelines import (
    approve,
    complete_scheduler,
    finish_function,
    finish_generation,
    pipeline_path,
)

from bindocracy.launches.authoring import load_campaign, load_launch, publish_launch
from bindocracy.launches.execution import prepare_launch, read_record
from bindocracy.launches.models import LaunchConfig
from bindocracy.onboarding.scorers import preset_settings
from bindocracy.pipelines import execution
from bindocracy.pipelines.execution import submit_pipeline, tick
from bindocracy.pipelines.planning import (
    current_plan,
    init_generation_pipeline,
    init_pipeline,
    plan_pipeline,
    repair_pipeline,
)

campaign = pipeline_fixtures.campaign
onboarded = pipeline_fixtures.onboarded


def scorer(root, name, preset, *, aliases=("confidence", "distance")):
    campaign, _ = load_campaign(root)
    tool, settings = preset_settings(preset)
    if preset == "weighted-objective":
        settings["function"].update(
            required_metrics=list(aliases),
            args=[argument for alias in aliases for argument in ("--term", f"{alias}=-1")],
        )
    resources = campaign.resources.model_dump(mode="json")
    if tool == "function":
        resources.update(gpus=0, cpus=1, memory_gb=1)
    publish_launch(root / "launches" / name, LaunchConfig(
        tool=tool, stage="score", settings=settings, resources=resources, cluster=campaign.cluster,
    ))


def document(root):
    return yaml.safe_load(pipeline_path(root).read_text())


def generators(root, *, concurrency=None):
    change(root / "launches/rfd4_proteina/config.yaml", lambda launch:
           launch["settings"]["sampling"].update(designs_per_job=4, batch_size=2))
    publish_launch(root / "launches/second", load_launch(root, "rfd4_proteina"))
    init_generation_pipeline(root, "screen", ["rfd4_proteina", "second"])
    if concurrency is not None:
        change(pipeline_path(root), lambda raw: raw.update(concurrency=concurrency))


@pytest.mark.parametrize("preset,prefix", [
    ("boltz2-smoke", "boltz2"), ("af2-smoke", "af2"),
    ("esmfold2-smoke", "esmfold2"), ("protenix-mini-smoke", "protenix_mini"),
    ("protenix-base-smoke", "protenix_base"), ("chai1-smoke", "chai1"),
    ("of3-upstream-smoke", "of3_upstream"),
])
def test_reversed_scorers_wire_using_protocol_not_stage_names(campaign, preset, prefix):
    scorer(campaign, "renamed-fold", preset)
    scorer(campaign, "measure", "epitope")
    scorer(campaign, "selection", "weighted-objective")
    init_pipeline(campaign, "screen", ["selection", "measure", "renamed-fold"], design="rfd4_proteina")
    stages = document(campaign)["stages"]
    assert [stage["name"] for stage in stages] == ["design", "renamed-fold", "measure", "selection"]
    assert stages[2]["structures_from"] == "renamed-fold"
    assert stages[3]["metric_inputs"] == {
        "confidence": {"stage": "renamed-fold", "metric": f"{prefix}_iptm", "replicate": 0},
        "distance": {"stage": "measure", "metric": f"{prefix}_epitope_offset", "replicate": 0},
    }


def test_ambiguous_predictions_require_explicit_choice_and_preserve_existing_fields(campaign):
    for name in ("first", "second"):
        scorer(campaign, name, "boltz2-smoke")
    scorer(campaign, "geometry", "epitope")
    scorer(campaign, "ranking", "weighted-objective")
    with pytest.raises(ValueError, match="eligible producers: first, second"):
        init_pipeline(campaign, "screen", ["ranking", "geometry", "first", "second"], design="rfd4_proteina")
    assert pipeline_path(campaign).is_file()  # The error's repair command is immediately usable.
    change(pipeline_path(campaign), lambda raw: raw.update(poll_seconds=23, deadline_seconds=400))
    change(pipeline_path(campaign), lambda raw: [stage.update(deadline_seconds=300) for stage in raw["stages"]])
    snapshots = {path: path.read_bytes() for path in (campaign / "launches").glob("*/config.yaml")}
    result_of(invoke("pipeline-repair", "screen", "--directory", campaign,
                     "--structures", "geometry=second", "--metric", "ranking:confidence=second:boltz2_iptm"))
    raw = document(campaign)
    assert raw["poll_seconds"] == 23 and raw["deadline_seconds"] == 400
    assert all(stage["deadline_seconds"] == 300 for stage in raw["stages"])
    assert raw["stages"][-1]["metric_inputs"]["distance"] == {
        "stage": "geometry", "metric": "boltz2_epitope_offset", "replicate": 0,
    }
    before = pipeline_path(campaign).read_bytes()
    repair_pipeline(campaign, "screen")
    assert pipeline_path(campaign).read_bytes() == before
    assert all(path.read_bytes() == saved for path, saved in snapshots.items())
    with pytest.raises(ValueError, match="already bound"):
        repair_pipeline(campaign, "screen", structures=["geometry=first"])
    assert pipeline_path(campaign).read_bytes() == before


def test_custom_alias_never_guesses_even_with_one_predictor(campaign):
    scorer(campaign, "prediction", "boltz2-smoke")
    scorer(campaign, "ranking", "weighted-objective", aliases=("my_score",))
    with pytest.raises(ValueError, match="--metric ranking:my_score=PRODUCER:METRIC:0"):
        init_pipeline(campaign, "screen", ["prediction", "ranking"], design="rfd4_proteina")
    repair_pipeline(campaign, "screen", metrics=["ranking:my_score=prediction:boltz2_iptm:2"])
    assert document(campaign)["stages"][-1]["metric_inputs"]["my_score"]["replicate"] == 2


@pytest.mark.parametrize("hotspots", [True, False])
def test_model_preset_creates_editable_smoke_without_scorer_add(campaign, hotspots):
    if not hotspots:
        change(campaign / "launches/rfd4_proteina/config.yaml", lambda launch: launch.update(hotspots=[]))
    result_of(invoke("pipeline-init", "screen", "--preset", "esmfold2-smoke",
                     "--design", "rfd4_proteina", "--directory", campaign))
    raw = document(campaign)
    names = [stage["name"] for stage in raw["stages"]]
    assert ("screen-geometry" in names) == hotspots
    ranking = load_launch(campaign, "screen-ranking")
    assert ranking.settings["function"]["required_metrics"] == (
        ["confidence", "coverage", "distance"] if hotspots else ["confidence"]
    )
    assert set(raw["stages"][-1]["metric_inputs"]) == set(ranking.settings["function"]["required_metrics"])
    if not hotspots:
        assert ranking.settings["function"]["args"] == ["--term", "confidence=-1.0"]
        assert "Confidence-only" in ranking.settings["function"]["metrics"]["objective_loss"]["description"]
    before = pipeline_path(campaign).read_bytes()
    with pytest.raises(ValueError, match="already exists"):
        init_pipeline(campaign, "screen", [], preset="esmfold2-smoke", design="rfd4_proteina")
    assert pipeline_path(campaign).read_bytes() == before


def test_missing_prediction_assets_explain_recipe_instead_of_manual_yaml(campaign):
    init_pipeline(campaign, "screen", [], preset="boltz2-smoke", design="rfd4_proteina")
    with pytest.raises(ValueError, match="bindocracy tools link scorer-local --directory PATH --accept-license"):
        plan_pipeline(campaign, "screen")
    assert not list((campaign / "runs").iterdir())


def test_preset_preserves_existing_prediction_protocol_and_objective(campaign):
    scorer(campaign, "screen-prediction", "protenix-mini-smoke")
    scorer(campaign, "screen-ranking", "weighted-objective", aliases=("confidence",))
    paths = [campaign / "launches" / name / "config.yaml" for name in ("screen-prediction", "screen-ranking")]
    before = [path.read_bytes() for path in paths]
    init_pipeline(campaign, "screen", [], preset="boltz2-smoke", design="rfd4_proteina")
    assert [path.read_bytes() for path in paths] == before
    assert document(campaign)["stages"][-1]["metric_inputs"]["confidence"]["metric"] == "protenix_mini_iptm"


def test_repair_refuses_frozen_and_active_pipelines(campaign):
    generators(campaign)
    plan = plan_pipeline(campaign, "screen")
    before = pipeline_path(campaign).read_bytes()
    with pytest.raises(ValueError, match="frozen or active"):
        repair_pipeline(campaign, "screen")
    from test_campaign_control import Scheduler
    submit_pipeline(Path(plan["plan_dir"]) / "plan.json", plan["digest"], scheduler=Scheduler().transport)
    with pytest.raises(ValueError, match="frozen or active"):
        repair_pipeline(campaign, "screen")
    assert pipeline_path(campaign).read_bytes() == before


def test_missing_pipeline_and_plan_give_next_commands(campaign):
    with pytest.raises(ValueError, match="bindocracy pipeline-init screen --preset boltz2-smoke"):
        plan_pipeline(campaign, "screen")
    generators(campaign)
    with pytest.raises(ValueError, match="bindocracy pipeline-plan screen"):
        current_plan(campaign, "screen")


def test_explicit_serial_pipeline_scores_exact_source(campaign):
    generators(campaign, concurrency=1)
    scorer(campaign, "sequence", "sequence")
    change(pipeline_path(campaign), lambda raw: raw["stages"].append({
        "name": "score-second", "launch": "sequence", "source": "second", "deadline_seconds": 60,
    }))
    path, attempt, scheduler, clock = approve(campaign)
    result = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert result["stages"][1]["run_id"] is None
    for index in range(3):
        record = read_record(campaign, result["stages"][index]["run_id"])
        if index < 2:
            finish_generation(record)
        else:
            assert record["parent_run_id"] == result["stages"][1]["run_id"]
            finish_function(record)
        complete_scheduler(scheduler, record)
        result = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert result["state"] == "COMPLETED"
    assert [stage["run_id"] for stage in result["stages"]] == ["r0001", "r0002", "r0003"]


@pytest.mark.parametrize("stop", ["failed", "deadline"])
def test_serial_pipeline_stops_without_launching_later_generators(campaign, stop):
    generators(campaign, concurrency=1)
    if stop == "deadline":
        change(pipeline_path(campaign), lambda raw: raw["stages"][0].update(deadline_seconds=2))
    path, attempt, scheduler, clock = approve(campaign)
    first = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    if stop == "failed":
        record = read_record(campaign, first["stages"][0]["run_id"])
        finish_generation(record, status="failed")
        complete_scheduler(scheduler, record)
    else:
        clock.now += 3
    result = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert result["state"] == ("BLOCKED" if stop == "failed" else "DEADLINE")
    assert result["stages"][1]["run_id"] is None
    assert len(scheduler.args) == 2


def test_serial_pipeline_restart_reuses_exact_second_run(campaign, monkeypatch):
    generators(campaign, concurrency=1)
    path, attempt, scheduler, clock = approve(campaign)
    first = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    record = read_record(campaign, first["stages"][0]["run_id"])
    finish_generation(record)
    complete_scheduler(scheduler, record)
    prepare = execution.prepare_launch

    def interrupt(*args, **kwargs):
        prepare(*args, **kwargs)
        raise KeyboardInterrupt

    monkeypatch.setattr(execution, "prepare_launch", interrupt)
    with pytest.raises(KeyboardInterrupt):
        tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    monkeypatch.setattr(execution, "prepare_launch", prepare)
    result = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert result["stages"][1]["run_id"] == "r0002"
    assert not (campaign / "runs/r0003").exists()
    assert len(scheduler.args) == 3


def test_cross_generator_dependencies_rejected_before_any_run(campaign):
    generators(campaign)
    scorer(campaign, "sequence", "sequence")
    scorer(campaign, "ranking", "weighted-objective", aliases=("custom",))
    change(pipeline_path(campaign), lambda raw: raw["stages"].extend([
        {"name": "score-first", "launch": "sequence", "source": "rfd4_proteina", "deadline_seconds": 60},
        {"name": "rank-second", "launch": "ranking", "source": "second", "deadline_seconds": 60,
         "metric_inputs": {"custom": {"stage": "score-first", "metric": "sequence_net_charge"}}},
    ]))
    with pytest.raises(ValueError, match="different source target or design set"):
        plan_pipeline(campaign, "screen")
    assert not list((campaign / "runs").iterdir())


def test_epitope_validation_uses_generator_hotspots_not_campaign_default(campaign, tmp_path, scorer_configs):
    _, prediction = scorer_configs
    prediction.runtime.container.write_bytes(b"\0" * 32 + b"SIF_MAGIC\0")
    from bindocracy.launches.authoring import add_launch

    model = tmp_path / "prediction.yaml"
    model.write_text(yaml.safe_dump(prediction.model_dump(mode="json")))
    add_launch(campaign, "fold", "scorer", config=model, partition="gpu")
    scorer(campaign, "geometry", "epitope")
    change(campaign / "launches/rfd4_proteina/config.yaml", lambda launch: launch.update(hotspots=[]))
    init_pipeline(campaign, "screen", ["geometry", "fold"], design="rfd4_proteina")
    with pytest.raises(ValueError, match="epitope requires source target hotspots"):
        plan_pipeline(campaign, "screen")
    assert not list((campaign / "runs").iterdir())


def test_existing_source_context_overrides_current_campaign_and_scorer_hotspots(campaign):
    change(campaign / "launches/rfd4_proteina/config.yaml", lambda launch:
           launch["settings"]["sampling"].update(designs_per_job=4, batch_size=2))
    source = prepare_launch(campaign, "rfd4_proteina")
    manifest = finish_generation(source)
    archived = manifest.config.general_config_json["target"]["hotspots"]
    change(campaign / "campaign.yaml", lambda raw: raw["target"].update(hotspots=[]))
    scorer(campaign, "sequence", "sequence")
    change(campaign / "launches/sequence/config.yaml", lambda launch: launch.update(hotspots=[]))
    init_pipeline(campaign, "screen", ["sequence"], source_run=source["run_id"])
    plan = plan_pipeline(campaign, "screen")
    assert plan["targets"]["sequence"]["hotspots"] == archived
    assert plan["source_identity"]["database_run_id"] == manifest.run_id
