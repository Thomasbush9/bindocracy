"""Bounded authored deadlines and shared admission budgets, without real jobs."""
from __future__ import annotations

import copy
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import test_launch_execution as fixtures
import test_parallel_pipeline_execution as parallel_fixtures
import test_pipelines as pipelines
from test_campaign_control import Scheduler
from test_launch_execution import change

from bindocracy.campaign.models import Controller, Site
from bindocracy.campaign.plan import load_plan
from bindocracy.config.models import CPUResourceConfig, slurm_walltime_seconds
from bindocracy.launches.execution import read_record
from bindocracy.launches.run_budget import preview_budget, resolve_budget
from bindocracy.launches.run_configuration import (
    new_configuration,
    read_configuration,
    save_configuration,
)
from bindocracy.launches.runs import load_run, publish_native
from bindocracy.pipelines import execution
from bindocracy.pipelines.models import Pipeline
from bindocracy.pipelines.planning import _document, load_pipeline, plan_pipeline

campaign = fixtures.campaign
onboarded = fixtures.onboarded


def budget_campaign(*, workers=6, gpus=6):
    return SimpleNamespace(
        site=Site.model_validate({
            "max_workers": workers, "max_total_gpus": gpus, "latency_wait": 60,
            "controller": {"account": "test", "partition": "cpu", "cpus": 1,
                           "memory_gb": 2, "walltime": "02:00:00", "gpus": 0},
        }),
        resources=CPUResourceConfig(gpus=1, cpus=1, memory_gb=2, walltime="01:00:00"),
        target=SimpleNamespace(hotspots=(), chain_id="A"),
        require_execution=lambda: None,
    )


def launch(tool="bindcraft2", *, jobs=3, walltime="04:00:00", gpus=1, score=False):
    settings = {"sharding" if score else "sampling": {"jobs": jobs}}
    if tool == "function":
        settings = {"builtin": "sequence"}
    return {"tool": tool, "stage": "score" if score else "design", "settings": settings,
            "resources": {"gpus": gpus, "cpus": 1, "memory_gb": 2, "walltime": walltime}}


def native(campaign, launches, *, concurrency=2, stages=None):
    if stages is None:
        generators = [name for name, value in launches.items() if value["stage"] == "design"]
        stages = [{"name": name, "launch": name,
                   **({"sources": generators, "after": generators} if value["stage"] == "score" else {})}
                  for name, value in launches.items()]
    result = _document(campaign, "budget", stages)
    result.update(concurrency=concurrency, deadline_mode="auto", queue_buffer_seconds=3600)
    return result


def test_three_four_hour_jobs_under_one_worker_include_serial_waves_and_queue():
    campaign = budget_campaign(workers=1, gpus=1)
    launches = {"bc": launch()}
    resolved, summary = resolve_budget(campaign, native(campaign, launches), launches)
    assert summary["stage_workers"] == {"bc": 1}
    assert summary["stage_seconds"]["bc"] == 3 * 4 * 3600 + 3600 + 60
    assert summary["deadline_seconds"] == summary["stage_seconds"]["bc"] + 3600
    assert slurm_walltime_seconds(summary["controller_walltime"]) > summary["deadline_seconds"]
    assert any("3 serial waves" in warning for warning in summary["warnings"])
    assert Pipeline.model_validate(resolved).deadline_mode == "auto"


def test_parallel_generators_and_sharded_scorers_use_effective_worker_shares():
    campaign = budget_campaign()
    launches = {
        "bc": launch(), "px": launch("pxdesign", walltime="01:00:00"),
        "af3": launch("af3", jobs=6, walltime="00:30:00", score=True),
        "chai": launch("chai1", jobs=3, walltime="00:20:00", score=True),
        "sequence": launch("function", jobs=1, walltime="00:10:00", score=True, gpus=0),
    }
    _, summary = resolve_budget(campaign, native(campaign, launches), launches)
    assert summary["stage_workers"] == {"bc": 3, "px": 3, "af3": 3, "chai": 3, "sequence": 1}
    assert summary["stage_seconds"]["bc"] == 4 * 3600 + 3600 + 60
    assert summary["stage_seconds"]["px"] == 3600 + 3600 + 60
    # Three scorers use two admission waves; their ready-stage deadlines include
    # waiting for the two initially admitted scorers, not just their own work.
    score_bound = (2 * 1800 + 3600 + 60) + (1200 + 3600 + 60)
    assert all(summary["stage_seconds"][name] == score_bound for name in ("af3", "chai", "sequence"))
    assert summary["deadline_seconds"] == 3600 + summary["stage_seconds"]["bc"] + score_bound


def test_serial_stage_admission_does_not_expire_a_ready_later_stage():
    campaign = budget_campaign(workers=6)
    launches = {"bc": launch(), "px": launch("pxdesign", walltime="01:00:00")}
    _, summary = resolve_budget(campaign, native(campaign, launches, concurrency=1), launches)
    assert summary["stage_workers"] == {"bc": 3, "px": 3}
    total = (4 * 3600 + 3600 + 60) + (3600 + 3600 + 60)
    assert summary["stage_seconds"] == {"bc": total, "px": total}
    assert summary["deadline_seconds"] == total + 3600


@pytest.mark.parametrize("gpus,expected", [(4, {"large": 1, "small": 1}), (3, {"large": 1, "small": 1})])
def test_heterogeneous_gpu_costs_limit_workers_and_stage_waves(gpus, expected):
    campaign = budget_campaign(workers=6, gpus=gpus)
    launches = {"large": launch(gpus=3), "small": launch("pxdesign", walltime="01:00:00")}
    _, summary = resolve_budget(campaign, native(campaign, launches), launches)
    assert summary["max_total_gpus"] == gpus
    assert summary["stage_workers"] == expected
    large = 3 * 4 * 3600 + 3600 + 60
    small = 3 * 3600 + 3600 + 60
    assert summary["deadline_seconds"] == 3600 + (large if gpus == 4 else large + small)


def test_job_exceeding_gpu_cap_is_actionable_without_changing_cap():
    campaign = budget_campaign(gpus=2)
    launches = {"bc": launch(gpus=3)}
    with pytest.raises(ValueError, match="exceeding campaign max_total_gpus=2"):
        resolve_budget(campaign, native(campaign, launches), launches)
    assert campaign.site.max_total_gpus == 2


def test_manual_limits_are_checked_not_silently_replaced():
    campaign = budget_campaign(workers=1, gpus=1)
    launches = {"bc": launch()}
    authored = native(campaign, launches)
    authored["deadline_mode"] = "manual"
    before = copy.deepcopy(authored)
    with pytest.raises(ValueError, match="Manual run budget is too short.*deadline_mode='auto'"):
        resolve_budget(campaign, authored, launches)
    preview, summary = resolve_budget(campaign, authored, launches, validate_manual=False)
    assert authored == before == preview
    assert summary["deadline_seconds"] == authored["deadline_seconds"]
    assert any("needs at least" in warning for warning in summary["warnings"])
    adequate, _ = resolve_budget(campaign, {**authored, "deadline_mode": "auto"}, launches)
    adequate["deadline_mode"] = "manual"
    unchanged, _ = resolve_budget(campaign, adequate, launches)
    assert unchanged == adequate


def test_legacy_native_pipeline_defaults_to_manual_without_new_duration_rejection():
    campaign = budget_campaign(workers=1)
    raw = _document(campaign, "legacy", [{"name": "bc", "launch": "bc", "deadline_seconds": 2}])
    raw["deadline_seconds"] = 3
    assert Pipeline.model_validate(raw).deadline_mode == "manual"


def test_preview_is_read_only_and_derives_missing_scorer_sources(monkeypatch, tmp_path):
    campaign = budget_campaign()
    monkeypatch.setattr("bindocracy.launches.authoring.load_campaign", lambda directory: (campaign, tmp_path))
    raw = {"name": "preview", "generators": {"bc": launch(), "px": launch("pxdesign", walltime="01:00:00")},
           "scorers": {"sequence": launch("function", score=True, gpus=0, walltime="00:10:00")},
           "orchestration": {"concurrency": 2}}
    before = copy.deepcopy(raw)
    first = preview_budget(tmp_path, raw)
    assert raw == before
    assert not list(tmp_path.iterdir())
    assert first["stage_workers"] == {"bc": 3, "px": 3, "sequence": 1}
    raw["generators"]["bc"]["resources"]["walltime"] = "05:00:00"
    second = preview_budget(tmp_path, raw)
    assert second["deadline_seconds"] == first["deadline_seconds"] + 3600
    assert second["stage_seconds"]["sequence"] == first["stage_seconds"]["sequence"]


def test_auto_save_refreshes_frozen_native_main_and_stage_controllers(campaign, tmp_path):
    change(campaign / "campaign.yaml", lambda raw: raw["site"].update(max_workers=1, max_total_gpus=1))
    raw = new_configuration(campaign, "budget", generators=["rfd4_proteina"], scorers=["sequence"], binder_length=12)
    raw["generators"]["rfd4_proteina"]["settings"]["sampling"]["jobs"] = 3
    raw["generators"]["rfd4_proteina"]["resources"]["walltime"] = "04:00:00"
    save_configuration(campaign, "budget", raw)
    first = read_configuration(campaign, "budget")
    edited = copy.deepcopy(first)
    edited["generators"]["rfd4_proteina"]["resources"]["walltime"] = "05:00:00"
    save_configuration(campaign, "budget", edited, original=first)
    reopened = read_configuration(campaign, "budget")
    assert reopened["orchestration"]["deadline_seconds"] == first["orchestration"]["deadline_seconds"] + 3 * 3600
    _, root, _, run, launches = load_run(campaign, "budget")
    path = publish_native(root, "budget-native", run.orchestration, launches)
    plan = load_pipeline(path)
    assert plan["pipeline"]["controller"] == reopened["orchestration"]["controller"]
    assert plan["pipeline"]["stages"][0]["launch"] == "budget-native-rfd4_proteina"
    scheduler = Scheduler()
    submitted = execution.submit_pipeline(path, plan["digest"], scheduler=scheduler.transport)
    observed = execution.tick(path, submitted["attempts"][-1]["id"], scheduler=scheduler.transport)
    record = read_record(root, observed["stages"][0]["run_id"])
    stage_plan = load_plan(record["plan"])
    assert Controller.model_validate(stage_plan["site"]["controller"]) == Controller.model_validate(
        plan["pipeline"]["controller"],
    )
    assert slurm_walltime_seconds(stage_plan["site"]["controller"]["walltime"]) > 15 * 3600


def test_parallel_native_generators_each_receive_three_real_worker_slots(campaign, tmp_path):
    parallel_fixtures.configure(campaign, tmp_path, workers=6, gpus=6, concurrency=2, jobs=3)
    change(campaign / "launches/other/config.yaml", lambda raw: raw["settings"]["sampling"].update(jobs=3))
    path, attempt, scheduler, clock = pipelines.approve(campaign)
    observed = execution.tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert [stage["state"] for stage in observed["stages"][:2]] == ["SUBMITTED", "SUBMITTED"]
    plan = load_pipeline(path)
    assert plan["stage_workers"]["design"] == plan["stage_workers"]["other"] == 3
    for stage in observed["stages"][:2]:
        record = read_record(campaign, stage["run_id"])
        stage_plan = load_plan(record["plan"])
        assert stage_plan["site"]["max_workers"] == 3
        assert stage_plan["runs"][0]["tasks"] == 3


@pytest.mark.parametrize("field,value", [("deadline_mode", "unbounded"), ("queue_buffer_seconds", -1),
                                         ("queue_buffer_seconds", True), ("concurrency", 0)])
def test_invalid_orchestration_fields_are_rejected_without_mutating_inputs(field, value):
    campaign = budget_campaign()
    launches = {"bc": launch()}
    authored = native(campaign, launches)
    authored[field] = value
    before = copy.deepcopy(authored)
    with pytest.raises(ValueError):
        resolve_budget(campaign, authored, launches)
    assert authored == before


def test_unfinished_scorer_dependencies_keep_a_conservative_read_only_preview(monkeypatch, tmp_path):
    campaign = budget_campaign()
    monkeypatch.setattr("bindocracy.launches.authoring.load_campaign", lambda directory: (campaign, tmp_path))
    epitope = launch("function", score=True, gpus=0, walltime="00:10:00")
    epitope["settings"] = {"builtin": "epitope"}
    raw = {"name": "unfinished", "generators": {"bc": launch()},
           "scorers": {"epitope": epitope}, "orchestration": {}}
    before = copy.deepcopy(raw)
    summary = preview_budget(tmp_path, raw)
    assert summary["stage_seconds"]["epitope"] >= 600
    assert any("Dependencies need review" in warning for warning in summary["warnings"])
    assert raw == before and not list(tmp_path.iterdir())


def test_submit_rechecks_frozen_campaign_after_acquiring_pipeline_lock(campaign, tmp_path, monkeypatch):
    pipelines.configure(campaign, tmp_path)
    plan = plan_pipeline(campaign, "screen")
    path = Path(plan["plan_dir"]) / "plan.json"
    original_lock = execution.control._locked

    @contextmanager
    def settings_changed_before_lock(plan):
        change(campaign / "campaign.yaml", lambda raw: raw["site"].update(max_workers=7))
        with original_lock(plan):
            yield

    monkeypatch.setattr(execution.control, "_locked", settings_changed_before_lock)
    scheduler = Scheduler()
    with pytest.raises(ValueError):
        execution.submit_pipeline(path, plan["digest"], scheduler=scheduler.transport)
    assert not scheduler.args
