"""Concurrent controller contracts using saved generator outputs and real CPU scoring."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import test_pipelines as fixtures
from conftest import RFD4_BINDER, RFD4_EXAMPLE, RFD4_FIXTURE, write_rfd4_task
from test_launch_execution import change

from bindocracy.campaign import control
from bindocracy.launches.authoring import add_launch
from bindocracy.launches.execution import prepare_launch, read_record, submit_launch
from bindocracy.launches.status import render_status, status_report
from bindocracy.pipelines import execution
from bindocracy.pipelines.execution import pipeline_status, submit_pipeline, tick
from bindocracy.pipelines.planning import _identity, plan_pipeline
from bindocracy.pipelines.worker import run
from bindocracy.runs.designset import DesignSet
from bindocracy.runs.manifest import RunManifest
from bindocracy.runs.selection import read_only
from bindocracy.runs.steps import ingest_step

campaign = fixtures.campaign
onboarded = fixtures.onboarded


def configure(root, tmp_path, *, workers=4, gpus=4, concurrency=4, hotspots=None, jobs=1):
    fixtures.configure(root, tmp_path)
    change(root / "campaign.yaml", lambda value: value["site"].update(max_workers=workers, max_total_gpus=gpus))
    add_launch(root, "other", "rfd4_proteina", binder_length=len(RFD4_BINDER))
    change(root / "launches/other/config.yaml", lambda value: value["settings"]["sampling"].update(designs_per_job=4, batch_size=2))
    change(root / "launches/rfd4_proteina/config.yaml", lambda value: value["settings"]["sampling"].update(jobs=jobs))
    if hotspots is not None:
        change(root / "launches/other/config.yaml", lambda value: value.update(hotspots=hotspots))

    def stages(document):
        deadline = document["deadline_seconds"]
        document["concurrency"] = concurrency
        document["stages"] = [
            {"name": "design", "launch": "rfd4_proteina", "deadline_seconds": deadline},
            {"name": "other", "launch": "other", "deadline_seconds": deadline},
            {"name": "score-a", "launch": "sequence", "sources": ["design", "other"],
             "after": ["design", "other"], "deadline_seconds": deadline},
            {"name": "score-b", "launch": "sequence", "sources": ["design", "other"],
             "after": ["design", "other"], "deadline_seconds": deadline},
        ]
        if hotspots is not None:
            document["stages"][2].update(source="design", sources=[])
            document["stages"][3].update(source="other", sources=[])

    change(fixtures.pipeline_path(root), stages)


def records(root, report):
    return {stage["name"]: read_record(root, stage["run_id"]) for stage in report["stages"] if stage["run_id"]}


def test_generators_then_union_scorers_overlap_only_after_committed_ingestion(campaign, tmp_path):
    configure(campaign, tmp_path)
    path, attempt, scheduler, clock = fixtures.approve(campaign)
    first = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    generated = records(campaign, first)
    assert set(generated) == {"design", "other"}
    assert all(stage["state"] == "SUBMITTED" for stage in first["stages"][:2])
    assert len(scheduler.args) == 3
    observed = pipeline_status(path, scheduler=scheduler.transport)
    for stage in observed["stages"][2:]:
        assert stage["waiting_for"] == ["design", "other"]
        assert "committed database ingestion" in stage["waiting_reason"]
        assert stage["phase"] == "WAITING_FOR_DEPENDENCIES"

    first_identity = fixtures.finish_generation(generated["design"])
    fixtures.complete_scheduler(scheduler, generated["design"])
    # Collection without ingestion while the other controller remains running is
    # not a completed round, even though one source is already in the database.
    second_identity = fixtures.finish_generation(generated["other"], ingest=False)
    waiting = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert waiting["stages"][0]["state"] == "COMPLETED"
    assert all(stage["run_id"] is None for stage in waiting["stages"][2:])
    assert len(scheduler.args) == 3
    output = Path(generated["other"]["result_directory"])
    ingest_step(generated["other"]["database"], output / "collected.json", output / "ingested.json", output / "logs/ingest.log")
    fixtures.complete_scheduler(scheduler, generated["other"])
    scoring = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert all(stage["state"] == "SUBMITTED" for stage in scoring["stages"][2:])
    assert len(scheduler.args) == 5
    expected_sources = {first_identity.run_id, second_identity.run_id}
    for stage in scoring["stages"][2:]:
        assert {identity["database_run_id"] for identity in stage["candidate_sources"]} == expected_sources
        assert stage["source_runs"] == [generated["design"]["run_id"], generated["other"]["run_id"]]
        record = read_record(campaign, stage["run_id"])
        manifest = RunManifest.read(Path(record["result_directory"]) / "run.json")
        design_set = DesignSet.read(manifest.workflow["design_set_manifest"])
        with read_only(record["database"]) as connection:
            expected = {row[0] for row in connection.execute(
                "SELECT design_id FROM designs WHERE run_id IN (?, ?)", list(expected_sources),
            ).fetchall()}
        assert {entry.design_id for entry in design_set.entries} == expected
        fixtures.finish_function(record)
        fixtures.complete_scheduler(scheduler, record)
    final = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert final["state"] == "COMPLETED" and not final["outstanding"]
    tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert len(scheduler.args) == 5


def test_after_barrier_allows_different_hotspots_without_mixing_candidates(campaign, tmp_path):
    configure(campaign, tmp_path, hotspots=[4])
    path, attempt, scheduler, clock = fixtures.approve(campaign)
    first = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    generated = records(campaign, first)
    fixtures.finish_generation(generated["design"])
    fixtures.complete_scheduler(scheduler, generated["design"])
    waiting = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert all(stage["run_id"] is None for stage in waiting["stages"][2:])
    fixtures.finish_generation(generated["other"])
    fixtures.complete_scheduler(scheduler, generated["other"])
    scoring = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert all(stage["state"] == "SUBMITTED" for stage in scoring["stages"][2:])
    for stage, source in zip(scoring["stages"][2:], ("design", "other"), strict=True):
        assert set(stage["bindings"]) == {"design", "other"}
        assert stage["source_runs"] == [generated[source]["run_id"]]
        record = read_record(campaign, stage["run_id"])
        assert record["parent_run_id"] == generated[source]["run_id"]
        assert record["effective_target"]["hotspots"] == generated[source]["effective_target"]["hotspots"]


def test_campaign_budget_queues_without_reserving_unsubmitted_workers(campaign, tmp_path):
    configure(campaign, tmp_path, workers=2, gpus=2)
    outside = prepare_launch(campaign, "rfd4_proteina", worker_limit=1)
    path, attempt, scheduler, clock = fixtures.approve(campaign)
    submit_launch(campaign, outside["run_id"], outside["digest"], scheduler=scheduler.transport)
    first = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert first["state"] == "RUNNING"
    assert first["stages"][0]["state"] == "SUBMITTED"
    queued = first["stages"][1]
    assert queued["state"] == "WAITING" and queued["run_id"] is not None
    assert "budget is occupied" in queued["error"]
    again = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert again["stages"][1]["run_id"] == queued["run_id"]
    assert len(scheduler.args) == 3
    fixtures.complete_scheduler(scheduler, outside)
    admitted = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert admitted["stages"][1]["state"] == "SUBMITTED"
    assert admitted["stages"][1]["run_id"] == queued["run_id"]
    assert len(scheduler.args) == 4
    assert all(stage["run_id"] is None for stage in admitted["stages"][2:])


def test_non_capacity_submission_error_is_not_queued_or_retried(campaign, tmp_path, monkeypatch):
    configure(campaign, tmp_path)
    path, attempt, scheduler, clock = fixtures.approve(campaign)
    calls = 0

    def invalid_submission(*args, **kwargs):
        nonlocal calls
        calls += 1
        raise ValueError("Frozen execution approval is invalid")

    monkeypatch.setattr(execution, "submit_launch", invalid_submission)
    blocked = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert blocked["state"] == "BLOCKED"
    assert "approval is invalid" in blocked["error"]
    assert blocked["stages"][1]["run_id"] is None
    tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert calls == 1 and len(scheduler.args) == 1


def test_pipeline_cap_and_uneven_task_caps_release_on_completion(campaign, tmp_path):
    configure(campaign, tmp_path, concurrency=2, jobs=3)
    path, attempt, scheduler, clock = fixtures.approve(campaign)
    first = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert all(stage["state"] == "SUBMITTED" for stage in first["stages"][:2])
    plan = json.loads(path.read_text())
    for stage in first["stages"][:2]:
        record = read_record(campaign, stage["run_id"])
        stage_plan = json.loads(Path(record["plan"]).read_text())
        assert stage_plan["site"]["max_workers"] == plan["stage_workers"][stage["name"]]
        output = Path(record["result_directory"])
        manifest = RunManifest.read(output / "run.json")
        target = record["effective_target"]["name"]
        table = (RFD4_FIXTURE / "per_example_metrics.csv").read_text().replace(RFD4_EXAMPLE, target)
        for task in manifest.tasks:
            write_rfd4_task(output, task.task_id, table=table, status={
                "task_id": task.task_id, "status": "succeeded", "finished_at": "2026-01-01T00:00:00+00:00",
            })
        fixtures.finish(record)
        fixtures.complete_scheduler(scheduler, record)
    scoring = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert all(stage["state"] == "SUBMITTED" for stage in scoring["stages"][2:])
    assert len(scheduler.args) == 5


def test_pipeline_concurrency_one_does_not_prepare_second_active_stage(campaign, tmp_path):
    configure(campaign, tmp_path, concurrency=1)
    path, attempt, scheduler, clock = fixtures.approve(campaign)
    first = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert first["stages"][0]["run_id"] is not None
    assert first["stages"][1]["run_id"] is None
    record = read_record(campaign, first["stages"][0]["run_id"])
    fixtures.finish_generation(record)
    fixtures.complete_scheduler(scheduler, record)
    second = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert second["stages"][1]["state"] == "SUBMITTED"
    assert all(stage["run_id"] is None for stage in second["stages"][2:])
    assert len(scheduler.args) == 3


def test_old_frozen_plan_without_worker_caps_remains_resumable(campaign, tmp_path):
    fixtures.configure(campaign, tmp_path)
    plan = plan_pipeline(campaign, "screen")
    plan.pop("stage_workers")
    plan.pop("task_counts")
    plan["pipeline"].pop("concurrency")
    for stage in plan["pipeline"]["stages"]:
        stage.pop("sources")
        stage.pop("after")
    plan["digest"] = _identity(plan)
    path = Path(plan["plan_dir"]) / "plan.json"
    path.write_text(json.dumps(plan))
    clock = fixtures.Clock()
    scheduler = fixtures.Scheduler()
    approved = submit_pipeline(path, plan["digest"], scheduler=scheduler.transport, clock=clock)
    attempt = approved["attempts"][-1]["id"]
    first = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert first["stages"][0]["run_id"] == "r0001"
    assert first["stages"][1]["run_id"] is None
    record = read_record(campaign, first["stages"][0]["run_id"])
    fixtures.finish_generation(record)
    fixtures.complete_scheduler(scheduler, record)
    second = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert second["stages"][1]["state"] == "SUBMITTED"
    assert second["stages"][1]["source_runs"] == ["r0001"]
    assert len(scheduler.args) == 3


@pytest.mark.parametrize("point", ["prepare", "submit"])
def test_crash_replay_reuses_every_parallel_stage_identity(campaign, tmp_path, monkeypatch, point):
    configure(campaign, tmp_path)
    path, attempt, scheduler, clock = fixtures.approve(campaign)
    name = "prepare_launch" if point == "prepare" else "submit_launch"
    original = getattr(execution, name)
    calls = 0

    def interrupt(*args, **kwargs):
        nonlocal calls
        result = original(*args, **kwargs)
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt("crash after second durable stage transition")
        return result

    monkeypatch.setattr(execution, name, interrupt)
    with pytest.raises(KeyboardInterrupt):
        tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    monkeypatch.setattr(execution, name, original)
    recovered = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert [stage["run_id"] for stage in recovered["stages"][:2]] == ["r0001", "r0002"]
    assert len(scheduler.args) == 3
    assert not (campaign / "runs/r0003").exists()
    tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert len(scheduler.args) == 3


def test_lost_reply_blocks_new_admission_until_explicit_controller_resume(campaign, tmp_path):
    configure(campaign, tmp_path)
    path, attempt, scheduler, clock = fixtures.approve(campaign)

    def lost_reply(argv, job_id):
        raise subprocess.TimeoutExpired(argv, 1)

    scheduler.accept_hook = lost_reply
    blocked = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert blocked["state"] == "BLOCKED" and blocked["outstanding"]
    assert blocked["stages"][1]["run_id"] is None
    scheduler.accept_hook = None
    recovered = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert recovered["state"] == "BLOCKED"
    assert recovered["stages"][0]["state"] == "PENDING"
    assert len(scheduler.args) == 2
    scheduler.jobs["100"]["state"] = "FAILED"
    resumed = submit_pipeline(path, blocked["digest"], resume=True, scheduler=scheduler.transport, clock=clock)
    admitted = tick(path, resumed["attempts"][-1]["id"], scheduler=scheduler.transport, clock=clock)
    assert admitted["stages"][0]["run_id"] == blocked["stages"][0]["run_id"]
    assert admitted["stages"][1]["state"] == "SUBMITTED"
    assert len(scheduler.args) == 4


@pytest.mark.parametrize("failure", ["FAILED", "CANCELLED", "UNKNOWN"])
def test_failed_sibling_closes_gate_but_other_success_remains_visible(campaign, tmp_path, failure):
    configure(campaign, tmp_path)
    path, attempt, scheduler, clock = fixtures.approve(campaign)
    first = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    generated = records(campaign, first)
    failed_plan = json.loads((Path(generated["other"]["plan"]).parent / "control/journal.json").read_text())
    for job in failed_plan["attempts"][-1]["jobs"]:
        scheduler.jobs[job["id"]]["state"] = failure
    blocked = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert blocked["state"] == "BLOCKED" and blocked["outstanding"]
    assert blocked["stages"][0]["state"] == "PENDING"
    fixtures.finish_generation(generated["design"])
    fixtures.complete_scheduler(scheduler, generated["design"])
    observed = pipeline_status(path, scheduler=scheduler.transport)
    assert observed["state"] == "BLOCKED"
    assert observed["stages"][0]["state"] == "COMPLETED"
    drained = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert drained["state"] == "BLOCKED"
    assert drained["stages"][0]["database_run_id"] is not None
    assert all(stage["run_id"] is None for stage in drained["stages"][2:])
    assert len(scheduler.args) == 3
    rendered = render_status(status_report(campaign, scheduler=scheduler.transport))
    assert generated["design"]["run_id"] in rendered and generated["other"]["run_id"] in rendered


def test_later_failure_is_observed_before_an_earlier_ready_consumer(campaign, tmp_path):
    configure(campaign, tmp_path)
    def early_consumer(document):
        document["stages"][2].update(source="design", sources=[], after=[])
    change(fixtures.pipeline_path(campaign), early_consumer)
    path, attempt, scheduler, clock = fixtures.approve(campaign)
    first = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    generated = records(campaign, first)
    fixtures.finish_generation(generated["design"])
    fixtures.complete_scheduler(scheduler, generated["design"])
    # It is the second generator's failure, not score-a's own source, that
    # closes admission for every branch of this approved pipeline.
    fixtures.finish_generation(generated["other"], status="failed")
    fixtures.complete_scheduler(scheduler, generated["other"])
    blocked = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert blocked["state"] == "BLOCKED"
    assert blocked["stages"][0]["state"] == "COMPLETED"
    assert all(stage["run_id"] is None for stage in blocked["stages"][2:])
    assert len(scheduler.args) == 3


@pytest.mark.parametrize("false_marker", [False, True])
def test_terminal_uningested_round_never_starts_either_scorer(campaign, tmp_path, false_marker):
    configure(campaign, tmp_path)
    path, attempt, scheduler, clock = fixtures.approve(campaign)
    first = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    generated = records(campaign, first)
    fixtures.finish_generation(generated["design"])
    fixtures.finish_generation(generated["other"], ingest=False)
    if false_marker:
        (Path(generated["other"]["result_directory"]) / "ingested.json").write_text("{}")
    for record in generated.values():
        fixtures.complete_scheduler(scheduler, record)
    blocked = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert blocked["state"] == "BLOCKED"
    assert all(stage["run_id"] is None for stage in blocked["stages"][2:])
    assert len(scheduler.args) == 3


def test_queued_stage_deadline_stops_admission_after_capacity_releases(campaign, tmp_path):
    configure(campaign, tmp_path, workers=2, gpus=2)
    change(fixtures.pipeline_path(campaign), lambda value: value["stages"][1].update(deadline_seconds=2))
    outside = prepare_launch(campaign, "rfd4_proteina", worker_limit=1)
    path, attempt, scheduler, clock = fixtures.approve(campaign)
    submit_launch(campaign, outside["run_id"], outside["digest"], scheduler=scheduler.transport)
    first = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert first["stages"][1]["state"] == "WAITING"
    clock.now += 3
    fixtures.complete_scheduler(scheduler, outside)
    expired = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert expired["state"] == "DEADLINE"
    assert expired["stages"][1]["execution_state"] == "WAITING"
    assert len(scheduler.args) == 3
    assert all(stage["run_id"] is None for stage in expired["stages"][2:])


def test_worker_drains_existing_jobs_after_sibling_failure_without_retry(campaign, tmp_path):
    configure(campaign, tmp_path)
    path, attempt, scheduler, clock = fixtures.approve(campaign)
    first = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    generated = records(campaign, first)
    fixtures.finish_generation(generated["other"], status="failed")
    fixtures.complete_scheduler(scheduler, generated["other"])

    def finish_outstanding(seconds):
        fixtures.finish_generation(generated["design"])
        fixtures.complete_scheduler(scheduler, generated["design"])
        clock.now += seconds

    assert run(path, attempt, scheduler=scheduler.transport, clock=clock, sleep=finish_outstanding) == 2
    final = pipeline_status(path, scheduler=scheduler.transport)
    assert final["state"] == "BLOCKED" and not final["outstanding"]
    assert final["stages"][0]["state"] == "COMPLETED"
    assert len(scheduler.args) == 3


def test_pipeline_cancellation_gate_prevents_even_initial_stage_submission(campaign, tmp_path):
    configure(campaign, tmp_path)
    path, attempt, scheduler, clock = fixtures.approve(campaign)
    plan = execution.load_pipeline(path, verify=False)
    with control._locked(plan):
        journal = control._read(plan)
        journal["attempts"][-1]["cancel_requested"] = True
        control._save(plan, journal)
    stopped = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert stopped["state"] == "BLOCKED"
    assert all(stage["run_id"] is None for stage in stopped["stages"])
    assert len(scheduler.args) == 1
