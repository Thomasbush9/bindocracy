"""Historical launch status uses exact intents, never job-name inference or live Slurm."""
import json
from pathlib import Path

import pytest

from bindocracy.campaign import control
from bindocracy.campaign.plan import _identity
from bindocracy.launches.status import render_status, status_report
from bindocracy.tools import load_configs
from bindocracy.tools.registry import plan as plan_run


class Scheduler:
    def __init__(self, rows=(), *, unavailable=False):
        self.rows = list(rows)
        self.unavailable = unavailable
        self.calls = 0

    def snapshot(self, since):
        self.calls += 1
        if self.unavailable:
            raise control.CampaignError("scheduler outcome unknown: sacct is unavailable")
        return self.rows


@pytest.fixture
def execution(tmp_path, configs):
    loaded = load_configs(*configs)

    def create(*, campaign="study", target="target", tool="mosaic", config="baseline",
               run_id="r0001", stage="design", submitted=False, jobs=None, ready=True):
        root = tmp_path / campaign
        root.mkdir(exist_ok=True)
        (root / "campaign.yaml").write_text("schema_version: 1\n")
        directory = root / "runs" / run_id
        directory.mkdir(parents=True)
        result_directory = directory / "results" / run_id
        manifest = plan_run(loaded, result_directory, name=run_id)
        identity = {
            "campaign": campaign, "target": target, "tool": tool, "config": config,
            "run_id": run_id, "stage": stage, "parent_run_id": "r0000" if stage == "score" else None,
        }
        plan_directory = directory / "plan"
        plan_directory.mkdir()
        plan_path = plan_directory / "plan.json"
        plan = {
            "schema_version": 2, "launch": identity, "plan_dir": str(plan_directory),
            "database": str(root / "campaign.duckdb"),
            "source_root": "/historical/install/no-longer-present",
            "site": {"controller": {"gpus": 0}},
            "runs": [{"name": run_id, "tool": tool, "kind": "evaluate" if stage == "score" else "generate",
                      "manifest": str(result_directory / "run.json"), "resources": {"gpu": 1}}],
        }
        plan["digest"] = _identity(plan)
        if ready:
            plan_path.write_text(json.dumps(plan))
        record = {
            "schema_version": 1, **identity, "created_at": "2026-01-01T00:00:00+00:00",
            "plan": str(plan_path), "database": plan["database"],
            "result_directory": str(result_directory), "resources": {"gpus": 1},
            "campaign_config": str(directory / "inputs" / "campaign.yaml"),
            "launch_config": str(directory / "inputs" / "launch.yaml"),
        }
        (directory / "manifest.json").write_text(json.dumps(record))
        if submitted:
            control_directory = plan_directory / "control"
            control_directory.mkdir()
            if jobs is None:
                jobs = [{"id": "100", "tag": f"exact:{campaign}:{run_id}", "role": "controller",
                         "stage": "controller", "gpus": 0, "launch": identity, "state": "SUBMITTED"}]
            journal = {"schema_version": 1, "digest": plan["digest"], "launch": identity,
                       "attempts": [{"id": "attempt", "created_at": record["created_at"],
                                     "cancel_requested": False, "jobs": jobs}]}
            (control_directory / "journal.json").write_text(json.dumps(journal))
        return root, record, plan, manifest

    return create


def test_waiting_means_ready_and_unsubmitted_not_slurm_pending(execution):
    root, record, _, _ = execution()
    scheduler = Scheduler(unavailable=True)
    row = status_report(root, scheduler=scheduler)["runs"][0]
    assert row["state"] == "WAITING"
    assert row["jobs"] == []
    assert row["run_id"] == record["run_id"]
    assert row["progress"]["requested"] == 2
    assert row["progress"]["workers_active"] == 0
    assert row["phase"] == "Prepared, not submitted to Slurm"
    assert scheduler.calls == 0
    execution(run_id="r0002", ready=False)
    rows = status_report(root, scheduler=scheduler)["runs"]
    assert [row["state"] for row in rows] == ["WAITING", "PREPARATION_FAILED"]
    assert "no jobs are queued" in rows[1]["error"]


def test_pending_reason_elapsed_and_exact_ids_are_journaled(execution):
    root, record, _, _ = execution(submitted=True)
    scheduler = Scheduler([
        {"id": "100", "tag": "exact:study:r0001", "state": "PENDING", "reason": "Priority", "elapsed": "00:00"},
        {"id": "999", "tag": "not-ours", "state": "RUNNING", "name": "bd__study__mosaic__baseline__r0001__controller"},
    ])
    row = status_report(root, scheduler=scheduler)["runs"][0]
    assert row["state"] == "PENDING"
    assert [job["id"] for job in row["jobs"]] == ["100"]
    assert row["jobs"][0]["reason"] == "Priority"
    journal = json.loads((Path(record["plan"]).parent / "control" / "journal.json").read_text())
    assert journal["attempts"][0]["jobs"][0]["elapsed"] == "00:00"
    assert journal["attempts"][0]["jobs"][0]["reason"] == "Priority"
    scheduler.rows[0].update(state="RUNNING", elapsed="00:12", reason=None)
    row = status_report(root, scheduler=scheduler)["runs"][0]
    assert row["state"] == "RUNNING"
    assert row["progress"]["requested"] == 2
    assert row["progress"]["controllers_active"] == 1
    assert row["progress"]["workers_active"] == 0
    assert "not a generation job" in row["phase"]
    assert row["jobs"][0]["reason"] is None
    assert row["jobs"][0]["elapsed"] == "00:12"


def test_outputs_are_not_reported_as_ingested_while_controller_collects(execution):
    root, _, _, manifest = execution(submitted=True)
    for task in manifest.tasks:
        manifest.path(task.status).write_text(json.dumps({"task_id": task.task_id, "status": "succeeded"}))
        manifest.path(task.designs).write_text("")
    scheduler = Scheduler([{"id": "100", "tag": "exact:study:r0001", "state": "RUNNING"}])
    row = status_report(root, scheduler=scheduler)["runs"][0]
    assert row["state"] == "RUNNING"
    assert row["progress"]["succeeded"] == 2
    assert row["phase"] == "Workers succeeded; collection / database ingestion pending"
    (manifest.directory / "ingested.json").write_text("{}")
    row = status_report(root, scheduler=scheduler)["runs"][0]
    assert row["phase"] == "Ingestion recorded; waiting for controller completion"


def test_missing_scheduler_never_fabricates_pending_or_completion(execution, monkeypatch):
    root, record, _, manifest = execution(submitted=True)
    (manifest.directory / "generation.done").touch()
    (manifest.directory / "ingested.json").write_text("{}")
    journal_path = Path(record["plan"]).parent / "control" / "journal.json"
    journal = json.loads(journal_path.read_text())
    journal["attempts"][0]["jobs"][0]["state"] = "COMPLETED"
    journal_path.write_text(json.dumps(journal))
    monkeypatch.setattr(control, "Slurm", lambda: Scheduler(unavailable=True))
    row = status_report(root)["runs"][0]
    assert row["state"] == "UNKNOWN"
    assert row["jobs"][0]["id"] == "100"
    assert row["jobs"][0]["state"] == "UNKNOWN"
    assert row["jobs"][0]["last_known_state"] == "COMPLETED"
    assert "unavailable" in row["error"]
    assert json.loads(journal_path.read_text())["attempts"][0]["jobs"][0]["state"] == "COMPLETED"


@pytest.mark.parametrize("scheduler_state,complete,expected", [
    ("COMPLETED", True, "COMPLETED"), ("COMPLETED", False, "INCOMPLETE"),
    ("FAILED", False, "FAILED"), ("OUT_OF_MEMORY", False, "FAILED"),
    ("CANCELLED", False, "CANCELLED"),
])
def test_terminal_states_require_scheduler_and_result_evidence(execution, scheduler_state, complete, expected):
    root, _, _, manifest = execution(submitted=True)
    if complete:
        (manifest.directory / "generation.done").touch()
        (manifest.directory / "ingested.json").write_text("{}")
        for task in manifest.tasks:
            manifest.path(task.status).write_text(json.dumps({"task_id": task.task_id, "status": "succeeded"}))
            manifest.path(task.designs).write_text("")
    scheduler = Scheduler([{"id": "100", "tag": "exact:study:r0001", "state": scheduler_state,
                            "elapsed": "01:02:03"}])
    row = status_report(root, scheduler=scheduler)["runs"][0]
    assert row["state"] == expected
    assert row["jobs"][0]["elapsed"] == "01:02:03"


@pytest.mark.parametrize("outcomes,expected", [
    (("succeeded", "failed"), "PARTIAL"),
    (("partial", "failed"), "PARTIAL"),
    (("failed", "failed"), "FAILED"),
    (("missing", "missing"), "INCOMPLETE"),
    (("invalid", "succeeded"), "PARTIAL"),
    (("no_output", "succeeded"), "PARTIAL"),
    (("succeeded", "succeeded"), "COMPLETED"),
])
def test_completed_slurm_jobs_do_not_hide_scientific_failures(execution, outcomes, expected):
    root, record, _, manifest = execution(submitted=True)
    (manifest.directory / "generation.done").touch()
    (manifest.directory / "ingested.json").write_text("{}")
    for task, outcome in zip(manifest.tasks, outcomes, strict=True):
        if outcome == "missing":
            continue
        if outcome == "invalid":
            manifest.path(task.status).write_text("{invalid")
            continue
        manifest.path(task.status).write_text(json.dumps({
            "task_id": task.task_id, "status": "succeeded" if outcome == "no_output" else outcome,
        }))
        if outcome != "no_output":
            manifest.path(task.designs).write_text("")
    scheduler = Scheduler([{"id": "100", "tag": "exact:study:r0001", "state": "COMPLETED"}])
    raw = control.status(record["plan"], scheduler=scheduler)
    assert raw["state"] == ("completed" if expected == "COMPLETED" else "stopped")
    report = status_report(root, scheduler=scheduler)
    row = report["runs"][0]
    assert row["state"] == expected
    assert sum(row["task_counts"].values()) == len(outcomes)
    assert row["progress"]["succeeded"] == outcomes.count("succeeded")
    assert row["progress"]["not_successful"] == len(outcomes) - outcomes.count("succeeded")
    text = render_status(report)
    assert f"r0001: {expected}" in text
    assert "Tasks:" in text and "JOB STATE" in text


def test_unknown_scheduler_intent_is_not_a_waiting_run(execution):
    root, _, _, _ = execution(submitted=True)
    row = status_report(root, scheduler=Scheduler())["runs"][0]
    assert row["state"] == "UNKNOWN"
    assert row["jobs"][0]["state"] == "UNKNOWN"


def test_multiple_campaigns_filters_and_reruns_use_manifest_identity(execution, tmp_path):
    first, _, _, _ = execution()
    execution(run_id="r0002")
    second, _, _, _ = execution(campaign="second", target="other", tool="chai1", config="score", stage="score")
    registry = tmp_path / ".bindocracy"
    registry.mkdir()
    (registry / "campaigns.json").write_text(json.dumps([str(first), str(second), str(first)]))
    report = status_report(tmp_path, scheduler=Scheduler())
    assert [(row["campaign"], row["run_id"]) for row in report["runs"]] == [
        ("second", "r0001"), ("study", "r0001"), ("study", "r0002"),
    ]
    for filters in ({"campaign": "second"}, {"target": "other"}, {"tool": "chai1"}, {"config": "score"}):
        filtered = status_report(tmp_path, scheduler=Scheduler(), **filters)["runs"]
        assert [(row["campaign"], row["stage"]) for row in filtered] == [("second", "score")]
    assert status_report(tmp_path, campaign="second", config="baseline", scheduler=Scheduler())["runs"] == []
    assert len(status_report(first / "runs" / "r0001", scheduler=Scheduler())["runs"]) == 2
    assert json.loads(json.dumps(report))["runs"] == report["runs"]


def test_bad_run_does_not_hide_other_runs(execution):
    root, _, _, _ = execution()
    _, bad, _, _ = execution(run_id="r0002")
    Path(bad["plan"]).write_text("{invalid")
    broken = root / "runs" / "r0003"
    broken.mkdir()
    (broken / "manifest.json").write_text("[]")
    report = status_report(root, scheduler=Scheduler())
    states = {Path(row["run_directory"]).name: row["state"] for row in report["runs"]}
    assert states == {"r0001": "WAITING", "r0002": "UNKNOWN", "r0003": "UNKNOWN"}
    assert all(row.get("error") for row in report["runs"] if row["state"] == "UNKNOWN")
    assert "unsupported execution manifest schema" in render_status(report)


def test_missing_run_manifest_is_explicit(execution):
    root, record, _, _ = execution()
    (Path(record["plan"]).parent.parent / "manifest.json").unlink()
    row = status_report(root, scheduler=Scheduler())["runs"][0]
    assert row["state"] == "UNKNOWN"
    assert "manifest.json" in row["error"]


def test_invalid_frozen_identity_and_corrupt_journal_are_not_waiting(execution):
    root, record, plan, _ = execution(submitted=True)
    journal_path = Path(record["plan"]).parent / "control" / "journal.json"
    journal = json.loads(journal_path.read_text())
    journal["launch"]["config"] = "different"
    journal_path.write_text(json.dumps(journal))
    row = status_report(root, scheduler=Scheduler())["runs"][0]
    assert row["state"] == "UNKNOWN"
    assert "different launch" in row["error"]
    plan["launch"]["config"] = "different"
    plan["digest"] = _identity(plan)
    Path(record["plan"]).write_text(json.dumps(plan))
    row = status_report(root, scheduler=Scheduler())["runs"][0]
    assert row["state"] == "UNKNOWN"
    assert "different launch identities" in row["error"]


def test_render_groups_roles_reasons_and_elapsed_without_ansi(execution, monkeypatch):
    root, _, _, _ = execution(submitted=True, jobs=[
        {"id": "100", "tag": "controller", "role": "controller", "stage": "controller", "gpus": 0, "state": "RUNNING"},
        {"id": "101", "tag": "worker", "role": "worker", "stage": "design", "gpus": 1, "state": "PENDING"},
    ])
    scheduler = Scheduler([
        {"id": "100", "tag": "controller", "state": "RUNNING", "elapsed": "00:12"},
        {"id": "101", "tag": "worker", "state": "PENDING", "reason": "Resources", "elapsed": "00:00"},
    ])
    report = status_report(root, scheduler=scheduler)
    monkeypatch.setattr("sys.stdout.isatty", lambda: False)
    text = render_status(report)
    assert "Target: target / Campaign: study" in text
    for value in ("TOOL", "CONFIG", "RUN", "STAGE", "JOB STATE", "SLURM ID", "GPUs", "ELAPSED",
                  "controller", "design", "100", "101", "Resources", "00:12"):
        assert value in text
    assert "\x1b" not in text
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm")
    assert "\x1b" in render_status(report)


def test_broken_registry_entries_do_not_hide_registered_campaign(execution, tmp_path):
    root, _, _, _ = execution()
    registry = tmp_path / ".bindocracy"
    registry.mkdir()
    (registry / "campaigns.json").write_text(json.dumps([str(root), "relative", str(tmp_path / "gone")]))
    report = status_report(tmp_path, scheduler=Scheduler())
    assert [row["campaign"] for row in report["runs"]] == ["study"]
    assert len(report["errors"]) == 2
    assert "Registered campaign is unavailable" in render_status(report)
