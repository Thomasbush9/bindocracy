"""Launch-all uses the persistent pipeline and real saved generator outputs, never Slurm."""
import json
from pathlib import Path

import pytest
import test_launch_execution as launch_fixtures
from conftest import RFD4_BINDER, RFD4_EXAMPLE, RFD4_FIXTURE, write_boltzgen_task, write_rfd4_task
from test_campaign_control import Scheduler
from test_launch_execution import add_sequence_scorer, change
from test_pipelines import Clock, complete_scheduler, finish
from typer.testing import CliRunner

from bindocracy.campaign.plan import load_plan
from bindocracy.cli import app
from bindocracy.launches import cli as launch_cli
from bindocracy.launches.authoring import add_launch
from bindocracy.launches.execution import prepare_launch, read_record, submit_launch
from bindocracy.launches.status import render_status, status_report
from bindocracy.pipelines import cli as pipeline_cli
from bindocracy.pipelines.execution import submit_pipeline, tick
from bindocracy.pipelines.planning import init_generation_pipeline, load_pipeline, plan_pipeline
from bindocracy.runs.manifest import RunManifest
from bindocracy.runs.selection import read_only

campaign = launch_fixtures.campaign
onboarded = launch_fixtures.onboarded


def two_generators(root):
    add_launch(root, "boltzgen", "boltzgen", binder_length=len(RFD4_BINDER), hotspots=("A4",),
               resource_override={"cpus": 6})
    change(root / "launches/boltzgen/config.yaml", lambda launch: launch["settings"]["sampling"].update(
        jobs=2, num_designs=4, budget=4,
    ))
    change(root / "launches/rfd4_proteina/config.yaml", lambda launch: launch["settings"]["sampling"].update(
        jobs=2, designs_per_job=4, batch_size=2,
    ))
    change(root / "launches/rfd4_proteina/config.yaml", lambda launch: launch["resources"].update(cpus=4))
    change(root / "campaign.yaml", lambda document: document["site"].update(max_workers=2, max_total_gpus=1))


def finish_generator(record):
    output = Path(record["result_directory"])
    manifest = RunManifest.read(output / "run.json")
    for task in manifest.tasks:
        if record["tool"] == "boltzgen":
            write_boltzgen_task(output, task.task_id, rows=4, status={"status": "succeeded"})
        else:
            table = (RFD4_FIXTURE / "per_example_metrics.csv").read_text().replace(RFD4_EXAMPLE, record["target"])
            write_rfd4_task(output, task.task_id, table=table, status={
                "task_id": task.task_id, "status": "succeeded", "exit_code": 0,
                "finished_at": "2026-08-28T12:00:00+00:00",
            })
    return finish(record)


def test_run_all_executes_two_generators_with_two_tasks_without_duplicate_submissions(campaign, tmp_path, monkeypatch):
    two_generators(campaign)
    add_sequence_scorer(campaign, tmp_path)
    monkeypatch.setattr(launch_cli, "can_prompt", lambda: True)
    monkeypatch.setattr(pipeline_cli, "can_prompt", lambda: True)
    scheduler = Scheduler()
    clock = Clock()
    approved = []

    def submit(path, digest, **kwargs):
        result = submit_pipeline(path, digest, scheduler=scheduler.transport, clock=clock, **kwargs)
        approved.append((path, result["attempts"][-1]["id"]))
        return result

    monkeypatch.setattr(pipeline_cli, "submit_pipeline", submit)
    result = CliRunner().invoke(app, ["run", "--all", "--directory", str(campaign)], input="y\n")
    assert result.exit_code == 0, result.output
    assert "terminal may close" in result.output
    assert result.output.index("Campaign ceiling") < result.output.index("Submit this pipeline controller?")
    assert len(approved) == 1 and len(scheduler.args) == 1
    path, attempt = approved[0]
    frozen = load_pipeline(path)
    assert {stage["launch"] for stage in frozen["pipeline"]["stages"]} == {"boltzgen", "rfd4_proteina"}
    assert all(stage["source"] is None for stage in frozen["pipeline"]["stages"])
    assert frozen["site"]["max_total_gpus"] == 1
    assert not any(arg.startswith(("--gpus", "--gres")) for arg in scheduler.args[0])
    submit_pipeline(path, frozen["digest"], scheduler=scheduler.transport, clock=clock)
    assert len(scheduler.args) == 1
    frozen_bytes = path.read_bytes()
    snapshots = {}
    generated = []
    report = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    for stage in frozen["pipeline"]["stages"]:
        current = next(row for row in report["stages"] if row["name"] == stage["name"])
        record = read_record(campaign, current["run_id"])
        plan = load_plan(record["plan"])
        assert plan["runs"][0]["tasks"] == 2
        assert plan["site"]["max_total_gpus"] == 1
        assert plan["runs"][0]["resources"]["cpus_per_task"] == (6 if record["tool"] == "boltzgen" else 4)
        manifest_path = Path(record["result_directory"]) / "run.json"
        snapshots[manifest_path] = manifest_path.read_bytes()
        before = len(scheduler.args)
        tick(path, attempt, scheduler=scheduler.transport, clock=clock)
        assert len(scheduler.args) == before
        generated.append(finish_generator(record))
        complete_scheduler(scheduler, record)
        report = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert report["state"] == "COMPLETED"
    assert len(scheduler.args) == 3
    assert len(list((campaign / "runs").iterdir())) == 2
    assert path.read_bytes() == frozen_bytes
    assert all(saved.read_bytes() == content for saved, content in snapshots.items())
    tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert len(scheduler.args) == 3
    with read_only(campaign / "campaign.duckdb") as connection:
        counts = dict(connection.execute("SELECT run_id, count(*) FROM designs GROUP BY run_id").fetchall())
    assert set(counts) == {manifest.run_id for manifest in generated}
    assert all(count == 8 for count in counts.values())
    assert {tuple(manifest.config.general_config_json["target"]["hotspots"]) for manifest in generated} == {
        ("A3",), ("A4",),
    }


def test_two_task_launch_reserves_gpu_ceiling_not_all_workers_at_once(campaign):
    two_generators(campaign)
    first = prepare_launch(campaign, "rfd4_proteina")
    second = prepare_launch(campaign, "boltzgen")
    scheduler = Scheduler()
    submit_launch(campaign, first["run_id"], first["digest"], scheduler=scheduler.transport)
    with pytest.raises(ValueError, match="remains WAITING"):
        submit_launch(campaign, second["run_id"], second["digest"], scheduler=scheduler.transport)
    assert len(scheduler.args) == 1
    complete_scheduler(scheduler, first)
    submit_launch(campaign, second["run_id"], second["digest"], scheduler=scheduler.transport)
    assert len(scheduler.args) == 2


def test_run_all_decline_freezes_every_config_without_submitting(campaign, monkeypatch):
    two_generators(campaign)
    monkeypatch.setattr(launch_cli, "can_prompt", lambda: True)
    monkeypatch.setattr(pipeline_cli, "can_prompt", lambda: True)
    result = CliRunner().invoke(app, ["run", "--all", "--directory", str(campaign)], input="\n")
    assert result.exit_code == 0, result.output
    assert "Not submitted" in result.output
    report = status_report(campaign, scheduler=Scheduler().transport)
    assert report["runs"] == [] and len(report["pipelines"]) == 1
    batch = report["pipelines"][0]
    assert batch["state"] == "WAITING" and batch["attempts"] == []
    assert {stage["config"] for stage in batch["stages"]} == {"boltzgen", "rfd4_proteina"}
    assert not (campaign / "runs").exists()


def test_run_all_rejects_ambiguous_or_noninteractive_selection(campaign, monkeypatch):
    monkeypatch.setattr(launch_cli, "can_prompt", lambda: True)
    result = CliRunner().invoke(app, ["run", "rfd4_proteina", "--all", "--directory", str(campaign)])
    assert result.exit_code == 2 and "not both" in result.output
    monkeypatch.setattr(launch_cli, "can_prompt", lambda: False)
    result = CliRunner().invoke(app, ["--json", "run", "--all", "--directory", str(campaign)])
    assert result.exit_code == 2
    assert "terminal" in json.loads(result.stderr)["error"]["message"]
    assert not (campaign / "pipelines").exists()


def test_batch_status_filters_frozen_identity_without_recursive_scanning(campaign, monkeypatch):
    two_generators(campaign)
    init_generation_pipeline(campaign, "batch", ["boltzgen", "rfd4_proteina"])
    plan_pipeline(campaign, "batch")
    # Status must not reinterpret history through edited campaign documents.
    (campaign / "campaign.yaml").write_text("invalid current authoring\n")

    def recursive_scan(*args, **kwargs):
        pytest.fail("Status must use only bounded known locations")

    monkeypatch.setattr(Path, "rglob", recursive_scan)
    scheduler = Scheduler().transport
    report = status_report(campaign, scheduler=scheduler)
    assert len(report["pipelines"]) == 1
    assert "Pipeline batch: WAITING" in render_status(report)
    assert "boltzgen/boltzgen" in render_status(report)
    for filters in ({"tool": "boltzgen"}, {"config": "boltzgen"}):
        filtered = status_report(campaign, scheduler=scheduler, **filters)
        assert [stage["config"] for stage in filtered["pipelines"][0]["stages"]] == ["boltzgen"]
    for filters in ({"campaign": "other"}, {"target": "other"}, {"tool": "function"}):
        assert status_report(campaign, scheduler=scheduler, **filters)["pipelines"] == []
    assert status_report(campaign, scheduler=scheduler, include_pipelines=False)["pipelines"] == []


def test_batch_rejects_repeated_launch_before_publishing(campaign):
    with pytest.raises(ValueError, match="unique|duplicate"):
        init_generation_pipeline(campaign, "batch", ["rfd4_proteina", "rfd4_proteina"])
    assert not (campaign / "pipelines/batch").exists()
