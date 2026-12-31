"""Committed generator unions preserve candidate identity across independent scorers."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import test_launch_execution as launches
import yaml
from test_benchmark_submission import campaign_bundle, resign
from test_campaign_control import Scheduler

from bindocracy.benchmark.submission import SubmissionError, _collect_provenance, check_submission
from bindocracy.campaign.plan import _identity, load_plan
from bindocracy.config.load import sha256_file
from bindocracy.launches import execution
from bindocracy.launches.authoring import add_launch
from bindocracy.launches.execution import (
    AdmissionUnavailable,
    completed_run,
    prepare_launch,
    submit_launch,
)
from bindocracy.launches.status import status_report
from bindocracy.maintenance.safety import inspect_execution
from bindocracy.runs.designset import DesignSet
from bindocracy.runs.manifest import RunManifest
from bindocracy.runs.selection import read_only
from bindocracy.runs.steps import collect_step, generate_step, ingest_step
from bindocracy.store.locking import locked_connection

onboarded = launches.onboarded
campaign = launches.campaign


@pytest.fixture
def round_campaign(campaign, tmp_path):
    launches.change(campaign / "launches/rfd4_proteina/config.yaml",
                    lambda launch: launch["settings"]["sampling"].update(jobs=1, designs_per_job=4, batch_size=2))
    launches.add_sequence_scorer(campaign, tmp_path)
    return campaign


def source(root):
    record = prepare_launch(root, "rfd4_proteina")
    return record, launches.finish_saved_generation(record)


def selection(record):
    model = yaml.safe_load((Path(record["launch_config"]).parent / "model.yaml").read_text())
    return DesignSet.read(model["design_set"])


def test_union_freezes_exact_membership_and_persists_all_source_uuids(round_campaign, tmp_path):
    root = round_campaign
    first, first_manifest = source(root)
    second, second_manifest = source(root)
    unrelated, unrelated_manifest = source(root)
    sources = [first["run_id"], second["run_id"]]
    score = prepare_launch(root, "sequence", source_runs=sources, preparation_key="round/score-a", worker_limit=1)
    add_launch(root, "sequence-again", "function", config=tmp_path / "sequence.yaml", partition="cpu")
    other = prepare_launch(root, "sequence-again", source_runs=list(reversed(sources)), worker_limit=1)
    replay = prepare_launch(root, "sequence", source_runs=list(reversed(sources)),
                            preparation_key="round/score-a", worker_limit=1)
    assert replay["run_id"] == score["run_id"] and replay["digest"] == score["digest"]
    assert score["parent_run_id"] is None and score["parent_run_ids"] == sources
    assert load_plan(score["plan"])["launch"]["parent_run_ids"] == sources
    selected = selection(score)
    assert selection(other).digest == selected.digest
    assert selected.query["run_names"] == sources
    parents = (first_manifest.run_id, second_manifest.run_id)
    with read_only(root / "campaign.duckdb") as connection:
        expected = {row[0] for row in connection.execute(
            "SELECT design_id FROM designs WHERE run_id IN (?, ?)", parents,
        ).fetchall()}
        excluded = {row[0] for row in connection.execute(
            "SELECT design_id FROM designs WHERE run_id = ?", [unrelated_manifest.run_id],
        ).fetchall()}
    assert {entry.design_id for entry in selected.entries} == expected
    assert expected.isdisjoint(excluded) and excluded
    scheduler = Scheduler()
    submit_launch(root, score["run_id"], score["digest"], scheduler=scheduler.transport)
    output = Path(score["result_directory"])
    manifest = RunManifest.read(output / "run.json")
    assert manifest.parent_run_id is None and manifest.parent_run_ids == parents
    for task in manifest.tasks:
        assert generate_step(output / "run.json", task.task_id, manifest.path(task.log), manifest.path(task.status)) == 0
    collect_step(output / "run.json", output / "collected.json", output / "logs/collect.log")
    ingest_step(score["database"], output / "collected.json", output / "ingested.json", output / "logs/ingest.log")
    (output / "generation.done").touch()
    assert completed_run(root, score["run_id"])["database_run_id"] == manifest.run_id
    with read_only(root / "campaign.duckdb") as connection:
        measured = {row[0] for row in connection.execute(
            "SELECT design_id FROM metrics WHERE run_id = ?", [manifest.run_id],
        ).fetchall()}
        scalar, workflow = connection.execute(
            "SELECT parent_run_id, workflow_metadata FROM runs WHERE run_id = ?", [manifest.run_id],
        ).fetchone()
        lineage = _collect_provenance(connection, [], [manifest.run_id])
    assert measured == expected
    assert scalar is None and json.loads(workflow)["parent_run_ids"] == list(parents)
    assert set(lineage["runs"]) == {*parents, manifest.run_id}
    for job in scheduler.jobs.values():
        job["state"] = "COMPLETED"
    _, _, inspected, _ = inspect_execution(root, root / "runs" / score["run_id"], scheduler.transport)
    assert inspected.parent_run_ids == parents
    report = status_report(root, scheduler=scheduler.transport)
    row = next(row for row in report["runs"] if row["run_id"] == score["run_id"])
    assert row["parent_run_ids"] == sources and row["state"] != "UNKNOWN"
    assert unrelated["run_id"] not in row["parent_run_ids"]


def _sharded_cpu_result(record, jobs, damage):
    """Build shard completion fixtures from actual CPU sequence measurements."""
    output = Path(record["result_directory"])
    manifest_path = output / "run.json"
    manifest = RunManifest.read(manifest_path)
    task = manifest.tasks[0]
    assert generate_step(manifest_path, task.task_id, manifest.path(task.log), manifest.path(task.status)) == 0
    payload = json.loads(manifest.path(task.designs).read_text())
    original_status = json.loads(manifest.path(task.status).read_text())
    members = selection(record)
    per_task = -(-len(members.entries) // jobs)
    counts, tasks = [], []
    last_nonempty = (len(members.entries) - 1) // per_task
    for index in range(jobs):
        shard = members.shard(index, jobs)
        wanted = {entry.design_id for entry in shard}
        counts.append(len(wanted))
        if damage == "partial" and index == last_nonempty:
            wanted.remove(shard[-1].design_id)
        directory = f"tasks/{index:04d}"
        planned = task.model_copy(update={
            "task_id": index, "directory": directory, "designs": f"{directory}/result.json",
            "status": f"{directory}/status.json", "log": f"logs/task-{index:04d}.log",
            "n_requested": per_task,
        })
        manifest.path(planned.directory).mkdir(parents=True, exist_ok=True)
        records = [row for row in payload["records"] if row["design_id"] in wanted]
        manifest.path(planned.designs).write_text(json.dumps({
            **payload, "records": records, "summary": {"n_designs": len(wanted)},
        }))
        manifest.path(planned.status).write_text(json.dumps({
            **original_status, "task_id": index, "n_attempted": len(wanted), "n_produced": len(wanted),
            "status": "failed" if damage == "failed-empty" and not shard else "succeeded",
        }))
        tasks.append(planned)
    manifest = manifest.model_copy(update={"tasks": tuple(tasks), "designs_per_task": per_task})
    manifest_path.write_text(manifest.model_dump_json())
    # This is a completion fixture, not a submitted/re-approved scientific run.
    # Bind its real metrics and task layout into the same frozen plan contract.
    frozen = load_plan(record["plan"], verify=False)
    frozen["runs"][0]["tasks"] = jobs
    frozen["runs"][0]["scope"]["shard_candidates"] = counts
    frozen["artifacts"][str(manifest_path)] = sha256_file(manifest_path)
    frozen["digest"] = _identity(frozen)
    Path(record["plan"]).write_text(json.dumps(frozen))
    collect_step(manifest_path, output / "collected.json", output / "logs/collect.log")
    ingest_step(record["database"], output / "collected.json", output / "ingested.json", output / "logs/ingest.log")
    (output / "generation.done").touch()
    if damage == "db-partial":
        with locked_connection(record["database"]) as connection:
            connection.execute("UPDATE runs SET n_produced = n_produced - 1 WHERE run_id = ?", [manifest.run_id])
    return manifest, counts


@pytest.mark.parametrize("sources,jobs,counts,damage", [
    (2, 3, [3, 3, 2], None),
    (1, 3, [2, 2, 0], None),
    (1, 6, [1, 1, 1, 1, 0, 0], None),
    (2, 3, [3, 3, 2], "partial"),
    (2, 3, [3, 3, 2], "db-partial"),
    (1, 3, [2, 2, 0], "failed-empty"),
])
def test_evaluation_completion_uses_exact_shard_membership(round_campaign, sources, jobs, counts, damage):
    root = round_campaign
    parents = [source(root)[0]["run_id"] for _ in range(sources)]
    score = prepare_launch(root, "sequence", source_runs=parents)
    manifest, actual_counts = _sharded_cpu_result(score, jobs, damage)
    assert actual_counts == counts
    if damage is None:
        assert completed_run(root, score["run_id"])["database_run_id"] == manifest.run_id
        with read_only(score["database"]) as connection:
            assert connection.execute(
                "SELECT n_requested, n_produced FROM runs WHERE run_id = ?", [manifest.run_id],
            ).fetchone() == (sum(counts), sum(counts))
    else:
        with pytest.raises(ValueError, match="failed, partial or"):
            completed_run(root, score["run_id"])


@pytest.mark.parametrize("damage", [None, "missing", "cyclic"])
def test_portable_lineage_checks_every_union_parent(tmp_path, damage):
    _, bundle, _ = campaign_bundle(tmp_path)
    path = bundle / "provenance/lineage.json"
    lineage = json.loads(path.read_text())
    lineage["runs"]["eval"]["workflow_metadata"]["parent_run_ids"] = ["parent-run", "child-run"]
    if damage == "missing":
        lineage["runs"]["eval"]["workflow_metadata"]["parent_run_ids"].append("absent-source")
    elif damage == "cyclic":
        lineage["runs"]["parent-run"]["workflow_metadata"]["parent_run_ids"] = ["eval"]
    path.write_text(json.dumps(lineage))
    resign(bundle)
    if damage is None:
        assert check_submission(bundle)["candidate_count"] == 2
    else:
        with pytest.raises(SubmissionError, match="cyclic or incomplete lineage"):
            check_submission(bundle)


@pytest.mark.parametrize("damage", [
    "unfinished", "collected", "task", "failed", "partial", "empty", "database-identity", "ambiguous-name",
    "candidate-count", "missing-sequence",
])
def test_union_refuses_any_uncommitted_or_unsuccessful_member(round_campaign, damage):
    root = round_campaign
    first, _ = source(root)
    second = prepare_launch(root, "rfd4_proteina")
    if damage != "unfinished":
        manifest = launches.finish_saved_generation(second)
        if damage == "collected":
            (manifest.directory / "collected.json").unlink()
        elif damage == "task":
            manifest.path(manifest.tasks[0].status).unlink()
        elif damage == "failed":
            path = manifest.path(manifest.tasks[0].status)
            status = json.loads(path.read_text())
            path.write_text(json.dumps({**status, "status": "failed", "exit_code": 1}))
        else:
            with locked_connection(root / "campaign.duckdb") as connection:
                if damage in {"database-identity", "ambiguous-name"}:
                    connection.execute("UPDATE runs SET name = ? WHERE run_id = ?",
                                       [first["run_id"] if damage == "ambiguous-name" else "different-name", manifest.run_id])
                elif damage == "missing-sequence":
                    connection.execute("UPDATE designs SET sequence = '' WHERE run_id = ?", [manifest.run_id])
                else:
                    produced = {"empty": 0, "partial": 1, "candidate-count": 5}[damage]
                    connection.execute("UPDATE runs SET n_produced = ? WHERE run_id = ?", [produced, manifest.run_id])
    with pytest.raises(ValueError, match="collection/ingestion|failed|partial|empty|database ingestion"):
        prepare_launch(root, "sequence", source_runs=[first["run_id"], second["run_id"]],
                       preparation_key="round/invalid")
    assert not (root / "runs/r0003").exists()
    assert not list((root / ".bindocracy/preparations").glob("*.json"))


def test_union_rejects_mixed_hotspot_contexts(round_campaign):
    root = round_campaign
    first, _ = source(root)
    launches.change(root / "launches/rfd4_proteina/config.yaml", lambda launch: launch.update(hotspots=[4]))
    second, _ = source(root)
    with pytest.raises(ValueError, match="mixed target contexts"):
        prepare_launch(root, "sequence", source_runs=[first["run_id"], second["run_id"]])
    assert not (root / "runs/r0003").exists()


@pytest.mark.parametrize("arguments", [
    {"source_runs": []}, {"source_runs": "r0001"}, {"source_runs": ["r0001", "r0001"]},
    {"source_runs": ["r0001"], "source_run": "r0001"},
])
def test_invalid_union_request_never_allocates_identity(round_campaign, arguments):
    with pytest.raises(ValueError):
        prepare_launch(round_campaign, "sequence", **arguments)
    assert not list((round_campaign / "runs").iterdir())


def test_source_group_refuses_changed_committed_membership(round_campaign):
    root = round_campaign
    first, manifest = source(root)
    prepare_launch(root, "sequence", source_runs=[first["run_id"]])
    with locked_connection(root / "campaign.duckdb") as connection:
        connection.execute("UPDATE designs SET sequence = repeat('A', length) WHERE run_id = ?", [manifest.run_id])
    with pytest.raises(ValueError, match="source-group membership changed"):
        prepare_launch(root, "sequence", source_run=first["run_id"])
    assert not (root / "runs/r0003").exists()


@pytest.mark.parametrize("jobs,campaign_workers,gpus,limit,expected", [
    (4, 8, 8, 2, 2), (1, 8, 8, 4, 1), (4, 2, 8, 8, 2), (4, 8, 1, 8, 1),
])
def test_worker_limit_is_frozen_and_bounded(round_campaign, jobs, campaign_workers, gpus, limit, expected):
    root = round_campaign
    launches.change(root / "launches/rfd4_proteina/config.yaml",
                    lambda launch: launch["settings"]["sampling"].update(jobs=jobs))
    launches.change(root / "campaign.yaml", lambda campaign: campaign["site"].update(
        max_workers=campaign_workers, max_total_gpus=gpus,
    ))
    record = prepare_launch(root, "rfd4_proteina", preparation_key="round/capped", worker_limit=limit)
    assert load_plan(record["plan"])["site"]["max_workers"] == expected
    replay = prepare_launch(root, "rfd4_proteina", preparation_key="round/capped", worker_limit=limit)
    assert replay["run_id"] == record["run_id"] and replay["digest"] == record["digest"]
    with pytest.raises(ValueError, match="different approved request"):
        prepare_launch(root, "rfd4_proteina", preparation_key="round/capped", worker_limit=limit + 1)
    assert not (root / "runs/r0002").exists()


def test_capped_runs_share_full_campaign_admission_and_submit_once(round_campaign):
    root = round_campaign
    launches.change(root / "launches/rfd4_proteina/config.yaml",
                    lambda launch: launch["settings"]["sampling"].update(jobs=4))
    launches.change(root / "campaign.yaml", lambda campaign: campaign["site"].update(max_workers=2, max_total_gpus=2))
    first = prepare_launch(root, "rfd4_proteina", worker_limit=1, preparation_key="round/first")
    second = prepare_launch(root, "rfd4_proteina", worker_limit=1, preparation_key="round/second")
    scheduler = Scheduler()
    for record in (first, second):
        submit_launch(root, record["run_id"], record["digest"], scheduler=scheduler.transport)
    submitted = len(scheduler.args)
    assert len(scheduler.jobs) == 2
    for record in (first, second):
        submit_launch(root, record["run_id"], record["digest"], scheduler=scheduler.transport)
    assert len(scheduler.args) == submitted
    third = prepare_launch(root, "rfd4_proteina", worker_limit=1, preparation_key="round/third")
    with pytest.raises(AdmissionUnavailable):
        submit_launch(root, third["run_id"], third["digest"], scheduler=scheduler.transport)
    replay = prepare_launch(root, "rfd4_proteina", worker_limit=1, preparation_key="round/third")
    assert replay["run_id"] == third["run_id"] and not (root / "runs/r0004").exists()


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_invalid_worker_cap_never_allocates_identity(round_campaign, limit):
    with pytest.raises(ValueError, match="positive integer"):
        prepare_launch(round_campaign, "rfd4_proteina", worker_limit=limit)
    assert not list((round_campaign / "runs").iterdir())


def test_interrupted_preparation_keeps_reserved_identity(round_campaign, monkeypatch):
    def interrupted(*args, **kwargs):
        raise RuntimeError("interrupted planning")

    monkeypatch.setattr(execution, "build_plan", interrupted)
    with pytest.raises(RuntimeError, match="interrupted planning"):
        prepare_launch(round_campaign, "rfd4_proteina", preparation_key="round/interrupted", worker_limit=1)
    with pytest.raises(ValueError, match="No replacement run"):
        prepare_launch(round_campaign, "rfd4_proteina", preparation_key="round/interrupted", worker_limit=1)
    assert (round_campaign / "runs/r0001/manifest.json").exists()
    assert not (round_campaign / "runs/r0002").exists()


def test_impossible_frozen_reservation_is_not_temporary_occupancy(round_campaign):
    root = round_campaign
    launches.change(root / "launches/rfd4_proteina/config.yaml",
                    lambda launch: launch["settings"]["sampling"].update(jobs=2))
    launches.change(root / "campaign.yaml", lambda campaign: campaign["site"].update(max_workers=2, max_total_gpus=2))
    record = prepare_launch(root, "rfd4_proteina", worker_limit=2)
    launches.change(root / "campaign.yaml", lambda campaign: campaign["site"].update(max_workers=1))
    scheduler = Scheduler()
    with pytest.raises(ValueError, match="exceeds the campaign") as caught:
        submit_launch(root, record["run_id"], record["digest"], scheduler=scheduler.transport)
    assert not isinstance(caught.value, AdmissionUnavailable) and not scheduler.jobs
