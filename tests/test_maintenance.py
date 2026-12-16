"""Maintenance uses real collectors/ingestion and an isolated scheduler transport."""
from __future__ import annotations

import json

import pytest
import typer
from conftest import design_line, write_task
from typer.testing import CliRunner

from bindocracy.campaign import control
from bindocracy.campaign.plan import _identity
from bindocracy.cli_output import OutputGroup
from bindocracy.config.load import sha256_file
from bindocracy.maintenance.cli import register
from bindocracy.maintenance.install import check_install
from bindocracy.maintenance.operations import clean, update_database
from bindocracy.maintenance.safety import Refusal
from bindocracy.runs.ingest import ingest_bundle
from bindocracy.runs.manifest import ManifestError
from bindocracy.runs.staging import staged_digest, write_collected
from bindocracy.store import CampaignStore, CollectedRun, IngestConflictError
from bindocracy.store.records import ArtifactRecord, MetricRecord, RunKind, RunStatus
from bindocracy.tools import collect_run, load_configs, plan


class Scheduler:
    def __init__(self, state="COMPLETED", *, missing=False, unavailable=False):
        self.state, self.missing, self.unavailable = state, missing, unavailable

    def snapshot(self, since):
        if self.unavailable:
            raise control.CampaignError("accounting unavailable")
        return [] if self.missing else [{"id": "101", "tag": "exact-intent", "state": self.state}]


@pytest.fixture
def execution(tmp_path, configs):
    def create(*, outcome="succeeded", complete=True, parent=None):
        root = tmp_path / "campaign"
        root.mkdir()
        (root / "campaign.yaml").write_text("schema_version: 1\n")
        directory = root / "runs" / "r0001"
        results = directory / "results" / "r0001"
        manifest = plan(load_configs(*configs), results, name="r0001")
        if parent:
            source_bundle = CollectedRun(run=manifest.to_run_record().model_copy(update={
                "run_id": parent, "name": "source", "status": RunStatus.SUCCEEDED,
            }))
            with CampaignStore(root / "campaign.duckdb") as store:
                store.ingest(source_bundle, configs=[manifest.config], digest=source_bundle.content_hash())
            manifest = manifest.model_copy(update={"workflow": {**manifest.workflow, "parent_run_id": parent}})
            (results / "run.json").write_text(manifest.model_dump_json())
        for task in manifest.tasks:
            count = task.n_requested if outcome == "succeeded" else 2 if outcome == "partial" else 0
            write_task(results, task.task_id, [design_line(task.task_id, i) for i in range(count)],
                       status={"status": outcome} if complete else None)
        identity = {"campaign": "campaign", "target": "target", "tool": manifest.tool,
                    "config": "baseline", "run_id": "r0001", "stage": "design", "parent_run_id": None}
        plan_directory = directory / "plan"
        plan_directory.mkdir()
        frozen = {"schema_version": 2, "launch": identity, "plan_dir": str(plan_directory),
                  "database": str(root / "campaign.duckdb"), "site": {"controller": {"gpus": 0}},
                  "runs": [{"name": "r0001", "tool": manifest.tool, "kind": "generate",
                            "manifest": str(results / "run.json"), "resources": {"gpu": 1}}],
                  "artifacts": {str(results / "run.json"): sha256_file(results / "run.json")}}
        frozen["digest"] = _identity(frozen)
        (plan_directory / "plan.json").write_text(json.dumps(frozen))
        record = {"schema_version": 1, **identity, "created_at": "2026-01-01T00:00:00+00:00",
                  "plan": str(plan_directory / "plan.json"), "database": frozen["database"],
                  "result_directory": str(results), "resources": {"gpus": 1},
                  "campaign_config": str(directory / "inputs" / "campaign.yaml"),
                  "launch_config": str(directory / "inputs" / "launch.yaml")}
        (directory / "manifest.json").write_text(json.dumps(record))
        control_directory = plan_directory / "control"
        control_directory.mkdir()
        journal = {"schema_version": 1, "digest": frozen["digest"], "launch": identity,
                   "attempts": [{"id": "attempt", "created_at": record["created_at"], "cancel_requested": False,
                                 "jobs": [{"id": "101", "tag": "exact-intent", "role": "controller", "state": "COMPLETED"}]}]}
        (control_directory / "journal.json").write_text(json.dumps(journal))
        (control_directory / "journal.lock").touch()
        (root / ".bindocracy").mkdir()
        (root / ".bindocracy" / "launch.lock").touch()
        cache = control_directory / "work" / ".snakemake" / "iocache" / "latest.pkl"
        cache.parent.mkdir(parents=True)
        cache.write_bytes(b"disposable stat cache; never unpickle")
        return root, manifest, cache
    return create


def _snapshot(root):
    return {str(path.relative_to(root)): (path.read_bytes(), path.stat().st_mtime_ns)
            for path in root.rglob("*") if path.is_file() and not path.is_symlink()}


def _finish(root, manifest):
    report = update_database(root, scheduler=Scheduler())
    assert report["counts"]["ingested"] == 1, report
    (manifest.directory / "generation.done").touch()


def test_update_is_idempotent_and_preserves_exact_parent_uuid(execution):
    parent = "7b681a77-9e47-4f89-ae94-0123456789ab"
    root, manifest, _ = execution(parent=parent)
    first = update_database(root, scheduler=Scheduler())
    assert first["counts"]["ingested"] == 1, first
    before = (manifest.directory / "collected.json").read_bytes()
    second = update_database(root, scheduler=Scheduler())
    assert second["counts"]["unchanged"] == 1, second
    assert (manifest.directory / "collected.json").read_bytes() == before
    with CampaignStore(root / "campaign.duckdb", read_only=True) as store:
        assert store.connection.execute(
            "SELECT run_id, parent_run_id, status FROM runs WHERE run_id = ?", [manifest.run_id],
        ).fetchall() == [(manifest.run_id, parent, "succeeded")]
        assert store.connection.execute("SELECT count(*) FROM designs").fetchone()[0] == sum(task.n_requested for task in manifest.tasks)
    assert not (manifest.directory / "generation.done").exists()


@pytest.mark.parametrize("outcome", ["partial", "failed"])
def test_finished_unsuccessful_records_remain_unsuccessful(execution, outcome):
    root, manifest, cache = execution(outcome=outcome)
    report = update_database(root, scheduler=Scheduler("FAILED"))
    assert report["counts"][outcome] == 1, report
    assert report["counts"]["succeeded"] == 0
    with CampaignStore(root / "campaign.duckdb", read_only=True) as store:
        assert store.connection.execute("SELECT status FROM runs").fetchone() == (outcome,)
    assert clean(root, apply=True, yes=True, scheduler=Scheduler())["counts"]["refused"] == 1
    assert cache.exists()
    assert not (manifest.directory / "generation.done").exists()


@pytest.mark.parametrize("scheduler", [Scheduler("RUNNING"), Scheduler("PENDING"), Scheduler("UNKNOWN"), Scheduler(missing=True), Scheduler(unavailable=True)])
def test_active_or_unknown_jobs_never_mutate(execution, scheduler):
    root, _, cache = execution()
    before = _snapshot(root)
    assert update_database(root, scheduler=scheduler)["counts"]["refused"] == 1
    assert clean(root, apply=True, yes=True, scheduler=scheduler)["counts"]["refused"] == 1
    assert _snapshot(root) == before
    assert cache.exists()


def test_missing_completion_evidence_cannot_be_promoted(execution):
    root, _, _ = execution(complete=False)
    before = _snapshot(root)
    report = update_database(root, scheduler=Scheduler())
    assert report["counts"]["refused"] == 1
    assert "completion evidence" in report["runs"][0]["error"]
    assert _snapshot(root) == before


def test_missing_success_output_cannot_be_promoted(execution):
    root, manifest, _ = execution()
    manifest.path(manifest.tasks[0].designs).unlink()
    report = update_database(root, scheduler=Scheduler())
    assert report["counts"]["refused"] == 1
    assert not (root / "campaign.duckdb").exists()


def test_changed_preserved_bundle_is_not_overwritten(execution):
    root, manifest, _ = execution()
    _finish(root, manifest)
    task = manifest.tasks[0]
    with manifest.path(task.designs).open("a") as stream:
        stream.write(design_line(task.task_id, 999) + "\n")
    before = (manifest.directory / "collected.json").read_bytes()
    assert update_database(root, scheduler=Scheduler())["counts"]["refused"] == 1
    assert (manifest.directory / "collected.json").read_bytes() == before


def test_clean_preview_and_confirmed_delete_preserve_all_other_evidence(execution):
    root, manifest, cache = execution()
    _finish(root, manifest)
    metadata = cache.parent.parent / "metadata" / "scientific-record"
    metadata.parent.mkdir()
    metadata.write_text("retain resume metadata")
    before = _snapshot(root)
    preview = clean(root, scheduler=Scheduler())
    assert preview["counts"]["candidates"] == 1, preview
    assert preview["counts"]["deleted"] == 0
    assert _snapshot(root) == before
    result = clean(root, apply=True, yes=True, scheduler=Scheduler())
    assert result["counts"]["deleted"] == 1, result
    assert not cache.exists()
    assert _snapshot(root) == {name: value for name, value in before.items() if name != str(cache.relative_to(root))}
    assert update_database(root, scheduler=Scheduler())["counts"]["unchanged"] == 1


@pytest.mark.parametrize("flags", [{"apply": True}, {"yes": True}])
def test_deletion_needs_explicit_confirmation(execution, flags):
    root, _, cache = execution()
    with pytest.raises(Refusal, match="both --apply and --yes"):
        clean(root, **flags)
    assert cache.exists()


@pytest.mark.parametrize("kind", ["cache", "cache_parent", "run", "database_lock"])
def test_symlinks_are_never_followed_or_deleted(execution, tmp_path, kind):
    root, manifest, cache = execution()
    _finish(root, manifest)
    outside = tmp_path / "outside"
    if kind == "cache":
        outside.write_bytes(b"scientific output")
        cache.unlink()
        cache.symlink_to(outside)
    elif kind == "cache_parent":
        outside.mkdir()
        (outside / "latest.pkl").write_bytes(b"scientific output")
        cache.unlink()
        cache.parent.rmdir()
        cache.parent.symlink_to(outside, target_is_directory=True)
    elif kind == "run":
        run = root / "runs" / "r0001"
        run.rename(outside)
        run.symlink_to(outside, target_is_directory=True)
    else:
        outside.write_bytes(b"scientific output")
        lock = root / "campaign.duckdb.lock"
        lock.unlink()
        lock.symlink_to(outside)
    before = _snapshot(tmp_path)
    report = clean(root, apply=True, yes=True, scheduler=Scheduler())
    assert report["counts"]["refused"] == 1, report
    assert _snapshot(tmp_path) == before


def test_path_traversal_is_refused(execution):
    root, _, cache = execution()
    with pytest.raises(Refusal, match="traversal"):
        clean(root / "runs" / "..", apply=True, yes=True, scheduler=Scheduler())
    assert cache.exists()


def test_escaped_execution_path_is_refused(execution, tmp_path):
    root, _, _ = execution()
    path = root / "runs" / "r0001" / "manifest.json"
    record = json.loads(path.read_text())
    record["database"] = str(tmp_path / "unrelated.duckdb")
    path.write_text(json.dumps(record))
    report = update_database(root, scheduler=Scheduler())
    assert report["counts"]["refused"] == 1
    assert not (tmp_path / "unrelated.duckdb").exists()


def test_manifest_parent_provenance_flows_through_ordinary_ingestion(execution):
    root, manifest, _ = execution(parent="exact-frozen-source-uuid")
    bundle = write_collected(collect_run(manifest.directory / "run.json"), manifest.directory / "collected.json")
    assert ingest_bundle(root / "campaign.duckdb", bundle)
    with CampaignStore(root / "campaign.duckdb", read_only=True) as store:
        assert store.connection.execute(
            "SELECT parent_run_id FROM runs WHERE run_id = ?", [manifest.run_id],
        ).fetchone() == ("exact-frozen-source-uuid",)


@pytest.fixture
def legacy_score(execution):
    root, source, _ = execution()
    source_bundle = write_collected(collect_run(source.directory / "run.json"), source.directory / "collected.json")
    ingest_bundle(root / "campaign.duckdb", source_bundle)
    directory = root / "runs" / "r0002"
    results = directory / "results" / "r0002"
    results.mkdir(parents=True)
    score = source.model_copy(update={
        "run_id": "scoring-native-uuid", "name": "r0002", "kind": RunKind.EVALUATE,
        "run_dir": str(results), "provenance": {}, "inputs": {}, "tasks": (),
    })
    manifest_path = results / "run.json"
    manifest_path.write_text(score.model_dump_json())
    plan_dir = directory / "plan"
    plan_dir.mkdir()
    identity = {"campaign": "campaign", "target": "target", "tool": source.tool,
                "config": "score", "run_id": "r0002", "stage": "score", "parent_run_id": "r0001"}
    frozen = {
        "schema_version": 2, "launch": identity, "plan_dir": str(plan_dir),
        "database": str(root / "campaign.duckdb"),
        "runs": [{"name": "r0002", "tool": score.tool, "kind": "evaluate",
                  "manifest": str(manifest_path)}],
        "artifacts": {str(manifest_path): sha256_file(manifest_path)},
    }
    frozen["digest"] = _identity(frozen)
    (plan_dir / "plan.json").write_text(json.dumps(frozen))
    (results / "campaign-binding.json").write_text(json.dumps({"plan_dir": str(plan_dir)}))
    return root, source, score


def test_legacy_score_resolves_exact_frozen_source_not_latest(legacy_score):
    root, source, score = legacy_score
    newer = root / "runs" / "r9999" / "results" / "r9999"
    newer.mkdir(parents=True)
    (newer / "run.json").write_text(source.model_copy(update={"run_id": "wrong-latest", "name": "r9999"}).model_dump_json())
    assert score.parent_run_id == source.run_id


def test_legacy_parent_refuses_changed_source_identity(legacy_score):
    _, source, score = legacy_score
    (source.directory / "run.json").write_text(source.model_copy(update={"run_id": "replacement"}).model_dump_json())
    with pytest.raises(ManifestError, match="not bound"):
        _ = score.parent_run_id


@pytest.mark.parametrize("stored_parent", [None, "conflicting-source"])
def test_identical_legacy_bundle_repairs_only_null_parent(legacy_score, stored_parent):
    root, source, score = legacy_score
    with CampaignStore(root / "campaign.duckdb", read_only=True) as store:
        design_id = store.connection.execute(
            "SELECT design_id FROM designs WHERE run_id = ? ORDER BY design_id LIMIT 1", [source.run_id],
        ).fetchone()[0]
    collected = CollectedRun(
        run=score.to_run_record().model_copy(update={
            "parent_run_id": stored_parent, "status": RunStatus.SUCCEEDED,
        }),
        metrics=(MetricRecord(run_id=score.run_id, design_id=design_id, name="confidence", value=0.7),),
        artifacts=(ArtifactRecord(run_id=score.run_id, design_id=design_id,
                                  kind="prediction", uri=str(score.directory / "pose.cif")),),
    )
    bundle = write_collected(collected, score.directory / "collected.json")
    digest = staged_digest(bundle)
    child = CollectedRun(run=score.to_run_record().model_copy(update={
        "run_id": "dependent-evaluator", "parent_run_id": score.run_id, "name": "dependent",
    }))
    with CampaignStore(root / "campaign.duckdb") as store:
        if stored_parent is not None:
            other = CollectedRun(run=source.to_run_record().model_copy(update={
                "run_id": stored_parent, "name": "other-source",
            }))
            store.ingest(other, configs=[source.config], digest=other.content_hash())
        store.ingest(collected, configs=[score.config], digest=digest)
        store.ingest(child, configs=[score.config], digest=child.content_hash())
        before = {table: store.connection.execute(f"SELECT * FROM {table} ORDER BY 1").fetchall()
                  for table in ("configs", "designs", "metrics", "artifacts", "decisions")}
    if stored_parent is None:
        assert ingest_bundle(root / "campaign.duckdb", bundle) is False
        assert ingest_bundle(root / "campaign.duckdb", bundle) is False
    else:
        with pytest.raises(IngestConflictError, match="parent differs"):
            ingest_bundle(root / "campaign.duckdb", bundle)
    with CampaignStore(root / "campaign.duckdb", read_only=True) as store:
        assert store.connection.execute(
            "SELECT parent_run_id, workflow_metadata->>'bundle_sha256' FROM runs WHERE run_id = ?",
            [score.run_id],
        ).fetchone() == (source.run_id if stored_parent is None else stored_parent, digest)
        assert store.connection.execute(
            "SELECT parent_run_id FROM runs WHERE run_id = ?", [child.run.run_id],
        ).fetchone() == (score.run_id,)
        for table, rows in before.items():
            assert store.connection.execute(f"SELECT * FROM {table} ORDER BY 1").fetchall() == rows
    assert staged_digest(bundle) == digest


def test_legacy_parent_repair_rolls_back_a_cycle_without_losing_rows(legacy_score):
    from bindocracy.store.schema import _repair_run_parent

    root, source, score = legacy_score
    parentless = CollectedRun(run=score.to_run_record().model_copy(update={"parent_run_id": None}))
    child = CollectedRun(run=source.to_run_record().model_copy(update={
        "run_id": "descendant", "name": "descendant", "parent_run_id": score.run_id,
    }))
    with CampaignStore(root / "campaign.duckdb") as store:
        store.ingest(parentless, configs=[score.config], digest=parentless.content_hash())
        store.ingest(child, configs=[source.config], digest=child.content_hash())
        before = {table: store.connection.execute(f"SELECT * FROM {table} ORDER BY 1").fetchall()
                  for table in ("configs", "runs", "designs", "metrics", "artifacts", "decisions")}
        with pytest.raises(ValueError, match="cyclic"):
            _repair_run_parent(store.connection, score.run_id, child.run.run_id)
        for table, rows in before.items():
            assert store.connection.execute(f"SELECT * FROM {table} ORDER BY 1").fetchall() == rows
        assert store.connection.execute("SELECT count(*) FROM design_history").fetchone()[0] > 0


def test_install_check_needs_no_project_and_never_qualifies_gpu(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("bindocracy.maintenance.install.shutil.which", lambda name: None)
    report = check_install()
    assert report["configuration"]["status"] == "not_configured"
    assert report["gpu"]["status"] == "not_qualified"
    assert report["scheduler"]["status"] == "not_tested"
    assert next(c for c in report["checks"] if c["name"] == "slurm:sbatch")["status"] == "missing"
    assert list(tmp_path.iterdir()) == []


def test_install_reports_missing_project_settings_with_next_steps(tmp_path):
    config = tmp_path / "bindocracy.yaml"
    config.write_text("tools:\n  mosaic: {}\n")
    before = _snapshot(tmp_path)
    report = check_install(tmp_path)
    assert report["configuration"]["status"] == "attention"
    assert "cluster.account" in "\n".join(report["configuration"]["errors"])
    assert report["configuration"]["next_steps"]
    assert _snapshot(tmp_path) == before


def test_invalid_receipt_never_authorizes_cleanup(execution):
    root, manifest, cache = execution()
    _finish(root, manifest)
    (manifest.directory / "ingested.json").write_text("[]")
    before = _snapshot(root)
    report = clean(root, apply=True, yes=True, scheduler=Scheduler())
    assert report["counts"]["refused"] == 1
    assert _snapshot(root) == before
    assert cache.exists()


def test_registry_symlink_never_authorizes_cleanup(execution, tmp_path):
    root, manifest, cache = execution()
    _finish(root, manifest)
    project = tmp_path / "project"
    (project / ".bindocracy").mkdir(parents=True)
    link = project / "linked-campaign"
    link.symlink_to(root, target_is_directory=True)
    (project / ".bindocracy/campaigns.json").write_text(json.dumps([str(link)]))
    with pytest.raises(Refusal, match="registered campaign symlink"):
        clean(project, apply=True, yes=True, scheduler=Scheduler())
    assert cache.exists()


def test_install_probe_is_read_only_and_failure_is_explicit(tmp_path):
    report = check_install(tmp_path, probe_site=True, scheduler=Scheduler(unavailable=True))
    assert report["scheduler"]["status"] == "unavailable"
    assert report["gpu"]["status"] == "not_qualified"
    assert list(tmp_path.iterdir()) == []


def test_cli_json_and_preview_default(execution, monkeypatch):
    root, manifest, cache = execution()
    _finish(root, manifest)
    app = typer.Typer(cls=OutputGroup)
    @app.callback()
    def main(json_output: bool = typer.Option(False, "--json")):
        pass
    register(app)
    monkeypatch.setattr(control, "Slurm", lambda **kwargs: Scheduler())
    runner = CliRunner()
    before = _snapshot(root)
    result = runner.invoke(app, ["--json", "clean", str(root)])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["result"]["preview"] is True
    assert payload["result"]["counts"]["candidates"] == 1
    assert _snapshot(root) == before
    assert cache.exists()
