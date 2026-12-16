"""A persistent CPU controller over ordinary, durable campaign launches."""
from __future__ import annotations

import shlex
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from bindocracy.campaign import control
from bindocracy.campaign.models import Controller
from bindocracy.config.models import GeneralConfig
from bindocracy.launches.execution import _verify_source, prepare_launch, read_record, submit_launch
from bindocracy.launches.models import LaunchConfig
from bindocracy.launches.status import status_report
from bindocracy.pipelines.planning import load_pipeline
from bindocracy.runs.manifest import RunManifest
from bindocracy.runs.selection import read_only
from bindocracy.runs.status import read_task_status

_ACTIVE = {"PENDING", "RUNNING", "COMPLETING", "CONFIGURING"}
_STOPPED = {"BLOCKED", "FAILED", "DEADLINE", "PREPARATION_FAILED"}


def completed_run(root: Path, run_id: str) -> dict:
    """Prove collection AND successful database ingestion, not just a green job."""
    record = read_record(root, run_id)
    result = Path(record["result_directory"])
    if not all((result / name).is_file() for name in ("generation.done", "collected.json", "ingested.json")):
        raise ValueError(f"Run {run_id} has not finished collection/ingestion")
    manifest = RunManifest.read(result / "run.json")
    if manifest.name != run_id or manifest.tool != record["tool"]:
        raise ValueError(f"Run {run_id} manifest differs from the recorded execution")
    _verify_source(manifest)
    for task in manifest.tasks:
        status = read_task_status(manifest.path(task.status))
        if status is None or status.task_id != task.task_id or status.status != "succeeded":
            raise ValueError(f"Run {run_id} contains failed, partial or missing task results")
        if not manifest.path(task.designs).is_file():
            raise ValueError(f"Run {run_id} is missing task output")
    with read_only(record["database"]) as connection:
        row = connection.execute(
            "SELECT name, tool, kind, status, n_produced, n_requested FROM runs WHERE run_id = ?",
            [manifest.run_id],
        ).fetchone()
    expected_kind = "generate" if record["stage"] == "design" else "evaluate"
    if not row or row[:3] != (run_id, manifest.tool, expected_kind):
        raise ValueError(f"Run {run_id} has no matching database ingestion")
    if row[3] != "succeeded" or row[4] <= 0 or row[4] < row[5]:
        raise ValueError(f"Run {run_id} is {row[3]}, partial or empty in the database; no downstream stage may start")
    return {"run_id": run_id, "database_run_id": manifest.run_id,
            "result_directory": str(result), "tool": manifest.tool, "stage": record["stage"],
            "target": GeneralConfig.model_validate(manifest.config.general_config_json).target.model_dump(mode="json")}


def _save(plan, journal):
    control._save(plan, journal)


def _initial(plan, journal):
    if "stages" not in journal:
        journal.update(state="WAITING", stages={
            stage["name"]: {"state": "WAITING", "run_id": None, "database_run_id": None}
            for stage in plan["pipeline"]["stages"]
        })
    return journal


def _report(plan, journal):
    return {"schema_version": 1, "name": plan["name"], "digest": plan["digest"],
            "plan": str(Path(plan["plan_dir"]) / "plan.json"),
            "state": journal["state"], "error": journal.get("error"),
            "approved_at": journal.get("approved_at"), "deadline_at": journal.get("deadline_at"),
            "controller": plan["pipeline"]["controller"], "attempts": journal["attempts"],
            "stages": [{"name": stage["name"], "launch": stage["launch"],
                        **journal["stages"][stage["name"]]} for stage in plan["pipeline"]["stages"]],
            "verification_limits": plan["verification_limits"]}


def _stop(plan, journal, state, error, stage=None):
    journal.update(state=state, error=str(error))
    if stage is not None:
        journal["stages"][stage].update(state=state, error=str(error))
    _save(plan, journal)
    return _report(plan, journal)


def submit_pipeline(plan_path: Path, approve: str, *, resume=False, scheduler=None, clock=time.time) -> dict:
    plan = load_pipeline(plan_path)
    if approve != plan["digest"]:
        raise ValueError("--approve must exactly match the frozen pipeline digest")
    scheduler = scheduler or control.Slurm(timeout=10)
    with control._locked(plan):
        journal = _initial(plan, control._read(plan))
        if journal["attempts"]:
            control._reconcile(plan, journal, scheduler)
            latest = journal["attempts"][-1]
            jobs = latest["jobs"]
            if any(job["state"] == "UNKNOWN" for job in jobs):
                raise ValueError("Controller submission is UNKNOWN; reconcile it, never submit a replacement")
            if any(job["state"] not in control._TERMINAL for job in jobs):
                if resume:
                    raise ValueError("The previous controller is still active; no replacement submitted")
                if journal["state"] == "UNKNOWN":
                    journal.update(state="SUBMITTED", error=None)
                    _save(plan, journal)
                return _report(plan, journal)
            if journal["state"] == "COMPLETED":
                return _report(plan, journal)
            if not resume:
                raise ValueError("Pipeline controller stopped. Review pipeline-status, then explicitly use --resume --approve DIGEST")
            if clock() >= journal["deadline_at"]:
                raise ValueError("Pipeline approval deadline expired; create and approve a new pipeline, not an automatic retry")
        else:
            if resume:
                raise ValueError("There is no controller to resume")
            now = clock()
            journal.update(approved_at=now, approved_digest=approve,
                           deadline_at=now + plan["pipeline"]["deadline_seconds"])
        # Resuming a controller never resumes/replaces scientific stage jobs.
        # Already submitted stages will only be reconciled by their saved IDs.
        attempt = {"id": uuid4().hex, "created_at": datetime.fromtimestamp(clock(), UTC).isoformat(),
                   "cancel_requested": False, "jobs": []}
        journal["attempts"].append(attempt)
        entry = control._intent(plan, attempt, "controller")
        entry["job_name"] = "bd-pipeline-" + plan["name"][:40]
        directory = Path(plan["plan_dir"]) / "control" / attempt["id"]
        directory.mkdir()
        script = directory / "controller.sh"
        script.write_text("#!/bin/bash\nset -euo pipefail\n"
                          + f"ulimit -n {int(plan['site']['nofile'])}\nexec " + shlex.join([
            plan["python"], "-m", "bindocracy.pipelines.worker", str(Path(plan_path).absolute()), attempt["id"],
        ]) + "\n")
        script.chmod(0o700)
        attempt["log"] = str(directory / "controller-%j.log")
        journal.update(state="SUBMITTED", error=None)
        _save(plan, journal)  # fsync intent BEFORE sbatch, including a lost reply
        try:
            entry["id"] = scheduler.submit(["--no-requeue", *control._controller_args(plan, entry, script)])
            entry["state"] = "PENDING"
        except (control.CampaignError, OSError) as error:
            entry["error"] = str(error)
            journal.update(state="UNKNOWN", error=str(error))
            _save(plan, journal)
            raise
        _save(plan, journal)
        return _report(plan, journal)


def _bind(plan, journal, stage):
    root = Path(plan["campaign_directory"])
    bindings = {}
    references = {stage["source"], stage["structures_from"],
                  *(item["stage"] for item in stage["metric_inputs"].values())} - {None}
    for reference in references:
        if reference == "source":
            run_id = plan["pipeline"]["source_run"]
            expected = plan.get("source_identity")
        else:
            saved = journal["stages"][reference]
            if saved["state"] != "COMPLETED":
                raise ValueError(f"Dependency {reference} has not completed and been ingested")
            run_id = saved["run_id"]
            expected = saved
        identity = completed_run(root, run_id)
        if expected and identity["database_run_id"] != expected["database_run_id"]:
            raise ValueError(f"Dependency {reference} database run identity changed")
        if identity["target"] != plan["targets"][stage["name"]]:
            raise ValueError(f"Dependency {reference} source target differs from the approved scientific context")
        bindings[reference] = identity
    launch = LaunchConfig.model_validate(plan["launches"][stage["name"]])
    if launch.tool == "function":
        settings = dict(launch.settings)
        if stage["structures_from"]:
            settings["structures_from"] = bindings[stage["structures_from"]]["database_run_id"]
        settings["metric_inputs"] = {
            alias: {"run_id": bindings[item["stage"]]["database_run_id"],
                    "metric": item["metric"], "replicate": item["replicate"]}
            for alias, item in stage["metric_inputs"].items()
        }
        launch = launch.model_copy(update={"settings": settings})
    source = bindings[stage["source"]]["run_id"] if stage["source"] else None
    return launch, source, bindings


def tick(plan_path: Path, attempt_id: str, *, scheduler=None, clock=time.time) -> dict:
    """One controller transition; injectable clock/transport, no sleeps or inference."""
    plan = load_pipeline(plan_path, verify=False)
    scheduler = scheduler or control.Slurm(timeout=10)
    with control._locked(plan):
        journal = _initial(plan, control._read(plan))
        if (not journal["attempts"] or journal["attempts"][-1]["id"] != attempt_id
                or journal.get("approved_digest") != plan["digest"]):
            raise ValueError("Worker has no current approved controller attempt")
        if journal["state"] == "COMPLETED" or journal["state"] in _STOPPED:
            return _report(plan, journal)
        if clock() >= journal["deadline_at"]:
            return _stop(plan, journal, "DEADLINE", "Pipeline approval deadline expired; no further jobs submitted. Existing stage jobs remain visible in status.")
        try:
            load_pipeline(plan_path)
        except (OSError, ValueError) as error:
            return _stop(plan, journal, "BLOCKED", error)
        root = Path(plan["campaign_directory"])
        journal["state"] = "RUNNING"
        for stage in plan["pipeline"]["stages"]:
            saved = journal["stages"][stage["name"]]
            if saved["state"] == "COMPLETED":
                try:
                    identity = completed_run(root, saved["run_id"])
                    if identity["database_run_id"] != saved["database_run_id"]:
                        raise ValueError("Completed stage database run identity changed")
                    if identity["target"] != plan["targets"][stage["name"]]:
                        raise ValueError("Completed stage source target differs from the approved scientific context")
                except (OSError, ValueError, RuntimeError) as error:
                    return _stop(plan, journal, "BLOCKED", error, stage["name"])
                continue
            if "started_at" not in saved:
                saved["started_at"] = clock()
                saved["deadline_at"] = min(journal["deadline_at"], clock() + stage["deadline_seconds"])
                _save(plan, journal)
            if clock() >= saved["deadline_at"]:
                return _stop(plan, journal, "DEADLINE", f"Stage {stage['name']} deadline expired; no downstream jobs submitted", stage["name"])
            if saved["run_id"] is None:
                try:
                    launch, source, bindings = _bind(plan, journal, stage)
                    saved.update(state="PREPARING", bindings=bindings,
                                 preparation_key=f"pipeline:{plan['digest']}:{stage['name']}")
                    _save(plan, journal)
                    record = prepare_launch(
                        root, stage["launch"], source_run=source, launch_override=launch,
                        preparation_key=saved["preparation_key"],
                        controller_override=Controller.model_validate(plan["pipeline"]["controller"]),
                    )
                    saved.update(run_id=record["run_id"], digest=record["digest"], state="WAITING",
                                 plan=record["plan"], result_directory=record["result_directory"])
                    _save(plan, journal)
                except (OSError, ValueError, RuntimeError, KeyError) as error:
                    return _stop(plan, journal, "PREPARATION_FAILED", error, stage["name"])
            try:
                report = status_report(root, config=stage["launch"], scheduler=scheduler, include_pipelines=False)
                rows = [row for row in report["runs"] if row["run_id"] == saved["run_id"]]
                if report["errors"] or len(rows) != 1:
                    raise ValueError("Cannot resolve the exact saved stage execution")
                row = rows[0]
                if row["state"] == "WAITING":
                    load_pipeline(plan_path)
                    if clock() >= min(journal["deadline_at"], saved["deadline_at"]):
                        return _stop(plan, journal, "DEADLINE", "Deadline reached during preparation; stage remains unsubmitted", stage["name"])
                    # The ordinary submit journal owns acceptance/reconciliation.
                    # Even a crash before this call returns cannot duplicate it.
                    saved["state"] = "SUBMITTING"
                    _save(plan, journal)
                    submit_launch(root, saved["run_id"], saved["digest"], scheduler=scheduler)
                    saved["state"] = "SUBMITTED"
                    _save(plan, journal)
                    return _report(plan, journal)
                if row["state"] in _ACTIVE:
                    saved["state"] = row["state"]
                    _save(plan, journal)
                    return _report(plan, journal)
                if row["state"] != "COMPLETED":
                    return _stop(plan, journal, "BLOCKED", f"Stage {stage['name']}: {row['state']}: {row.get('error', 'no automatic retry')}", stage["name"])
                identity = completed_run(root, saved["run_id"])
                if identity["target"] != plan["targets"][stage["name"]]:
                    raise ValueError("Stage source target differs from the approved scientific context")
                saved.update(state="COMPLETED", database_run_id=identity["database_run_id"], completed_at=clock())
                saved.pop("error", None)
                _save(plan, journal)
            except (OSError, ValueError, RuntimeError, KeyError) as error:
                return _stop(plan, journal, "BLOCKED", error, stage["name"])
        journal.update(state="COMPLETED", error=None)
        _save(plan, journal)
        return _report(plan, journal)


def pipeline_status(plan_path: Path, *, scheduler=None, executions: dict | None = None) -> dict:
    plan = load_pipeline(plan_path, verify=False)
    scheduler = scheduler or control.Slurm(timeout=10)
    # Preparation can hold the writer lock for minutes. Atomic journal publication
    # permits a snapshot read, but that snapshot must never overwrite its writer.
    with control._locked(plan, blocking=False) as locked:
        journal = _initial(plan, control._read(plan))
        if journal["attempts"]:
            try:
                control._reconcile(plan, journal, scheduler, persist=locked is not None)
            except (control.CampaignError, OSError) as error:
                return {**_report(plan, journal), "state": "UNKNOWN", "error": str(error)}
        result = _report(plan, journal)
    if journal["attempts"] and result["state"] not in _STOPPED | {"COMPLETED"}:
        jobs = journal["attempts"][-1]["jobs"]
        if any(job["state"] == "UNKNOWN" for job in jobs):
            result.update(state="UNKNOWN", error="Controller submission is not confirmed; no automatic replacement")
        elif all(job["state"] in control._TERMINAL for job in jobs):
            result.update(state="STOPPED", error="Controller stopped before completion; resume explicitly with the same approval")
        elif result["state"] == "UNKNOWN":
            result.update(state="SUBMITTED", error=None)
    runs = {stage["run_id"] for stage in result["stages"] if stage["run_id"]}
    if runs:
        if executions is None:
            observed = status_report(Path(plan["campaign_directory"]), scheduler=scheduler, include_pipelines=False)
            executions = {row["run_id"]: row for row in observed["runs"]}
        for stage in result["stages"]:
            if stage["run_id"]:
                stage["execution"] = executions.get(stage["run_id"])
    return result
