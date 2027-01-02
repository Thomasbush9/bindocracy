"""A persistent CPU controller over ordinary, durable campaign launches."""
from __future__ import annotations

import shlex
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from bindocracy.campaign import control
from bindocracy.campaign.models import Controller
from bindocracy.launches import execution as launches
from bindocracy.launches.execution import AdmissionUnavailable, prepare_launch, submit_launch
from bindocracy.launches.models import LaunchConfig
from bindocracy.launches.status import _state as _execution_state
from bindocracy.launches.status import status_report
from bindocracy.pipelines.planning import load_pipeline

_ACTIVE = {"PENDING", "RUNNING", "COMPLETING", "CONFIGURING", "SUSPENDED", "RESIZING", "REQUEUED"}
_OUTSTANDING = _ACTIVE | {"SUBMITTED", "UNKNOWN", "CANCELLING"}
_STOPPED = {"BLOCKED", "FAILED", "DEADLINE", "PREPARATION_FAILED"}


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
            "outstanding": any(saved.get("execution_state") in _OUTSTANDING
                               for saved in journal["stages"].values()),
            "verification_limits": plan["verification_limits"]}


def _stop(plan, journal, state, error, stage=None):
    # Preserve the first reason admission closed, even while siblings finish.
    if journal["state"] not in _STOPPED:
        journal.update(state=state, error=str(error))
    if stage is not None:
        journal["stages"][stage].update(state=state, error=str(error))
    _save(plan, journal)


def submit_pipeline(plan_path: Path, approve: str, *, resume=False, scheduler=None, clock=time.time) -> dict:
    plan = load_pipeline(plan_path)
    if approve != plan["digest"]:
        raise ValueError("--approve must exactly match the frozen pipeline digest")
    scheduler = scheduler or control.Slurm(timeout=10)
    with control._locked(plan):
        # Campaign settings can change while waiting for this lock. Verify the
        # frozen inputs again inside the transaction, before any scheduler IO.
        plan = load_pipeline(plan_path)
        if approve != plan["digest"]:
            raise ValueError("--approve must exactly match the frozen pipeline digest")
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


def _sources(stage):
    return [stage["source"]] if stage.get("source") else stage.get("sources", [])


def _dependencies(stage):
    scientific = set(_sources(stage))
    scientific.update(item["stage"] for item in stage["metric_inputs"].values())
    if stage["structures_from"]:
        scientific.add(stage["structures_from"])
    return scientific, scientific | set(stage.get("after", []))


def _ready(journal, stage):
    _, references = _dependencies(stage)
    return all(reference == "source" or journal["stages"][reference]["state"] == "COMPLETED"
               for reference in references)


def _bind(plan, journal, stage):
    root = Path(plan["campaign_directory"])
    bindings = {}
    scientific, references = _dependencies(stage)
    for reference in sorted(references):
        if reference == "source" and plan["pipeline"].get("selection_name"):
            from bindocracy.launches.selections import load_frozen_selection, selection_target
            selection = load_frozen_selection(root, plan["pipeline"]["selection_name"])
            if selection_target(selection).model_dump(mode="json") != plan["targets"][stage["name"]]:
                raise ValueError("Frozen database selection target differs from the stage context")
            continue
        if reference == "source":
            run_id = plan["pipeline"]["source_run"]
            expected = plan.get("source_identity")
        else:
            dependency = journal["stages"][reference]
            if dependency["state"] != "COMPLETED":
                raise ValueError(f"Dependency {reference} has not completed and been ingested")
            run_id = dependency["run_id"]
            expected = dependency
        identity = launches.completed_run(root, run_id)
        if expected and identity["database_run_id"] != expected["database_run_id"]:
            raise ValueError(f"Dependency {reference} database run identity changed")
        # A pure completion barrier intentionally permits different hotspot contexts.
        if reference in scientific and identity["target"] != plan["targets"][stage["name"]]:
            raise ValueError(f"Dependency {reference} source target differs from the approved scientific context")
        bindings[reference] = identity
    saved = journal["stages"][stage["name"]]
    if "bindings" in saved and saved["bindings"] != bindings:
        raise ValueError("Frozen stage dependency bindings changed")
    candidates = [bindings[reference] for reference in _sources(stage) if reference in bindings]
    for reference in scientific - set(_sources(stage)) - {"source"}:
        upstream = journal["stages"][reference].get("candidate_sources")
        if upstream is not None and {item["database_run_id"]: item for item in upstream} != {
            item["database_run_id"]: item for item in candidates
        }:
            raise ValueError(f"Dependency {reference} has different candidate-source identities")
    launch = LaunchConfig.model_validate(plan["launches"][stage["name"]])
    if launch.tool == "function":
        settings = dict(launch.settings)
        if stage["structures_from"]:
            settings["structures_from"] = bindings[stage["structures_from"]]["database_run_id"]
        settings["metric_inputs"] = {
            **(settings.get("metric_inputs", {}) if plan["pipeline"].get("selection_name") else {}),
            **{alias: {"run_id": bindings[item["stage"]]["database_run_id"],
                       "metric": item["metric"], "replicate": item["replicate"]}
               for alias, item in stage["metric_inputs"].items()},
        }
        launch = launch.model_copy(update={"settings": settings})
    return launch, candidates, bindings


def _completion(plan, stage, saved):
    identity = launches.completed_run(Path(plan["campaign_directory"]), saved["run_id"])
    if saved["database_run_id"] is not None and identity["database_run_id"] != saved["database_run_id"]:
        raise ValueError("Completed stage database run identity changed")
    if identity["target"] != plan["targets"][stage["name"]]:
        raise ValueError("Stage source target differs from the approved scientific context")
    return identity


def _observe(plan, stage, saved, row, *, clock=None):
    """Reflect every owned execution, including after another stage closes admission."""
    saved["execution_state"] = row["state"]
    if row["state"] == "COMPLETED" or saved["state"] == "COMPLETED":
        identity = _completion(plan, stage, saved)
        saved.update(state="COMPLETED", database_run_id=identity["database_run_id"])
        if clock is not None and "completed_at" not in saved:
            saved["completed_at"] = clock()
        saved.pop("error", None)
    elif row["state"] in _ACTIVE | {"WAITING"}:
        saved["state"] = row["state"]
        saved.pop("error", None)
    else:
        saved["state"] = row["state"]
        raise ValueError(f"Stage {stage['name']}: {row['state']}: {row.get('error') or 'no automatic retry'}")


def tick(plan_path: Path, attempt_id: str, *, scheduler=None, clock=time.time) -> dict:
    """Observe all executions before admitting dependency-ready stages up to the cap."""
    plan = load_pipeline(plan_path, verify=False)
    scheduler = scheduler or control.Slurm(timeout=10)
    with control._locked(plan):
        journal = _initial(plan, control._read(plan))
        if (not journal["attempts"] or journal["attempts"][-1]["id"] != attempt_id
                or journal.get("approved_digest") != plan["digest"]):
            raise ValueError("Worker has no current approved controller attempt")
        if journal["state"] == "COMPLETED":
            return _report(plan, journal)
        if journal["state"] not in _STOPPED:
            journal["state"] = "RUNNING"
        if journal["attempts"][-1]["cancel_requested"]:
            _stop(plan, journal, "BLOCKED", "Pipeline controller cancellation requested; no further jobs submitted")
        if clock() >= journal["deadline_at"]:
            _stop(plan, journal, "DEADLINE", "Pipeline approval deadline expired; no further jobs submitted. Existing stage jobs remain visible in status.")
        if journal["state"] not in _STOPPED:
            try:
                load_pipeline(plan_path)
            except (OSError, ValueError) as error:
                _stop(plan, journal, "BLOCKED", error)
        root = Path(plan["campaign_directory"])
        stages = plan["pipeline"]["stages"]
        rows = {}
        if any(saved["run_id"] for saved in journal["stages"].values()):
            try:
                report = status_report(root, scheduler=scheduler, include_pipelines=False)
                rows = {row["run_id"]: row for row in report["runs"]}
                if report["errors"]:
                    _stop(plan, journal, "BLOCKED", "; ".join(report["errors"]))
            except (OSError, ValueError, RuntimeError, KeyError) as error:
                _stop(plan, journal, "BLOCKED", error)
        # Never let an earlier ready stage outrun a later sibling's failed status.
        for stage in stages:
            saved = journal["stages"][stage["name"]]
            if saved["run_id"] is not None:
                try:
                    row = rows.get(saved["run_id"])
                    if row is None:
                        saved["execution_state"] = "UNKNOWN"
                        raise ValueError("Cannot resolve the exact saved stage execution")
                    _observe(plan, stage, saved, row, clock=clock)
                except (OSError, ValueError, RuntimeError, KeyError) as error:
                    _stop(plan, journal, "BLOCKED", error, stage["name"])
            elif saved["state"] in _STOPPED:
                _stop(plan, journal, saved["state"], saved["error"], stage["name"])
            if saved["state"] != "COMPLETED" and "deadline_at" in saved and clock() >= saved["deadline_at"]:
                _stop(plan, journal, "DEADLINE", f"Stage {stage['name']} deadline expired; no downstream jobs submitted", stage["name"])
        occupied = sum(saved.get("execution_state") in _OUTSTANDING for saved in journal["stages"].values())
        for stage in stages:
            if journal["state"] in _STOPPED:
                break
            saved = journal["stages"][stage["name"]]
            if saved["state"] == "COMPLETED" or saved.get("execution_state") in _OUTSTANDING:
                continue
            if not _ready(journal, stage):
                continue
            if "started_at" not in saved:
                now = clock()
                saved.update(started_at=now, deadline_at=min(journal["deadline_at"], now + stage["deadline_seconds"]))
                _save(plan, journal)
            if clock() >= min(journal["deadline_at"], saved["deadline_at"]):
                _stop(plan, journal, "DEADLINE", f"Stage {stage['name']} deadline expired; no further jobs submitted", stage["name"])
                break
            if occupied >= plan["pipeline"].get("concurrency", 1):
                continue
            preparing = saved["run_id"] is None
            if preparing:
                try:
                    launch, candidates, bindings = _bind(plan, journal, stage)
                    sources = [identity["run_id"] for identity in candidates]
                    saved.update(state="PREPARING", bindings=bindings, candidate_sources=candidates,
                                 source_runs=sources, preparation_key=f"pipeline:{plan['digest']}:{stage['name']}")
                    _save(plan, journal)
                    record = prepare_launch(
                        root, stage["launch"], launch_override=launch,
                        source_run=sources[0] if stage.get("source") and sources else None,
                        selection_name=plan["pipeline"].get("selection_name") if stage.get("source") == "source" else None,
                        source_runs=sources if stage.get("sources") else None,
                        worker_limit=plan.get("stage_workers", {}).get(stage["name"]),
                        preparation_key=saved["preparation_key"],
                        controller_override=Controller.model_validate(plan["pipeline"]["controller"]),
                    )
                    saved.update(run_id=record["run_id"], digest=record["digest"], state="WAITING",
                                 execution_state="WAITING", plan=record["plan"],
                                 result_directory=record["result_directory"])
                    _save(plan, journal)
                except AdmissionUnavailable as error:
                    saved.update(state="WAITING", execution_state="WAITING", error=str(error))
                    _save(plan, journal)
                    continue
                except (OSError, ValueError, RuntimeError, KeyError) as error:
                    _stop(plan, journal, "PREPARATION_FAILED", error, stage["name"])
                    break
            try:
                load_pipeline(plan_path)
                # Fresh preparation already checked bindings; a queued execution
                # must recheck them before its first scheduler side effect.
                if not preparing:
                    _bind(plan, journal, stage)
                if clock() >= min(journal["deadline_at"], saved["deadline_at"]):
                    _stop(plan, journal, "DEADLINE", "Deadline reached during preparation; stage remains unsubmitted", stage["name"])
                    break
                # Durable launch intents handle lost replies and controller crashes.
                # WAITING preparations reserve no workers and consume no active slot.
                saved["state"] = "SUBMITTING"
                _save(plan, journal)
                submitted = submit_launch(root, saved["run_id"], saved["digest"], scheduler=scheduler)
                if submitted["state"] == "active":
                    saved.update(state="SUBMITTED", execution_state="SUBMITTED")
                    saved.pop("error", None)
                else:
                    state, error = _execution_state(submitted["execution"])
                    _observe(plan, stage, saved, {"state": state, "error": error}, clock=clock)
                occupied += saved.get("execution_state") in _OUTSTANDING
                _save(plan, journal)
            except AdmissionUnavailable as error:
                saved.update(state="WAITING", execution_state="WAITING", error=str(error))
                _save(plan, journal)
            except (OSError, ValueError, RuntimeError, KeyError) as error:
                # Submission may have been accepted; retain its identity and close
                # admission until reconciliation, never silently retry science.
                saved["execution_state"] = "UNKNOWN"
                _stop(plan, journal, "BLOCKED", error, stage["name"])
                break
        if journal["state"] not in _STOPPED and all(saved["state"] == "COMPLETED" for saved in journal["stages"].values()):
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
        definitions = {stage["name"]: stage for stage in plan["pipeline"]["stages"]}
        for stage in result["stages"]:
            if stage["run_id"]:
                row = executions.get(stage["run_id"])
                stage["execution"] = row
                if row is not None:
                    try:
                        _observe(plan, definitions[stage["name"]], stage, row)
                    except (OSError, ValueError, RuntimeError, KeyError) as error:
                        stage.update(state="BLOCKED", error=str(error))
                        if result["state"] not in _STOPPED:
                            result.update(state="BLOCKED", error=str(error))
        result["outstanding"] = any(stage.get("execution_state") in _OUTSTANDING for stage in result["stages"])
    states = {stage["name"]: stage["state"] for stage in result["stages"]}
    for stage, definition in zip(result["stages"], plan["pipeline"]["stages"], strict=True):
        _, dependencies = _dependencies(definition)
        stage["waiting_for"] = sorted(name for name in dependencies
                                      if name != "source" and states[name] != "COMPLETED")
        stage["kind"] = plan["launches"][stage["name"]]["stage"]
        if stage.get("execution"):
            stage["phase"] = stage["execution"].get("phase", stage["state"])
        elif not journal["attempts"]:
            stage["phase"] = "Prepared pipeline; not submitted"
        elif stage["waiting_for"]:
            generators = [name for name in stage["waiting_for"]
                          if plan["launches"][name]["stage"] == "design"]
            barrier = "generation and committed database ingestion" if generators else "dependencies"
            stage["waiting_reason"] = f"Waiting for {barrier}: " + ", ".join(stage["waiting_for"])
            stage["phase"] = "WAITING_FOR_DEPENDENCIES"
        elif stage["state"] == "WAITING":
            stage["phase"] = "Dependency-ready; waiting for controller admission / campaign capacity"
        else:
            stage["phase"] = stage["state"]
    return result
