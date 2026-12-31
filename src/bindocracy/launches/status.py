"""Campaign status from immutable execution records and exact scheduler intents."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

from bindocracy.campaign import control
from bindocracy.campaign.plan import load_plan
from bindocracy.cli_output import human_style
from bindocracy.runs.index import LaunchIdentity

_IDENTITY = ("campaign", "target", "tool", "config", "run_id", "stage", "parent_run_id", "parent_run_ids", "selection_name")
_PATHS = ("plan", "database", "result_directory", "campaign_config", "launch_config")


def _mapping(path: Path) -> dict:
    value = yaml.safe_load(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected a mapping: {path}")  # noqa: TRY004 - invalid serialized input
    return value


def _roots(directory: Path) -> tuple[list[Path], list[str]]:
    """Use only the enclosing campaign or explicit project registry, never a scan."""
    start = directory.parent if directory.is_file() else directory
    parents = (start, *start.parents)
    for parent in parents:
        if (parent / "campaign.yaml").is_file():
            return [parent], []
    registry = next((parent / ".bindocracy" / "campaigns.json" for parent in parents
                     if (parent / ".bindocracy" / "campaigns.json").is_file()), None)
    if registry is None:
        project = next((parent / "bindocracy.yaml" for parent in parents
                        if (parent / "bindocracy.yaml").is_file()), None)
        if project is not None:
            try:
                root = Path(_mapping(project)["project_dir"])
                registry = (root if root.is_absolute() else project.parent / root) / ".bindocracy" / "campaigns.json"
            except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
                return [], [f"Cannot discover campaigns from {project}: {error}"]
    if registry is None or not registry.exists():
        return [], [f"No campaign or project campaign registry found from {directory}"]
    try:
        entries = json.loads(registry.read_text())
        if not isinstance(entries, list):
            raise ValueError("registry must be a list of absolute campaign directories")  # noqa: TRY004 - invalid JSON
        roots, errors = [], []
        for entry in entries:
            if not isinstance(entry, str) or not Path(entry).is_absolute():
                errors.append(f"Invalid campaign registry entry in {registry}: {entry!r}")
                continue
            root = Path(entry).resolve()
            if root not in roots:
                roots.append(root)
        return roots, errors
    except (OSError, ValueError) as error:
        return [], [f"Cannot read campaign registry {registry}: {error}"]


def _state(view: dict) -> tuple[str, str | None]:
    if view.get("scheduler_error"):
        return "UNKNOWN", view["scheduler_error"]
    artifact_errors = [artifact["error"] for artifact in view["artifacts"] if artifact.get("error")]
    if artifact_errors:
        return "UNKNOWN", "; ".join(artifact_errors)
    if not view["attempts"]:
        return "WAITING", None
    latest = view["attempts"][-1]
    jobs = latest["jobs"]
    if not jobs or view["state"] == "unknown":
        return "UNKNOWN", "Scheduler has not confirmed every submission intent."
    if view["state"] == "completed":
        return "COMPLETED", None
    if view["state"] in {"cancelled", "cancelling"}:
        return view["state"].upper(), None
    if view["state"] == "active":
        active = {job["state"] for job in jobs if job["state"] not in control._TERMINAL}
        if active == {"PENDING"}:
            return "PENDING", None
        if active <= {"RUNNING", "COMPLETING", "PENDING"}:
            return "RUNNING", None
        return min(active), None
    outcomes = {artifact["task_state"] for artifact in view["artifacts"]}
    if "partial" in outcomes or "succeeded" in outcomes and outcomes != {"succeeded"}:
        return "PARTIAL", "Some task results failed, are partial, or are missing; successful outputs are preserved."
    if "failed" in outcomes:
        return "FAILED", "Tasks failed even if their Slurm workers completed; inspect the task logs."
    if any(job["state"] in control._TERMINAL - {"COMPLETED", "CANCELLED"} for job in jobs):
        return "FAILED", "One or more scheduler jobs failed or were not submitted."
    if any(job["state"] == "CANCELLED" for job in jobs):
        return "CANCELLED", None
    return "INCOMPLETE", "Scheduler jobs finished, but completed and ingested results are not confirmed."


def _progress(row: dict) -> dict:
    tasks = [task for artifact in row.get("artifacts", []) for task in artifact["tasks"]]
    jobs = row["jobs"]
    workers = [job for job in jobs if job["role"] == "worker"]
    controllers = [job for job in jobs if job["role"] == "controller"]
    succeeded = sum(task["status"] == "succeeded" and task["output_exists"] for task in tasks)
    return {
        "requested": len(tasks), "succeeded": succeeded, "not_successful": len(tasks) - succeeded,
        "workers_queued": sum(job["state"] == "PENDING" for job in workers),
        "workers_active": sum(job["state"] in {
            "RUNNING", "COMPLETING", "CONFIGURING", "SUSPENDED", "RESIZING", "REQUEUED",
        } for job in workers),
        "controllers_active": sum(job["state"] not in control._TERMINAL | {"UNKNOWN"}
                                  for job in controllers),
    }


def _phase(row: dict) -> str:
    if row["state"] == "WAITING":
        return "Prepared, not submitted to Slurm"
    if row["state"] in {"UNKNOWN", "FAILED", "PARTIAL", "CANCELLED", "INCOMPLETE", "PREPARATION_FAILED"}:
        return row.get("error") or row["state"]
    if row["state"] == "COMPLETED":
        return "Completed; outputs collected and ingestion recorded"
    progress = row["progress"]
    if progress["requested"] and progress["succeeded"] == progress["requested"]:
        if not all(item["ingested"] for item in row.get("artifacts", [])):
            return "Workers succeeded; collection / database ingestion pending"
        return "Ingestion recorded; waiting for controller completion"
    if progress["workers_active"]:
        return "Workers executing"
    if progress["workers_queued"]:
        return "Workers queued in Slurm"
    return "Controller preparing or submitting workers; not a generation job"


def progress_text(row: dict) -> str:
    progress = row.get("progress")
    if progress is None:
        return ""
    return (
        f"Tasks: {progress['succeeded']}/{progress['requested']} succeeded; "
        f"{progress['not_successful']} not successful yet. "
        f"Workers: {progress['workers_active']} active, {progress['workers_queued']} queued. "
        f"Controllers: {progress['controllers_active']} active (not design jobs)."
    )


def _run(manifest_path: Path, root: Path, scheduler) -> dict:
    row = {
        **dict.fromkeys(_IDENTITY), "created_at": None, "state": "UNKNOWN", "jobs": [],
        "campaign_directory": str(root), "run_directory": str(manifest_path.parent),
        "manifest": str(manifest_path), "resources": {},
        **dict.fromkeys(_PATHS),
    }
    try:
        manifest = json.loads(manifest_path.read_text())
        if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
            raise ValueError("unsupported execution manifest schema")
        launch = LaunchIdentity.model_validate({key: manifest[key] for key in _IDENTITY if key in manifest})
        row.update(launch.model_dump(mode="json"))
        details = {key: manifest[key] for key in (*_PATHS, "created_at", "resources")}
        if not isinstance(details["resources"], dict):
            raise ValueError("execution resources must be a mapping")  # noqa: TRY004 - invalid JSON
        for key in _PATHS:
            if not isinstance(details[key], str) or not Path(details[key]).is_absolute():
                raise ValueError(f"execution {key} must be an absolute path")
        row.update(details)
        if "effective_target" in manifest:
            row["hotspots"] = manifest["effective_target"]["hotspots"]
        plan_path = Path(row["plan"])
        if not plan_path.is_file():
            row.update(state="PREPARATION_FAILED", error="Preparation did not publish a frozen plan; no jobs are queued.")
            return row
        # Historical status checks identity, not the installed source or live authoring files.
        plan = load_plan(plan_path, verify=False)
        if LaunchIdentity.model_validate(plan.get("launch")) != launch:
            raise ValueError("execution manifest and frozen plan have different launch identities")
        if plan["database"] != row["database"] or str(Path(plan["runs"][0]["manifest"]).parent) != row["result_directory"]:
            raise ValueError("execution manifest and frozen plan have different result paths")
        row["digest"] = plan["digest"]
        view = control.status(plan_path, scheduler=scheduler, _expected_digest=plan["digest"])
        row["state"], explanation = _state(view)
        if explanation:
            row["error"] = explanation
        row["artifacts"] = view["artifacts"]
        row["task_counts"] = {}
        for artifact in view["artifacts"]:
            for state, count in artifact["task_counts"].items():
                row["task_counts"][state] = row["task_counts"].get(state, 0) + count
        for attempt in view["attempts"]:
            for job in attempt["jobs"]:
                row["jobs"].append({
                    **job, "attempt_id": attempt["id"],
                    "stage": job.get("stage", "controller" if job["role"] == "controller" else launch.stage),
                    "gpus": job.get("gpus"), "reason": job.get("reason"), "elapsed": job.get("elapsed"),
                })
    except (OSError, ValueError, KeyError, TypeError, control.CampaignError) as error:
        row.update(state="UNKNOWN", error=str(error))
    row["progress"] = _progress(row)
    row["phase"] = _phase(row)
    return row


def _pipelines(root: Path, filters: dict, scheduler, executions: dict) -> list[dict]:
    """Inspect explicit pipeline revision directories, never walk a result tree."""
    from bindocracy.pipelines.execution import pipeline_status
    from bindocracy.pipelines.planning import load_pipeline

    rows = []
    for path in sorted((root / "pipelines").glob("*/plans/*/plan.json")):
        row = {"name": path.parents[2].name, "plan": str(path), "campaign_directory": str(root),
               "campaign": None, "target": None, "state": "UNKNOWN", "stages": [], "attempts": []}
        try:
            plan = load_pipeline(path, verify=False)
            row.update(campaign=plan.get("campaign"), target=plan.get("target"))
            if row["campaign"] is None or row["target"] is None:
                # Older frozen plans predate the explicit identity fields.
                snapshot = next(Path(saved) for saved in plan["snapshots"]
                                if Path(saved).name.endswith("-campaign.yaml"))
                document = _mapping(snapshot)
                row.update(campaign=document["name"], target=document["target"]["name"])
            if any(filters[key] is not None and row[key] != filters[key] for key in ("campaign", "target")):
                continue
            stages = {
                stage["name"]: {**stage, "tool": plan["launches"][stage["name"]]["tool"]}
                for stage in plan["pipeline"]["stages"]
                if (filters["tool"] is None or plan["launches"][stage["name"]]["tool"] == filters["tool"])
                and (filters["config"] is None or stage["launch"] == filters["config"])
            }
            if not stages:
                continue
            report = pipeline_status(path, scheduler=scheduler, executions=executions)
            row.update(report)
            row["stages"] = [
                {**stage, "tool": stages[stage["name"]]["tool"], "config": stages[stage["name"]]["launch"]}
                for stage in report["stages"] if stage["name"] in stages
            ]
        except (OSError, ValueError, KeyError, TypeError, StopIteration, control.CampaignError) as error:
            row.update(state="UNKNOWN", error=str(error))
        rows.append(row)
    return rows


def _authored(root: Path, filters: dict, scheduler, executions: dict, pipelines: list[dict]) -> list[dict]:
    from bindocracy.launches.runs import RunDocument, _completion_state
    from bindocracy.pipelines.execution import pipeline_status

    # Filtered pipeline rows omit stages and cannot establish whole-run completion.
    observations = {row["plan"]: row for row in pipelines} if filters["tool"] is None and filters["config"] is None else {}
    campaign = None
    rows = []
    for path in sorted((root / "runs").glob("*/run.yaml")):
        row = {"name": path.parent.name, "config": str(path), "campaign_directory": str(root),
               "campaign": None, "target": None, "state": "UNKNOWN", "plan": None}
        try:
            if campaign is None:
                campaign = _mapping(root / "campaign.yaml")
            row.update(campaign=campaign["name"], target=campaign["target"]["name"])
            document = RunDocument.model_validate(_mapping(path))
            if document.name != path.parent.name:
                raise ValueError("Authored run name differs from its directory")
            if any(filters[key] is not None and row[key] != filters[key] for key in ("campaign", "target")):
                continue
            if filters["config"] not in (None, document.name):
                continue
            if filters["tool"] is not None and not any(
                _mapping(path.parent / filename).get("tool") == filters["tool"]
                for filename in (*document.generators.values(), *document.scorers.values())
            ):
                continue
            row.update(enabled=document.enabled, state="EDITABLE" if document.enabled else "DISABLED")
            receipt = path.parent / "execution.json"
            if receipt.exists():
                saved = json.loads(receipt.read_text())
                row["plan"] = saved["plan"]
                observed = observations.get(saved["plan"])
                if observed is None:
                    observed = pipeline_status(Path(saved["plan"]), scheduler=scheduler, executions=executions)
                row["state"] = _completion_state(root, observed)
                row["stages"] = observed["stages"]
        except (OSError, ValueError, KeyError, TypeError, control.CampaignError) as error:
            row.update(state="UNKNOWN", error=str(error))
        rows.append(row)
    return rows


def status_report(directory: Path, *, campaign: str | None = None, target: str | None = None,
                  tool: str | None = None, config: str | None = None, scheduler=None,
                  include_pipelines: bool = True) -> dict:
    """Report each recorded execution; an unsubmitted prepared plan is WAITING."""
    directory = Path(directory).expanduser().resolve()
    roots, errors = _roots(directory)
    filters = {"campaign": campaign, "target": target, "tool": tool, "config": config}
    rows = []
    pipelines = []
    authored = []
    for root in roots:
        if not (root / "campaign.yaml").is_file():
            errors.append(f"Registered campaign is unavailable: {root}")
            continue
        try:
            runs = root / "runs"
            manifests = sorted(
                path / "manifest.json" for path in runs.iterdir()
                if path.is_dir() and not (path / "run.yaml").is_file()
            ) if runs.exists() else []
            executions = {}
            for path in manifests:
                row = _run(path, root, scheduler)
                if row["run_id"] is not None:
                    executions[row["run_id"]] = row
                # Keep unidentifiable records visible rather than silently losing corrupt runs.
                if all(value is None or row[key] in (None, value) for key, value in filters.items()):
                    rows.append(row)
            if include_pipelines:
                observed = _pipelines(root, filters, scheduler, executions)
                pipelines.extend(observed)
                authored.extend(_authored(root, filters, scheduler, executions, observed))
        except OSError as error:
            errors.append(f"Cannot inspect campaign {root}: {error}")
    rows.sort(key=lambda row: tuple(row.get(key) or "" for key in ("target", "campaign", "run_id", "manifest")))
    return {"schema_version": 1, "directory": str(directory), "filters": filters,
            "runs": rows, "authored_runs": authored, "pipelines": pipelines, "errors": errors}


def render_status(report: dict) -> str:
    """Render grouped, aligned human output without introducing ANSI into pipes."""
    def style(text, **kwargs):
        return human_style(text, **kwargs) if sys.stdout.isatty() else text

    colors = {"COMPLETED": "green", "FAILED": "red", "PARTIAL": "yellow", "PREPARATION_FAILED": "red",
              "UNKNOWN": "yellow", "INCOMPLETE": "yellow", "PENDING": "yellow",
              "RUNNING": "green", "WAITING": "cyan"}
    groups = {}
    for row in report["runs"]:
        groups.setdefault((row.get("target"), row.get("campaign"), row["campaign_directory"]), []).append(row)
    lines = []
    for run in report.get("authored_runs", []):
        lines.append(style(
            f"Run {run['name']}: {run['state']} "
            f"(Target: {run.get('target') or '?'} / Campaign: {run.get('campaign') or '?'})",
            bold=True,
        ))
        lines.append(f"  Config: {run['config']}")
        if run.get("error"):
            lines.append(f"  {run['error']}")
    headers = ("TOOL", "CONFIG", "RUN", "STAGE", "JOB STATE", "SLURM ID", "GPUs", "ELAPSED")
    for (target, campaign, directory), rows in groups.items():
        if lines:
            lines.append("")
        lines.append(style(f"Target: {target or '?'} / Campaign: {campaign or '?'}", bold=True))
        lines.append(f"  {directory}")
        entries = []
        for row in rows:
            jobs = row["jobs"] or [None]
            for job in jobs:
                values = (
                    row.get("tool"), row.get("config"), row.get("run_id"),
                    job["stage"] if job else row.get("stage"),
                    job["state"] if job else row["state"], job["id"] if job else None,
                    job["gpus"] if job else row.get("resources", {}).get("gpus"),
                    job["elapsed"] if job else None,
                )
                entries.append((tuple("-" if value is None else str(value) for value in values), row, job))
        widths = [max(len(headers[index]), *(len(values[index]) for values, _, _ in entries))
                  for index in range(len(headers))]
        lines.append(style("  ".join(value.ljust(width) for value, width in zip(headers, widths)), bold=True))
        for values, row, job in entries:
            cells = [value.ljust(width) for value, width in zip(values, widths)]
            cells[4] = style(cells[4], fg=colors.get(values[4], "white"))
            lines.append("  ".join(cells).rstrip())
            if job and job.get("reason"):
                lines.append(f"  {job['id']}: {job['reason']}")
            if job and job.get("error"):
                lines.append(f"  {job['id'] or 'submission'}: {job['error']}")
            if job is None or job is row["jobs"][-1]:
                if row["jobs"]:
                    lines.append(style(f"  {row['run_id']}: {row['state']}", fg=colors.get(row["state"], "white")))
                if row.get("phase"):
                    lines.append(f"  Phase: {row['phase']}")
                if row.get("progress"):
                    lines.append(f"  {progress_text(row)}")
                counts = row.get("task_counts", {})
                if counts:
                    summary = ", ".join(f"{counts[state]} {state}" for state in
                                        ("succeeded", "partial", "failed", "missing", "invalid") if counts.get(state))
                    lines.append(f"  Tasks: {summary}")
                if "hotspots" in row:
                    lines.append(f"  {row['run_id']} hotspots: " + (", ".join(row["hotspots"]) or "none"))
                if row.get("error"):
                    lines.append(f"  {row['error']}")
                    if row.get("result_directory"):
                        lines.append(f"  Logs: {row['result_directory']}/logs")
    for pipeline in report.get("pipelines", []):
        if lines:
            lines.append("")
        lines.append(style(
            f"Pipeline {pipeline['name']}: {pipeline['state']} "
            f"(Target: {pipeline.get('target') or '?'} / Campaign: {pipeline.get('campaign') or '?'})",
            bold=True,
        ))
        lines.append(f"  Plan: {pipeline['plan']}")
        for stage in pipeline["stages"]:
            state = (stage.get("execution") or {}).get("state", stage["state"])
            lines.append(f"  {stage['name']}: {stage['tool']}/{stage['config']} "
                         f"{state} — {stage.get('run_id') or 'not prepared'}")
            if stage.get("waiting_reason"):
                lines.append(f"    {stage['waiting_reason']}")
            if stage.get("error"):
                lines.append(f"    {stage['error']}")
        for attempt in pipeline["attempts"]:
            for job in attempt["jobs"]:
                lines.append(f"  Controller {job['id'] or 'unconfirmed'}: {job['state']} (CPU orchestration)")
        if pipeline.get("error"):
            lines.append(f"  {pipeline['error']}")
    if not groups and not report.get("pipelines") and not report.get("authored_runs"):
        lines.append("No recorded runs match the filters.")
    lines.extend(style(f"Error: {error}", fg="yellow") for error in report.get("errors", []))
    return "\n".join(lines)
