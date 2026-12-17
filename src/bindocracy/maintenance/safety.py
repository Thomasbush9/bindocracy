"""Read-only execution inspection and narrowly scoped filesystem guards."""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
import stat
from pathlib import Path

from bindocracy.campaign import control
from bindocracy.campaign.plan import load_plan
from bindocracy.config.load import sha256_file
from bindocracy.launches.status import _mapping, _roots
from bindocracy.runs.index import LaunchIdentity
from bindocracy.runs.manifest import RunManifest
from bindocracy.runs.status import read_task_status


class Refusal(ValueError):
    """Evidence is insufficient to modify this execution."""


def confined(root: Path, path: Path) -> Path:
    """Reject traversal and every symlink component, including dangling links."""
    root, path = Path(root).absolute(), Path(path).absolute()
    if ".." in path.parts or not path.is_relative_to(root):
        raise Refusal(f"Path escapes campaign: {path}")
    for component in (root, *(root / Path(*path.relative_to(root).parts[:i])
                              for i in range(1, len(path.relative_to(root).parts) + 1))):
        if component.is_symlink():
            raise Refusal(f"Refusing symlink: {component}")
    return path


def executions(directory: Path) -> tuple[list[tuple[Path, Path]], list[str]]:
    directory = Path(directory).expanduser().absolute()
    if ".." in directory.parts or any(p.is_symlink() for p in (directory, *directory.parents)):
        raise Refusal(f"Use a direct directory path without traversal or symlinks: {directory}")
    if any((p / "campaign.yaml").exists() for p in (directory, *directory.parents)):
        roots, errors = _roots(directory)
        return _campaign_executions(roots, errors)
    # The status discovery helper resolves registered roots. Reject links before
    # that normalization can hide them from a destructive caller.
    start = directory.parent if directory.is_file() else directory
    registries = [p / ".bindocracy" / "campaigns.json" for p in (start, *start.parents)]
    project = next((p / "bindocracy.yaml" for p in (start, *start.parents)
                    if (p / "bindocracy.yaml").exists()), None)
    if project is not None:
        if project.is_symlink():
            raise Refusal(f"Refusing project symlink: {project}")
        project_root = Path(_mapping(project).get("project_dir", project.parent))
        if not project_root.is_absolute():
            project_root = project.parent / project_root
        registries.append(project_root / ".bindocracy" / "campaigns.json")
    for registry in registries:
        if registry.exists() or registry.is_symlink():
            if ".." in registry.parts or any(p.is_symlink() for p in (registry, *registry.parents)):
                raise Refusal(f"Refusing campaign registry symlink/traversal: {registry}")
            entries = json.loads(registry.read_text())
            if isinstance(entries, list):
                for entry in entries:
                    if isinstance(entry, str):
                        path = Path(entry)
                        if ".." in path.parts or any(p.is_symlink() for p in (path, *path.parents)):
                            raise Refusal(f"Refusing registered campaign symlink/traversal: {path}")
    roots, errors = _roots(directory)
    return _campaign_executions(roots, errors)


def _campaign_executions(roots: list[Path], errors: list[str]):
    found = []
    for root in roots:
        try:
            confined(root, root / "campaign.yaml")
            if not (root / "campaign.yaml").is_file():
                raise Refusal(f"Campaign is unavailable: {root}")
            runs = confined(root, root / "runs")
            if runs.exists():
                found.extend((root, path) for path in sorted(runs.iterdir()))
        except (OSError, ValueError) as error:
            errors.append(str(error))
    return found, errors


@contextlib.contextmanager
def execution_locks(root: Path, directory: Path, *, modifying: bool):
    """Take existing launch/journal locks without creating anything in preview."""
    with contextlib.ExitStack() as stack:
        for path in (root / ".bindocracy" / "launch.lock", directory / "plan" / "control" / "journal.lock"):
            confined(root, path)
            if not path.exists():
                if modifying:
                    raise Refusal(f"Missing execution lock; inspect this run with bindocracy status: {path}")
                continue
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            handle = stack.enter_context(os.fdopen(fd, "rb"))
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise Refusal(f"Lock is not a regular file: {path}")
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise Refusal(f"Execution is being modified: {path}") from error
        yield


def inspect_execution(root: Path, directory: Path, scheduler) -> tuple[dict, dict, RunManifest, list]:
    """Require frozen identity, exact terminal scheduler evidence and ended tasks.

    Unlike control.status this does not reconcile/write the journal. A stale
    terminal journal alone is not permission to delete or ingest anything.
    """
    record_path = confined(root, directory / "manifest.json")
    record = json.loads(record_path.read_text())
    if not isinstance(record, dict) or record.get("schema_version") != 1:
        raise Refusal("Unsupported execution manifest schema")
    identity = LaunchIdentity.model_validate({key: record[key] for key in LaunchIdentity.model_fields
                                              if key in record}).model_dump(mode="json")
    if record["run_id"] != directory.name:
        raise Refusal("Execution directory and run identity disagree")
    expected = {
        "plan": directory / "plan" / "plan.json",
        "database": root / "campaign.duckdb",
        "result_directory": directory / "results" / directory.name,
        "campaign_config": directory / "inputs" / "campaign.yaml",
        "launch_config": directory / "inputs" / "launch.yaml",
    }
    for key, path in expected.items():
        confined(root, path)
        if record.get(key) != str(path):
            raise Refusal(f"Execution has inconsistent {key}")
    plan = load_plan(expected["plan"], verify=False)
    if plan.get("benchmark") or plan.get("attempt_id"):
        raise Refusal("Benchmark executions require their owning controller")
    if ({**plan.get("launch", {}), "parent_run_ids": plan.get("launch", {}).get("parent_run_ids", [])}
            != {**identity, "parent_run_ids": identity.get("parent_run_ids", [])}
            or plan["database"] != record["database"]):
        raise Refusal("Execution and frozen plan identities disagree")
    if len(plan["runs"]) != 1:
        raise Refusal("Expected one immutable launch execution")
    manifest_path = expected["result_directory"] / "run.json"
    if plan["runs"][0]["manifest"] != str(manifest_path):
        raise Refusal("Execution and frozen plan result paths disagree")
    confined(root, manifest_path)
    confined(root, directory / "plan" / "control" / "journal.json")
    journal = control._read(plan)
    if not journal["attempts"] or any(not attempt["jobs"] for attempt in journal["attempts"]):
        raise Refusal("No complete scheduler submission evidence; run bindocracy status")
    rows = scheduler.snapshot(journal["attempts"][0]["created_at"])
    by_tag = {}
    for row in rows:
        by_tag.setdefault(row["tag"], []).append(row)
    for attempt in journal["attempts"]:
        for job in attempt["jobs"]:
            if job["state"] == "NOT_SUBMITTED" and job["id"] is None:
                continue
            matches = by_tag.get(job["tag"], [])
            if len(matches) != 1 or job["id"] is None or matches[0]["id"] != job["id"]:
                raise Refusal("Unknown scheduler outcome for an exact submission intent; run bindocracy status")
            if matches[0]["state"] not in control._TERMINAL:
                raise Refusal(f"Refusing active/unknown scheduler job {job['id']}: {matches[0]['state']}")
    manifest = RunManifest.read(manifest_path)
    if (manifest.name != directory.name or manifest.tool != record["tool"]
            or manifest.run_dir != record["result_directory"]
            or manifest.kind.value != ("generate" if record["stage"] == "design" else "evaluate")):
        raise Refusal("Native run manifest does not match frozen launch")
    # Verify the archived scientific closure, not today's installation/source tree.
    for path, digest in plan.get("artifacts", {}).items():
        candidate = confined(root, Path(path))
        if sha256_file(candidate) != digest:
            raise Refusal(f"Frozen artifact changed: {candidate}")
    if str(manifest_path) not in plan.get("artifacts", {}):
        raise Refusal("Frozen plan does not bind the native run manifest")
    for archive in manifest.provenance.values():
        candidate = confined(root, manifest.path(archive.path))
        if sha256_file(candidate) != archive.sha256:
            raise Refusal(f"Archived provenance changed: {candidate}")
    for digest in manifest.inputs.values():
        path = Path(digest.uri)
        if ".." in path.parts or any(p.is_symlink() for p in (path, *path.parents)):
            raise Refusal(f"Refusing input symlink/traversal: {path}")
    manifest.verify_inputs()
    if not manifest.tasks:
        raise Refusal("No planned tasks")
    statuses = []
    for task in manifest.tasks:
        for relative in (task.directory, task.status, task.designs, task.log):
            confined(root, manifest.path(relative))
        status = read_task_status(manifest.path(task.status))
        if status is None or status.task_id != task.task_id or status.finished_at is None:
            raise Refusal(f"Task {task.task_id} has missing, mismatched or incomplete completion evidence")
        if status.status == "succeeded" and (status.exit_code not in (None, 0)
                                             or not manifest.path(task.designs).is_file()):
            raise Refusal(f"Task {task.task_id} claims success without successful output evidence")
        statuses.append(status)
    if record["stage"] == "score":
        parent_ids = manifest.parent_run_ids
        sources = record.get("parent_run_ids") or ([record["parent_run_id"]] if record.get("parent_run_id") else [])
        if not parent_ids or len(parent_ids) != len(sources):
            raise Refusal("Scoring manifest lacks authoritative frozen parent UUIDs; no parent was inferred")
        for source, parent_id in zip(sources, parent_ids, strict=True):
            parent_path = confined(root, root / "runs" / source / "results" / source / "run.json")
            parent = RunManifest.read(parent_path)
            if parent.run_id != parent_id or parent.name != source:
                raise Refusal("Frozen scoring parent and execution provenance disagree")
    return record, plan, manifest, statuses
