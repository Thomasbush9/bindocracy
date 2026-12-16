"""Campaign maintenance without new controllers or storage formats."""
from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import duckdb

from bindocracy.campaign import control
from bindocracy.runs.ingest import ingest_bundle
from bindocracy.runs.manifest import write_json_atomic
from bindocracy.runs.staging import read_collected, staged_digest, write_collected
from bindocracy.store import CampaignStore
from bindocracy.tools import collect_run

from .safety import Refusal, confined, execution_locks, executions, inspect_execution

CLEAN_SCOPE = (
    "Only completed executions' Snakemake filesystem-stat cache "
    "(plan/control/work/.snakemake/iocache/latest.pkl). "
    "Retains all metadata, locks, logs, task receipts, outputs, databases, configs, "
    "inputs, provenance and source assets; nothing needed to resume or re-ingest is removed."
)


def update_database(directory: Path, *, scheduler=None) -> dict:
    """Re-collect terminal immutable executions and use ordinary locked ingestion."""
    found, errors = executions(directory)
    report = {"schema_version": 1, "runs": [], "errors": errors,
              "counts": {"ingested": 0, "unchanged": 0, "refused": 0,
                         "succeeded": 0, "partial": 0, "failed": 0}}
    scheduler = scheduler or control.Slurm(timeout=10)
    for root, run_dir in found:
        row = {"campaign_directory": str(root), "run_id": run_dir.name}
        try:
            with execution_locks(root, run_dir, modifying=True):
                record, _, manifest, statuses = inspect_execution(root, run_dir, scheduler)
                bundle = confined(root, manifest.directory / "collected.json")
                marker = confined(root, manifest.directory / "ingested.json")
                database = Path(record["database"])
                confined(root, database.with_name(database.name + ".lock"))
                if marker.exists():
                    receipt = json.loads(marker.read_text())
                    if not isinstance(receipt, dict) or receipt.get("database") != str(database):
                        raise Refusal("Ingestion receipt is invalid or names a different database")
                collected = collect_run(manifest.directory / "run.json")
                outcome = collected.run.status.value
                if outcome not in {"succeeded", "partial", "failed"}:
                    raise Refusal(f"Collection is not terminal: {outcome}")
                if outcome == "succeeded" and any(s.status != "succeeded" for s in statuses):
                    raise Refusal("Collection claims success but task evidence records failure/partial work")
                if collected.run.run_id != manifest.run_id or collected.run.output_uri != manifest.run_dir:
                    raise Refusal("Collector changed the immutable run identity")
                if bundle.exists():
                    previous = read_collected(bundle)
                    if previous.run.parent_run_id is None and manifest.parent_run_id is not None:
                        previous = previous.model_copy(update={
                            "run": previous.run.model_copy(update={"parent_run_id": manifest.parent_run_id}),
                        })
                    if previous != collected:
                        raise Refusal("Re-collection differs from the preserved bundle; no evidence was overwritten")
                else:
                    temporary = confined(root, bundle.with_suffix(bundle.suffix + ".tmp"))
                    if temporary.exists():
                        raise Refusal(f"Unfinished staging write is retained: {temporary}")
                    write_collected(collected, bundle)
                inserted = ingest_bundle(record["database"], bundle)
                # The ordinary receipt is safe to repair; never manufacture task
                # success or the controller's generation.done marker.
                if not marker.exists():
                    temporary = confined(root, marker.with_suffix(marker.suffix + ".tmp"))
                    if temporary.exists():
                        raise Refusal(f"Unfinished receipt write is retained: {temporary}")
                    write_json_atomic(marker, {"database": record["database"], "inserted": inserted})
                action = "ingested" if inserted else "unchanged"
                report["counts"][action] += 1
                report["counts"][outcome] += 1
                row.update(action=action, outcome=outcome, database=record["database"],
                           native_run_id=manifest.run_id, parent_run_id=collected.run.parent_run_id,
                           n_produced=collected.run.n_produced, n_requested=collected.run.n_requested)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, duckdb.Error) as error:
            row.update(action="refused", error=str(error), next_step="Inspect bindocracy status; repair missing evidence or resume the exact run.")
            report["counts"]["refused"] += 1
        report["runs"].append(row)
    report["status"] = "attention" if errors or report["counts"]["refused"] else "ready"
    return report


def clean(directory: Path, *, apply: bool = False, yes: bool = False, scheduler=None) -> dict:
    """Preview by default; deletion requires both --apply and --yes.

    Only a known regular cache file is ever unlinked. No recursive deletion,
    symlink following, metadata pruning, or broad glob of temporary files.
    """
    if apply != yes:
        raise Refusal("Deletion requires both --apply and --yes; omit both to preview")
    found, errors = executions(directory)
    report = {"schema_version": 1, "preview": not apply, "scope": CLEAN_SCOPE,
              "runs": [], "errors": errors,
              "counts": {"candidates": 0, "deleted": 0, "bytes": 0, "refused": 0}}
    scheduler = scheduler or control.Slurm(timeout=10)
    for root, run_dir in found:
        row = {"campaign_directory": str(root), "run_id": run_dir.name, "files": []}
        try:
            with execution_locks(root, run_dir, modifying=apply):
                _, plan, manifest, statuses = inspect_execution(root, run_dir, scheduler)
                if any(s.status != "succeeded" for s in statuses):
                    raise Refusal("Failed/partial executions are retained intact for inspection and resume")
                artifacts = control._artifacts(plan)
                if any(not a["generation_complete"] or not a["ingested"] for a in artifacts):
                    raise Refusal("Completion and ingestion markers are required for cache cleanup")
                for name in ("generation.done", "ingested.json"):
                    confined(root, manifest.directory / name)
                database = confined(root, Path(plan["database"]))
                lock = confined(root, database.with_name(database.name + ".lock"))
                bundle = confined(root, manifest.directory / "collected.json")
                if not database.is_file() or not lock.is_file() or not bundle.is_file():
                    raise Refusal("Database, existing database lock and preserved bundle are required for cleanup")
                receipt = json.loads((manifest.directory / "ingested.json").read_text())
                if not isinstance(receipt, dict) or receipt.get("database") != str(database):
                    raise Refusal("Ingestion receipt is invalid or names a different database")
                with CampaignStore(database, read_only=True) as store:
                    stored = store.connection.execute(
                        "SELECT status, workflow_metadata->>'bundle_sha256' FROM runs WHERE run_id = ?",
                        [manifest.run_id],
                    ).fetchone()
                if stored != ("succeeded", staged_digest(bundle)):
                    raise Refusal("Database does not confirm successful ingestion of the preserved bundle")
                candidate = confined(root, run_dir / "plan" / "control" / "work" / ".snakemake" / "iocache" / "latest.pkl")
                if candidate.exists():
                    info = candidate.lstat()
                    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                        raise Refusal(f"Cache is not a single-link regular file: {candidate}")
                    protected = {
                        *plan.get("artifacts", {}), *plan.get("referenced_inputs", {}),
                        *(a.uri for a in read_collected(bundle).artifacts),
                        *(digest.uri for digest in manifest.inputs.values()),
                        *(str(manifest.path(a.path)) for a in manifest.provenance.values()),
                    }
                    if str(candidate) in protected or candidate.as_uri() in protected:
                        raise Refusal("Cache is referenced as an input or scientific artifact and must be retained")
                    if apply:
                        # Open every component relative to a held directory fd;
                        # a concurrent symlink replacement cannot redirect unlink.
                        _unlink_cache(root, candidate, info)
                        report["counts"]["deleted"] += 1
                    report["counts"]["candidates"] += 1
                    report["counts"]["bytes"] += info.st_size
                    row["files"].append({"path": str(candidate), "bytes": info.st_size})
                row["action"] = "deleted" if apply and row["files"] else "preview" if row["files"] else "nothing_to_clean"
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, duckdb.Error) as error:
            row.update(action="refused", error=str(error))
            report["counts"]["refused"] += 1
        report["runs"].append(row)
    report["status"] = "attention" if errors or report["counts"]["refused"] else "ready"
    return report


def _unlink_cache(root: Path, candidate: Path, expected: os.stat_result) -> None:
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for part in candidate.relative_to(root).parts[:-1]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = child
        current = os.stat(candidate.name, dir_fd=fd, follow_symlinks=False)
        if (current.st_dev, current.st_ino, current.st_mode, current.st_size, current.st_mtime_ns) != (
                expected.st_dev, expected.st_ino, expected.st_mode, expected.st_size, expected.st_mtime_ns):
            raise Refusal("Cache changed during inspection; preview again")
        os.unlink(candidate.name, dir_fd=fd)
    finally:
        os.close(fd)
