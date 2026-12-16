"""Read a finished RFD4-Proteina run directory into normalized records.

RFD4 splits what a design *is* across two places, and neither one is sufficient:

* `inference_metrics/per_example_metrics.csv` -- one row per design, and the only place the seed
  and the design's identity are written. Under `~metrics` all 44 of its columns are configuration
  and paths: **there is not one score in it**, by design, because this harness scores with its own
  evaluators.
* `inference_samples/<example_id>/<example_id>_generated.cif` -- the design itself, and the only
  place its **sequence** exists. RFD4 co-generates sequence and structure, so the binder arrives
  as a complex rather than a backbone needing inverse folding, but the table never names the
  sequence. It is read from the CIF's `entity_poly` category.

So a design is a CSV row joined to a CIF, and a row whose CIF is missing or unreadable is a design
that was counted but cannot be recorded. Each of those is counted separately rather than being
allowed to look like a shortfall in generation.

Two things this deliberately does not do:

* **It does not trust the paths in the table.** `designed_structure_path` is absolute, written by
  the process that ran, so it is wrong the moment a run directory is moved or copied. The design's
  location under `out_dir` is fixed by RFD4's own naming, so it is derived instead.
* **It writes no decisions and no metrics.** RFD4 judges nothing here, so `n_passed` is None
  rather than 0 -- zero would report that everything failed a filter that never ran.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

from bindocracy.adapters.base import CollectionError, OutputAdapter
from bindocracy.adapters.common import (
    artifact,
    provenance_artifacts,
    read_manifest,
    run_status,
    run_window,
    unique_by_uri,
)
from bindocracy.runs.manifest import RunManifest, TaskPlan
from bindocracy.runs.status import read_task_status
from bindocracy.store.records import (
    ArtifactRecord,
    CandidateType,
    CollectedRun,
    DesignRecord,
    RunRecord,
    stable_id,
)
from bindocracy.tools.rfd4_proteina.launch import SAMPLES_DIR

_SEQUENCE = re.compile(r"[A-Z]+")

# A column RFD4 only writes when the metrics tree was composed. The harness runs with `~metrics`,
# so finding one means a run scored itself and this adapter is dropping the verdict -- worth
# recording rather than ignoring.
_SELF_SCORED = re.compile(r"\.pass$|^oracle[_.]|^refolded")


class RFD4ProteinaOutputAdapter(OutputAdapter):
    tool = "rfd4_proteina"

    def collect(self, run_dir: Path, run: RunRecord) -> CollectedRun:
        manifest = read_manifest(run_dir)
        if manifest.run_id != run.run_id:
            raise CollectionError(
                f"run {run.run_id} does not match manifest run {manifest.run_id}"
            )
        target_chain = _target_chain(manifest)

        designs: list[DesignRecord] = []
        artifacts: list[ArtifactRecord] = []
        seen: set[str] = set()
        per_task: dict[str, Any] = {}
        self_scored: set[str] = set()
        complete = True

        for task in manifest.tasks:
            status = read_task_status(run_dir / task.status)
            rows, rejected = _read_rows(run_dir / task.designs, task, seen)
            self_scored |= _self_scored_columns(rows)

            structures = {"n_missing_structure": 0, "n_unreadable_structure": 0}
            for row in rows:
                relative = _structure_relative(task, row["example_id"])
                parsed = _binder_sequence(run_dir / relative, target_chain)
                if parsed is None:
                    key = (
                        "n_missing_structure"
                        if not (run_dir / relative).is_file()
                        else "n_unreadable_structure"
                    )
                    structures[key] += 1
                    continue
                design = _design_record(run.run_id, row, task, parsed, manifest)
                designs.append(design)
                record = artifact(
                    run_dir, run.run_id, relative, "design_structure", design_id=design.design_id
                )
                if record is not None:
                    artifacts.append(record)
                chain = _chain_relative(run_dir, row)
                if chain is not None:
                    chain_record = artifact(
                        run_dir, run.run_id, chain, "binder_chain", design_id=design.design_id
                    )
                    if chain_record is not None:
                        artifacts.append(chain_record)

            recorded = len(rows) - structures["n_missing_structure"] - structures[
                "n_unreadable_structure"
            ]
            # Checked per task, never in aggregate: a run-level count lets one task's shortfall
            # hide behind another's surplus. RFD4 applies no filter of its own, so the table should
            # hold exactly what the task asked for.
            shortfall = task.n_requested - len(rows)
            if shortfall or recorded != len(rows):
                complete = False
            per_task[f"{task.task_id:04d}"] = {
                "status": status.status if status else "missing",
                "n_requested": task.n_requested,
                "n_rows": len(rows),
                # Rows whose design could be read in full. Lower than n_rows means designs were
                # generated and counted but cannot be recorded, which is not a generation
                # shortfall and must not read as one.
                "n_recorded": recorded,
                "n_shortfall": max(shortfall, 0),
                **structures,
                **rejected,
            }
            artifacts.extend(_task_artifacts(run_dir, run.run_id, task))

        artifacts.extend(
            provenance_artifacts(run_dir, run.run_id, manifest, {"spec": "condition_spec"})
        )
        statuses = [read_task_status(run_dir / task.status) for task in manifest.tasks]
        started, finished = run_window(statuses)

        details: dict[str, Any] = {"tasks": per_task}
        if self_scored:
            # The run composed metrics after all. Say so: the scores are in the table and nothing
            # here is reading them.
            details["self_scored_columns_ignored"] = sorted(self_scored)

        collected_run = run.model_copy(update={
            "status": run_status(len(designs), statuses, complete=complete),
            "n_requested": manifest.designs_per_task * len(manifest.tasks),
            # RFD4 keeps every design it draws, so attempted and produced are the same number
            # unless a design could not be read back.
            "n_attempted": sum(task["n_rows"] for task in per_task.values()),
            "n_produced": len(designs),
            # RFD4 judges nothing under `~metrics`. None, not 0: zero would claim every design
            # failed a filter that never ran.
            "n_passed": None,
            "count_details": details,
            "started_at": started,
            "finished_at": finished,
        })
        return CollectedRun(
            run=collected_run,
            designs=tuple(designs),
            artifacts=tuple(unique_by_uri(artifacts)),
        )

    def succeeded(self, run_dir: Path) -> bool:
        manifest = read_manifest(run_dir)
        target_chain = _target_chain(manifest)
        for task in manifest.tasks:
            rows, _ = _read_rows(run_dir / task.designs, task, set())
            if not rows:
                return False
            # One readable design is the difference between a run that produced something and a
            # table of rows whose structures are all gone.
            if not any(
                _binder_sequence(
                    run_dir / _structure_relative(task, row["example_id"]), target_chain
                )
                for row in rows
            ):
                return False
        return True


def _target_chain(manifest: RunManifest) -> str:
    """The campaign's target chain, from the stored config.

    What tells the target apart from the binder in a generated complex: the target keeps the chain
    it had in the input, and the binder is the chain that was not there.
    """
    chain = manifest.config.general_config_json["target"]["chain_id"]
    return str(chain).upper()


def _structure_relative(task: TaskPlan, example_id: str) -> str:
    """Where RFD4 writes one design, relative to the run directory.

    Derived rather than read from `designed_structure_path`, which is an absolute path belonging
    to the machine and directory the run happened in.
    """
    return f"{task.directory}/{SAMPLES_DIR}/{example_id}/{example_id}_generated.cif"


def _chain_relative(run_dir: Path, row: dict[str, str]) -> str | None:
    """The binder-only CIF, if it is still inside this run directory.

    Best effort on purpose. RFD4 stages these under
    `inference_samples/foldseek_input_chains/<hash>/<task>/` and deletes them once FoldSeek
    clustering finishes, and the column is an absolute path from the original run -- so it is
    recorded when it is really there and skipped otherwise, rather than asserted.
    """
    raw = (row.get("designed_chain_path") or "").strip()
    if not raw:
        return None
    try:
        relative = Path(raw).resolve().relative_to(run_dir.resolve())
    except ValueError:
        return None
    return str(relative)


def _read_rows(
    path: Path, task: TaskPlan, seen: set[str]
) -> tuple[list[dict[str, str]], dict[str, int]]:
    """Valid rows of one per_example_metrics table, plus rejection counts.

    A malformed row is skipped rather than fatal: it must not cost the run the designs written
    before and after it.
    """
    counts = {"n_invalid": 0, "n_duplicate": 0}
    if not path.is_file():
        return [], counts

    rows: list[dict[str, str]] = []
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            example_id = (row.get("example_id") or "").strip()
            if (
                not example_id
                or example_id in {".", ".."}
                or any(char in example_id for char in ("/", "\\", "\0"))
            ):
                counts["n_invalid"] += 1
                continue
            if _native_id(task, example_id) in seen:
                counts["n_duplicate"] += 1
                continue
            seen.add(_native_id(task, example_id))
            rows.append({**row, "example_id": example_id})
    return rows, counts


def _native_id(task: TaskPlan, example_id: str) -> str:
    """The design's identity, qualified by task.

    RFD4 numbers designs `<example>_0 .. <example>_N-1` within one process, so every task of a run
    produces the same names. Unqualified, a two-task run would collect half its designs.
    """
    return f"task-{task.task_id:04d}-{example_id}"


def _self_scored_columns(rows: list[dict[str, str]]) -> set[str]:
    return {
        column
        for row in rows[:1]
        for column in row
        if column and _SELF_SCORED.search(column)
    }


def _design_record(
    run_id: str,
    row: dict[str, str],
    task: TaskPlan,
    parsed: tuple[str, str],
    manifest: RunManifest,
) -> DesignRecord:
    sequence, chain = parsed
    native_id = _native_id(task, row["example_id"])
    return DesignRecord(
        design_id=stable_id("design", run_id, native_id),
        run_id=run_id,
        native_id=native_id,
        # Sequence and structure arrive together, as a complex with the target.
        candidate_type=CandidateType.COMPLEX,
        sequence=sequence,
        # The effective seed RFD4 used, from its own table rather than from the config: it is
        # `seed + job_id`, and the table is the only place the sum is written down.
        seed=_seed(row),
        metadata={
            "example_id": row["example_id"],
            "task_id": task.task_id,
            "binder_chain": chain,
        },
        created_at=manifest.created_at,
    )


def _seed(row: dict[str, str]) -> int | None:
    """The seed column, which RFD4 writes as a float."""
    raw = (row.get("seed") or "").strip()
    if not raw:
        return None
    try:
        return int(float(raw))
    except (ValueError, OverflowError):
        return None


def _binder_sequence(path: Path, target_chain: str) -> tuple[str, str] | None:
    """The binder's sequence and chain, from a generated complex.

    `entity_poly.pdbx_seq_one_letter_code_can` is the canonical one-letter sequence of each
    polymer, and `pdbx_strand_id` names the chains it covers. The target entity is the one holding
    the campaign's target chain; the binder is the other. None when the file cannot be read, or
    when the complex does not have exactly one chain that is not the target -- both of which mean
    this design cannot be recorded, not that the run failed.
    """
    if not path.is_file():
        return None

    from biotite import DeserializationError, InvalidFileError
    from biotite.structure.io import pdbx

    try:
        block = pdbx.CIFFile.read(path).block
        entities = block["entity_poly"]
        sequences = entities["pdbx_seq_one_letter_code_can"].as_array(str)
        strands = entities["pdbx_strand_id"].as_array(str)
    except (
        OSError, UnicodeError, DeserializationError, InvalidFileError,
        ValueError, KeyError, IndexError,
    ):
        return None

    candidates: list[tuple[str, str]] = []
    target_seen = False
    for sequence, strand in zip(sequences, strands, strict=False):
        chains = [part.strip().upper() for part in str(strand).split(",") if part.strip()]
        if target_chain in chains:
            target_seen = True
            continue
        normalized = re.sub(r"\s+", "", str(sequence)).upper()
        if not normalized or _SEQUENCE.fullmatch(normalized) is None:
            continue
        candidates.append((normalized, chains[0] if chains else ""))

    # Without the target chain the assumption this rests on is wrong -- the chain that was not in
    # the input is not identifiable, and guessing would put the target's sequence in the database
    # as a design.
    if not target_seen or len(candidates) != 1:
        return None
    return candidates[0]


def _task_artifacts(run_dir: Path, run_id: str, task: TaskPlan) -> list[ArtifactRecord]:
    """The table and the log, which belong to the task rather than to a design."""
    records = [
        artifact(run_dir, run_id, task.designs, "designs_table"),
        artifact(run_dir, run_id, task.log, "log"),
    ]
    return [record for record in records if record is not None]
