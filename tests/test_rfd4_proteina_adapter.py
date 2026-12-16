"""Reading a finished RFD4-Proteina run.

The fixtures are unmodified output of the 2026-10-22 dio3 run: four rows of
`per_example_metrics.csv`, and that run's first design, truncated to the categories the adapter
reads. Under `~metrics` the table holds 44 columns of configuration and paths and not one score,
so what these tests are really about is the join: a design is a row *and* a CIF, the sequence
exists only in the CIF, and a row whose CIF cannot be read is a different fact from a task that
generated too few.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from conftest import RFD4_BINDER, RFD4_FIXTURE, write_rfd4_configs, write_rfd4_task

from bindocracy.tools import collect_run, load_configs, plan
from bindocracy.tools.rfd4_proteina.adapter import RFD4ProteinaOutputAdapter


def build_run(
    tmp_path: Path, *, jobs: int = 1, requested: int = 4, rows: int | None = None
) -> Path:
    """Plan a run, then fill its task directories with real output.

    `requested` is what each task was planned for; `rows` is how many the table actually holds,
    which is how a shortfall is staged.
    """
    tmp_path.mkdir(parents=True, exist_ok=True)
    general, model = write_rfd4_configs(
        tmp_path, sampling={"jobs": jobs, "designs_per_job": requested}
    )
    loaded = load_configs(general, model)
    manifest = plan(loaded, tmp_path / "run", name="rfd4")

    for task in manifest.tasks:
        write_rfd4_task(manifest.directory, task.task_id, designs=rows)
        (manifest.directory / task.status).write_text(json.dumps({
            "task_id": task.task_id,
            "status": "succeeded",
            "started_at": "2026-10-22T19:00:00+00:00",
            "finished_at": "2026-10-22T20:33:00+00:00",
            "exit_code": 0,
            "written_by": "harness",
        }))
        (manifest.directory / task.log).parent.mkdir(parents=True, exist_ok=True)
        (manifest.directory / task.log).write_text("rfd4-generate log\n")
    return manifest.directory / "run.json"


def task_details(collected, task_id: int = 0) -> dict:
    return collected.run.count_details["tasks"][f"{task_id:04d}"]


# --- what a design is ------------------------------------------------------

def test_every_design_carries_the_sequence_the_model_generated(tmp_path: Path) -> None:
    """RFD4 co-generates sequence and structure, but only the CIF says what the sequence is."""
    collected = collect_run(build_run(tmp_path))

    assert len(collected.designs) == 4
    for design in collected.designs:
        assert design.sequence == RFD4_BINDER
        assert design.length == len(RFD4_BINDER)
        assert design.candidate_type == "complex"
        assert design.metadata["binder_chain"] == "B"

def test_the_seed_recorded_is_the_one_rfd4_used(tmp_path: Path) -> None:
    """From its own table, which is the only place `seed + job_id` is written down."""
    collected = collect_run(build_run(tmp_path))

    assert {design.seed for design in collected.designs} == {202610224}

def test_native_ids_are_qualified_by_task(tmp_path: Path) -> None:
    """RFD4 numbers designs per process, so two tasks produce the same names.

    Unqualified, a two-task run would collect half its designs -- the BoltzGen failure.
    """
    collected = collect_run(build_run(tmp_path, jobs=2))

    assert len(collected.designs) == 8
    assert len({design.native_id for design in collected.designs}) == 8
    assert {design.native_id for design in collected.designs} >= {
        "task-0000-y84_0", "task-0001-y84_0",
    }

def test_the_counts_say_what_happened(tmp_path: Path) -> None:
    collected = collect_run(build_run(tmp_path, jobs=2))

    assert collected.run.n_requested == 8
    # RFD4 keeps every design it draws: attempted and produced are the same question.
    assert collected.run.n_attempted == 8
    assert collected.run.n_produced == 8
    assert collected.run.status == "succeeded"

def test_a_tool_that_judges_nothing_records_no_verdict(tmp_path: Path) -> None:
    """None, not 0: zero would claim every design failed a filter that never ran."""
    collected = collect_run(build_run(tmp_path))

    assert collected.run.n_passed is None
    assert collected.decisions == ()
    assert collected.metrics == ()


# --- the shape of one task -------------------------------------------------

def test_a_truncated_table_is_a_shortfall_in_that_task(tmp_path: Path) -> None:
    collected = collect_run(build_run(tmp_path, requested=4, rows=2))
    details = task_details(collected)

    assert details["n_requested"] == 4
    assert details["n_rows"] == 2
    assert details["n_shortfall"] == 2
    assert collected.run.status == "partial"

def test_one_tasks_shortfall_cannot_hide_behind_another(tmp_path: Path) -> None:
    """Checked per task, never in aggregate."""
    path = build_run(tmp_path, jobs=2)
    second = path.parent / "tasks" / "0001" / "inference_metrics" / "per_example_metrics.csv"
    lines = second.read_text().splitlines(True)
    second.write_text("".join(lines[:3]))

    collected = collect_run(path)

    assert task_details(collected, 0)["n_shortfall"] == 0
    assert task_details(collected, 1)["n_shortfall"] == 2
    assert collected.run.status == "partial"

def test_a_row_whose_structure_is_gone_is_not_a_generation_shortfall(tmp_path: Path) -> None:
    """`delete_failing_pre_oracle` is how this happens for real, so it is counted apart."""
    path = build_run(tmp_path)
    (path.parent / "tasks" / "0000" / "inference_samples" / "y84_1" /
     "y84_1_generated.cif").unlink()

    collected = collect_run(path)
    details = task_details(collected)

    assert details["n_rows"] == 4
    assert details["n_recorded"] == 3
    assert details["n_missing_structure"] == 1
    # The table was complete, so this is not a tool that generated too little.
    assert details["n_shortfall"] == 0
    assert collected.run.n_produced == 3

def test_an_unreadable_structure_is_counted_apart_from_a_missing_one(tmp_path: Path) -> None:
    path = build_run(tmp_path)
    (path.parent / "tasks" / "0000" / "inference_samples" / "y84_1" /
     "y84_1_generated.cif").write_text("not a cif\n")

    details = task_details(collect_run(path))

    assert details["n_missing_structure"] == 0
    assert details["n_unreadable_structure"] == 1

def test_a_complex_without_the_target_chain_is_not_recorded(tmp_path: Path) -> None:
    """The guard on the assumption the sequence read rests on.

    The binder is the chain that was not in the input. If the target chain is absent, that is not
    identifiable, and guessing would put the target's own sequence in the database as a design.
    """
    path = build_run(tmp_path)
    design = (path.parent / "tasks" / "0000" / "inference_samples" / "y84_1" /
              "y84_1_generated.cif")
    design.write_text(design.read_text().replace(" A ?", " Z ?"))

    details = task_details(collect_run(path))

    assert details["n_unreadable_structure"] == 1

def test_an_invalid_row_is_skipped_rather_than_fatal(tmp_path: Path) -> None:
    """One malformed line must not cost the designs written before and after it."""
    path = build_run(tmp_path)
    table = path.parent / "tasks" / "0000" / "inference_metrics" / "per_example_metrics.csv"
    lines = table.read_text().splitlines(True)
    width = len(lines[0].split(","))
    table.write_text("".join([*lines, "," * (width - 1) + "\n"]))

    collected = collect_run(path)

    assert task_details(collected)["n_invalid"] == 1
    assert collected.run.n_produced == 4

def test_a_repeated_row_is_counted_not_collected_twice(tmp_path: Path) -> None:
    path = build_run(tmp_path)
    table = path.parent / "tasks" / "0000" / "inference_metrics" / "per_example_metrics.csv"
    lines = table.read_text().splitlines(True)
    table.write_text("".join([*lines, lines[1]]))

    collected = collect_run(path)

    assert task_details(collected)["n_duplicate"] == 1
    assert len(collected.designs) == 4

def test_a_run_that_scored_itself_says_so(tmp_path: Path) -> None:
    """`~metrics` is how the harness runs it. If someone composes metrics, the scores are in the
    table and nothing here reads them -- which is worth recording rather than dropping."""
    path = build_run(tmp_path)
    table = path.parent / "tasks" / "0000" / "inference_metrics" / "per_example_metrics.csv"
    with table.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    fields = [*rows[0], "ppi.pass"]
    with table.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "ppi.pass": "True"})

    collected = collect_run(path)

    assert collected.run.count_details["self_scored_columns_ignored"] == ["ppi.pass"]


# --- artifacts and determinism ---------------------------------------------

def test_each_design_points_at_its_own_structure(tmp_path: Path) -> None:
    """Derived from RFD4's naming, not from the table's absolute paths."""
    collected = collect_run(build_run(tmp_path))
    structures = {
        artifact.design_id: artifact.uri
        for artifact in collected.artifacts
        if artifact.kind == "design_structure"
    }

    assert len(structures) == 4
    for design in collected.designs:
        assert structures[design.design_id] == (
            f"tasks/0000/inference_samples/{design.metadata['example_id']}/"
            f"{design.metadata['example_id']}_generated.cif"
        )

def test_the_table_and_the_archived_spec_are_recorded(tmp_path: Path) -> None:
    collected = collect_run(build_run(tmp_path))
    kinds = {artifact.kind for artifact in collected.artifacts}

    assert {"designs_table", "log", "condition_spec"} <= kinds

def test_recollecting_an_unchanged_run_is_identical(tmp_path: Path) -> None:
    """Re-ingesting the same directory must not look like a conflicting rewrite."""
    path = build_run(tmp_path)

    assert collect_run(path).content_hash() == collect_run(path).content_hash()

def test_design_ids_do_not_depend_on_collection_order(tmp_path: Path) -> None:
    first = collect_run(build_run(tmp_path / "a"))
    second = collect_run(build_run(tmp_path / "b"))

    assert [design.native_id for design in first.designs] == [
        design.native_id for design in second.designs
    ]


# --- succeeded() -----------------------------------------------------------

def test_a_run_with_no_table_has_not_succeeded(tmp_path: Path) -> None:
    path = build_run(tmp_path)
    (path.parent / "tasks" / "0000" / "inference_metrics" /
     "per_example_metrics.csv").unlink()

    assert not RFD4ProteinaOutputAdapter().succeeded(path.parent)

def test_a_table_whose_structures_are_all_gone_has_not_succeeded(tmp_path: Path) -> None:
    """The difference between a run that produced something and a table of ghosts."""
    path = build_run(tmp_path)
    for design in (path.parent / "tasks" / "0000" / "inference_samples").iterdir():
        for cif in design.iterdir():
            cif.unlink()

    assert not RFD4ProteinaOutputAdapter().succeeded(path.parent)

def test_a_complete_run_has_succeeded(tmp_path: Path) -> None:
    path = build_run(tmp_path)

    assert RFD4ProteinaOutputAdapter().succeeded(path.parent)


# --- the fixture is what the tool really writes ----------------------------

def test_the_fixture_table_is_the_real_44_column_shape(tmp_path: Path) -> None:
    """And has no score column in it, which is why there are no metrics records."""
    with (RFD4_FIXTURE / "per_example_metrics.csv").open(newline="") as handle:
        fields = csv.DictReader(handle).fieldnames or []

    assert len(fields) == 44
    assert "example_id" in fields and "seed" in fields
    assert not [name for name in fields if name.endswith(".pass")]

def test_the_fixture_writes_no_status_file(tmp_path: Path) -> None:
    """RFD4 does not write one. A fixture that did would hide a missing declared output."""
    general, model = write_rfd4_configs(tmp_path)
    manifest = plan(load_configs(general, model), tmp_path / "run", name="rfd4")
    write_rfd4_task(manifest.directory, 0)

    assert not (manifest.directory / "tasks" / "0000" / "status.json").exists()
