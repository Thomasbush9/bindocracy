"""Rank measurements from one exact pipeline stage, metric and replicate."""
from __future__ import annotations

import csv
import math
from pathlib import Path

from bindocracy.campaign import control
from bindocracy.pipelines.execution import completed_run
from bindocracy.pipelines.planning import load_pipeline
from bindocracy.runs.designset import DesignSet
from bindocracy.runs.manifest import RunManifest
from bindocracy.runs.selection import read_only
from bindocracy.store.query import select_metrics


def pipeline_results(plan_path: Path, stage: str, metric: str, *, replicate: int = 0,
                     descending: bool | None = None, output: Path | None = None) -> dict:
    plan = load_pipeline(plan_path, verify=False)
    if replicate < 0:
        raise ValueError("Replicate must be nonnegative")
    with control._locked(plan):
        journal = control._read(plan)
        saved = journal.get("stages", {}).get(stage)
        if saved is None or saved.get("state") != "COMPLETED":
            raise ValueError("The named stage must be completed and successfully ingested")
        run_id = saved["run_id"]
        database_run_id = saved["database_run_id"]
    root = Path(plan["campaign_directory"])
    identity = completed_run(root, run_id)
    if identity["database_run_id"] != database_run_id:
        raise ValueError("Stage database identity changed")
    manifest = RunManifest.read(Path(identity["result_directory"]) / "run.json")
    candidate_manifest = manifest.workflow.get("design_set_manifest")
    with read_only(root / "campaign.duckdb") as connection:
        candidate_ids = (
            [entry.design_id for entry in DesignSet.read(candidate_manifest).entries]
            if candidate_manifest else
            [row[0] for row in connection.execute("SELECT design_id FROM designs WHERE run_id = ?", [database_run_id]).fetchall()]
        )
        measurements = [item for item in select_metrics(connection, names=(metric,), run_ids=(database_run_id,))
                        if item.replicate == replicate]
        if not measurements:
            raise ValueError("No measurements for that exact stage, metric and replicate")
        directions = {item.direction for item in measurements}
        if len(directions) != 1:
            raise ValueError("Metric directions disagree within this stage")
        direction = directions.pop()
        if descending is None:
            if direction not in {"min", "max"}:
                raise ValueError("Metric has no ranking direction; specify --descending or --ascending")
            descending = direction == "max"
        identities = {row[0]: row[1:] for row in connection.execute(
            "SELECT d.design_id, d.run_id, r.name, d.sequence FROM designs d "
            "JOIN runs r ON r.run_id = d.run_id "
            "WHERE d.design_id IN (SELECT unnest(?))",
            [candidate_ids],
        ).fetchall()}
    if len(identities) != len(candidate_ids):
        raise ValueError("Frozen stage candidates are missing from the database")
    if any(item.design_id not in identities for item in measurements):
        raise ValueError("Stage measurements reference candidates outside its frozen design set")
    rows = []
    excluded = []
    for item in measurements:
        source_id, source_name, sequence = identities[item.design_id]
        row = {"stage": stage, "run_id": run_id, "database_run_id": database_run_id,
               "design_id": item.design_id, "source_run_id": source_id, "source_run_name": source_name,
               "sequence": sequence, "metric": metric, "replicate": replicate,
               "value": item.value, "status": item.status}
        if item.status != "ok" or item.value is None or not math.isfinite(item.value):
            if item.value is not None and not math.isfinite(item.value):
                row.update(value=None, status="nonfinite")
            excluded.append(row)
        else:
            rows.append(row)
    measured = {item.design_id for item in measurements}
    for design_id in candidate_ids:
        if design_id not in measured:
            source_id, source_name, sequence = identities[design_id]
            excluded.append({
                "stage": stage, "run_id": run_id, "database_run_id": database_run_id,
                "design_id": design_id, "source_run_id": source_id, "source_run_name": source_name,
                "sequence": sequence, "metric": metric, "replicate": replicate,
                "value": None, "status": "missing",
            })
    rows.sort(key=lambda row: ((-row["value"] if descending else row["value"]), row["design_id"]))
    for index, row in enumerate(rows, 1):
        row["rank"] = index
    if output is not None:
        fields = ["rank", "stage", "run_id", "database_run_id", "design_id", "source_run_id",
                  "source_run_name", "sequence", "metric", "replicate", "value", "status"]
        # Do not overwrite a report the user may have edited.
        with Path(output).open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    return {"name": plan["name"], "digest": plan["digest"], "stage": stage,
            "run_id": run_id, "database_run_id": database_run_id, "metric": metric,
            "replicate": replicate, "direction": direction, "descending": descending,
            "rows": rows, "excluded": excluded,
            "missing_count": len(candidate_ids) - len(measured),
            "output": str(output) if output else None}
