"""Read committed campaign results without a scheduler or model environment."""
from __future__ import annotations

import json
import math
import sys
from io import StringIO
from pathlib import Path

from rich.console import Console
from rich.table import Table

from bindocracy.launches.authoring import load_campaign
from bindocracy.launches.models import safe_name
from bindocracy.runs.designset import DesignSet
from bindocracy.runs.selection import read_only
from bindocracy.store import reporting
from bindocracy.store.inspection import ResultsQuery, candidates, resolve_query, scope_sql


def _requested(run: dict, root: Path, warnings: list[str]) -> list[str] | None:
    """Only a recorded selection can establish an evaluator's missing rows."""
    if run["kind"] != "evaluate":
        return None
    workflow = run["workflow_metadata"] or {}
    path = workflow.get("design_set_manifest")
    if not path:
        warnings.append(f"{run['name']}: no frozen candidate selection; missing coverage is unknown.")
        return None
    try:
        manifest = Path(path)
        if not manifest.is_absolute():
            manifest = root / manifest
        selection = DesignSet.read(manifest)
        if selection.digest != workflow.get("design_set_digest"):
            raise ValueError("candidate selection digest differs from the evaluator record")
        ids = [entry.design_id for entry in selection.entries]
        if len(ids) != selection.n_designs or len(set(ids)) != len(ids):
            raise ValueError("candidate selection has inconsistent membership")
        # A function may explicitly skip candidates with unavailable inputs.
        if "frozen_rows" in workflow:
            requested = [row["design_id"] for row in workflow["frozen_rows"]]
            if len(set(requested)) != len(requested) or not set(requested).issubset(ids):
                raise ValueError("function inputs disagree with its frozen candidate selection")
            ids = requested
        return ids
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        warnings.append(f"{run['name']}: cannot establish requested candidates: {error}")
        return None


def _launch_config(run: dict, root: Path) -> str | None:
    """Join legacy DB runs to their execution identity, not an editable launch."""
    try:
        name = safe_name(run["name"])
        record = json.loads((root / "runs" / name / "manifest.json").read_text())
        if (record["run_id"] == name and record["tool"] == run["tool"]
                and record["result_directory"] == run["output_uri"]):
            return record["config"]
    except (OSError, ValueError, KeyError, TypeError):
        pass  # Imported/legacy runs need not have a launch manifest.
    return None


def results_report(directory: Path, *, source_run: str | None = None,
                   design: str | None = None, limit: int = 20,
                   query: ResultsQuery | None = None, offset: int = 0) -> dict:
    """Bound candidate output; keep measurements separate by evaluator and replicate."""
    if not 1 <= limit <= 1000 or offset < 0:
        raise ValueError("--limit must be between 1 and 1000; --offset must be nonnegative")
    if design and offset:
        raise ValueError("--offset does not apply to a single --design inspection")
    query = query or ResultsQuery()
    if source_run:
        if query.source_runs:
            raise ValueError("Pass source runs in either query or source_run, not both")
        query = query.model_copy(update={"source_runs": (source_run,)})
    if design:
        if query.designs:
            raise ValueError("Pass design IDs in either query or design, not both")
        query = query.model_copy(update={"designs": (design,)})
    campaign, root = load_campaign(directory)
    database = root / "campaign.duckdb"
    report = {
        "schema_version": 1, "campaign": campaign.name, "target": campaign.target.name,
        "directory": str(root), "database": str(database), "database_exists": database.is_file(),
        "source_run": source_run, "design": design, "limit": limit, "offset": offset,
        "query": query.model_dump(mode="json"),
        "candidate_count": 0, "runs": [], "coverage": [], "candidates": [], "warnings": [],
    }
    if not database.is_file():
        if query != ResultsQuery():
            raise ValueError("No committed campaign database yet. Inspect bindocracy status first.")
        return report
    with read_only(database) as connection:
        runs = reporting.result_runs(connection)
        query = resolve_query(connection, query)
        report["query"] = query.model_dump(mode="json")
        design_id = query.designs[0] if design else None
        report["design"] = design_id
        report["candidate_count"], report["candidates"] = candidates(
            connection, query, limit=limit, offset=offset, include_sequences=bool(design),
        )
        where, parameters = scope_sql(query)
        visible_runs = {row[0] for row in connection.execute(
            f"SELECT DISTINCT d.run_id FROM designs d WHERE {where}", parameters,
        ).fetchall()}
        for run in runs:
            requested = _requested(run, root, report["warnings"])
            scope, coverage = reporting.result_coverage(
                connection, run["run_id"], requested,
                query=query,
            )
            if (query != ResultsQuery() and run["run_id"] not in visible_runs
                    and run["run_id"] not in query.source_runs
                    and not coverage and not scope["requested"]):
                continue
            workflow = run["workflow_metadata"] or {}
            target = run["general_config_json"].get("target", {})
            public = {key: run[key] for key in (
                "run_id", "name", "tool", "kind", "status", "model_config_id", "model_name",
                "model_source_uri", "output_uri", "error", "n_candidates", "n_structures",
            )}
            public.update(
                launch_config=_launch_config(run, root),
                hotspots=target.get("hotspots", []),
                parent_run_ids=workflow.get("parent_run_ids") or (
                    [run["parent_run_id"]] if run["parent_run_id"] else []
                ),
                protocol_sha256=workflow.get("protocol_sha256"),
                model=workflow.get("model"), coverage=scope,
            )
            report["runs"].append(public)
            report["coverage"].extend({**item, "run_name": run["name"], "tool": run["tool"]}
                                      for item in coverage)
        if design_id:
            candidate = report["candidates"][0]
            candidate["artifacts"] = reporting.result_artifacts(connection, design_id)
            for artifact in candidate["artifacts"]:
                uri = artifact["uri"]
                output = artifact["output_uri"]
                artifact["available"] = None
                if "://" in uri:
                    artifact["availability_reason"] = "Remote URI; local availability not checked."
                    continue
                path = Path(uri)
                if not path.is_absolute():
                    if not output or "://" in output or not Path(output).is_absolute():
                        artifact["availability_reason"] = (
                            f"Relative artifact has no absolute local run output directory: {output or 'not recorded'}"
                        )
                        continue
                    path = Path(output) / path
                artifact.update(path=str(path), available=path.is_file())
            candidate["scores"] = reporting.result_measurements(connection, design_id)
            for score in candidate["scores"]:
                if score["value"] is not None and not math.isfinite(score["value"]):
                    score.update(value=None, recorded_status=score["status"],
                                 status="nonfinite" if score["status"] == "ok" else score["status"])
    return report


def render_results(report: dict) -> str:
    """Rich tables in a terminal, readable text without ANSI when redirected."""
    stream = StringIO()
    console = Console(file=stream, force_terminal=sys.stdout.isatty(), highlight=False)
    console.print(f"{report['target']} / {report['campaign']}", style="bold cyan", markup=False)
    console.print(f"Database: {report['database']}", markup=False)
    if not report["database_exists"] or (not report["runs"] and report["candidate_count"] == 0):
        console.print("No committed results yet. Use bindocracy status to inspect generation and ingestion.")
        return stream.getvalue().rstrip()

    def table(title, headers, entries):
        view = Table(title=title, expand=False)
        for header in headers:
            view.add_column(header, overflow="fold")
        for entry in entries:
            view.add_row(*(str(value) if value is not None else "—" for value in entry))
        console.print(view)

    table("Committed runs (controllers are not designs)",
          ("Run", "Tool / launch", "Status", "Designs", "Structures", "Hotspots"),
          ((run["name"], f"{run['tool']} / {run['launch_config'] or 'unknown (import/legacy)'}", run["status"],
            run["n_candidates"], run["n_structures"], ", ".join(map(str, run["hotspots"])) or "none")
           for run in report["runs"]))
    for run in report["runs"]:
        if run["kind"] == "evaluate":
            scope = run["coverage"]
            expected = scope["requested"] if scope["requested"] is not None else "unknown"
            console.print(
                f"{run['name']}: {scope['measured']} candidates with recorded measurements / "
                f"{expected} requested; {scope['unreported'] if scope['unreported'] is not None else 'unknown'} "
                "without any measurement. This is not a complete-protocol success count.", markup=False,
            )
        if run["error"]:
            console.print(f"{run['name']} error: {run['error']}", style="red", markup=False)
        if run["output_uri"]:
            console.print(f"{run['name']} files: {run['output_uri']}", markup=False)
    if report["coverage"]:
        table("Recorded metric coverage — exact evaluator and replicate",
              ("Run", "Metric", "Rep", "OK", "Failed", "Missing", "Invalid"),
              ((row["run_name"], row["name"], row["replicate"], row["ok"], row["failed"],
                row["missing"] if row["missing"] is not None else f"{row['explicit_missing']} + unknown",
                row["invalid"]) for row in report["coverage"]))
        console.print("Missing includes absent rows only for a known frozen selection. "
                      "Unrecorded metric names/replicates are not inferred.")
    else:
        console.print("No measurements recorded. Use pipeline-status to inspect pending/failed scoring.")
    query = report["query"]
    if query["metric"]:
        console.print(f"Selected metric: {query['metric']} · replicate {query['replicate']} "
                      f"· order {query['order']}\nEvaluator ID: {query['evaluator']}", markup=False)
        for key, label in (("min_score", "Minimum"), ("max_score", "Maximum")):
            if query[key] is not None:
                console.print(f"{label}: {query[key]:g} (finite OK measurements only)", markup=False)
    title = (f"Candidates: showing {len(report['candidates'])} of {report['candidate_count']} "
             f"· offset {report['offset']}")
    if query["metric"]:
        table(title, ("Design prefix", "Source", "Length", "Value", "Status", "Direction"),
              ((row["design_id"][:12], row["run_name"], row["length"],
                f"{row['metric_value']:.6g}" if row["metric_value"] is not None else None,
                row["metric_status"], row["metric_direction"]) for row in report["candidates"]))
    else:
        table(title, ("Design prefix", "Source", "Type", "Length", "Structures", "Valid measures"),
              ((row["design_id"][:12], row["run_name"], row["candidate_type"], row["length"],
                row["n_structures"], row["n_valid"]) for row in report["candidates"]))
    if report["design"]:
        candidate = report["candidates"][0]
        console.print(f"Design: {candidate['design_id']}", style="bold", markup=False)
        console.print(f"Native ID: {candidate['native_id']}", markup=False)
        console.print(f"Parent design: {candidate['parent_design_id'] or 'none'}", markup=False)
        console.print(f"Sequence: {candidate['sequence'] or 'not available (backbone-only)'}", markup=False)
        for artifact in candidate["artifacts"]:
            availability = {True: "present", False: "missing", None: "not checked"}[artifact["available"]]
            console.print(f"{artifact['kind']} [{availability}]: {artifact.get('path', artifact['uri'])}", markup=False)
            if artifact.get("availability_reason"):
                console.print(f"  {artifact['availability_reason']}", markup=False)
        table("Design measurements — no model/replicate pooling",
              ("Evaluator", "Metric", "Rep", "Value", "Status"),
              ((score["run_name"], score["name"], score["replicate"],
                f"{score['value']:.6g}" if score["value"] is not None else None, score["status"])
               for score in candidate["scores"]))
    else:
        console.print("Inspect: bindocracy results --design ID_PREFIX; --source-run r0001 filters origins.")
        console.print("Review all matching candidates: bindocracy results-select NAME [same filters]. "
                      "--limit/--offset only page this display, never truncate a selection.")
    console.print("Structure counts are registered artifacts; --design checks their local files. "
                  "Only ingested data is shown; bindocracy status shows active work.")
    for warning in report["warnings"]:
        console.print(f"Warning: {warning}", style="yellow", markup=False)
    return stream.getvalue().rstrip()
