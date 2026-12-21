"""Human review and machine-readable inspection over the same committed results."""
from __future__ import annotations

import sys
from collections import Counter
from io import StringIO
from pathlib import Path
from typing import Annotated, Literal

import typer
import yaml
from rich.console import Console
from rich.table import Table

from bindocracy.cli_output import can_prompt, emit, fail
from bindocracy.launches.results import render_results, results_report
from bindocracy.launches.selections import freeze_selection, review_selection, show_selection
from bindocracy.store.inspection import ResultsQuery

_ERRORS = (OSError, ValueError, RuntimeError, KeyError, yaml.YAMLError)
SourceRuns = Annotated[list[str] | None, typer.Option("--source-run", help="Exact producing run name or ID; repeat to include several.")]
Tools = Annotated[list[str] | None, typer.Option("--tool", help="Producing tool ID; repeatable.")]
Hotspots = Annotated[list[str] | None, typer.Option("--hotspot", help="Require each exact recorded hotspot, e.g. A67; repeatable.")]
Evaluator = Annotated[str | None, typer.Option(help="Exact measuring run name or ID; required with --metric.")]
Metric = Annotated[str | None, typer.Option(help="Recorded metric name, scoped to --evaluator and --replicate.")]
Replicate = Annotated[int, typer.Option(min=0, help="Exact replicate; measurements are never pooled.")]
MinScore = Annotated[float | None, typer.Option(help="Inclusive lower bound; absent/failed/invalid values do not pass.")]
MaxScore = Annotated[float | None, typer.Option(help="Inclusive upper bound; absent/failed/invalid values do not pass.")]
MinLength = Annotated[int | None, typer.Option(min=1)]
MaxLength = Annotated[int | None, typer.Option(min=1)]
SequenceOnly = Annotated[bool, typer.Option("--sequences-only", help="Explicitly exclude backbone-only candidates before freezing.")]
Order = Annotated[Literal["id", "score-asc", "score-desc"], typer.Option(help="Stable display/selection order; score ordering requires an exact evaluator and metric.")]


def results_command(
    directory: Annotated[Path, typer.Option(help="Campaign directory.")] = Path("."),
    source_runs: SourceRuns = None,
    tools: Tools = None,
    hotspots: Hotspots = None,
    design: Annotated[str | None, typer.Option(help="Exact design ID or unique prefix; inspect sequence, structures and scores.")] = None,
    evaluator: Evaluator = None,
    metric: Metric = None,
    replicate: Replicate = 0,
    min_score: MinScore = None,
    max_score: MaxScore = None,
    min_length: MinLength = None,
    max_length: MaxLength = None,
    require_sequence: SequenceOnly = False,
    order: Order = "id",
    limit: Annotated[int, typer.Option(min=1, max=1000, help="Display page size only; never a selection threshold.")] = 20,
    offset: Annotated[int, typer.Option(min=0, help="Skip this many candidates in stable display order.")] = 0,
) -> None:
    """Inspect committed candidates and scores without submitting jobs or changing the DB."""
    try:
        query = ResultsQuery(
            source_runs=tuple(source_runs or ()), tools=tuple(tools or ()),
            hotspots=tuple(hotspots or ()), evaluator=evaluator, metric=metric, replicate=replicate,
            min_score=min_score, max_score=max_score, min_length=min_length, max_length=max_length,
            require_sequence=require_sequence, order=order,
        )
        report = results_report(directory, query=query, design=design, limit=limit, offset=offset)
    except _ERRORS as error:
        fail(error, code="results_error")
    emit(report, text=render_results(report))


def render_selection(report: dict) -> str:
    """Review the whole membership count, with only the candidate table paginated."""
    stream = StringIO()
    console = Console(file=stream, force_terminal=sys.stdout.isatty(), highlight=False)
    console.print(f"{report['target']} / {report['campaign']} · selection {report['name']}",
                  style="bold cyan", markup=False)
    console.print(f"State: {report['state']} · {report['candidate_count']} exact candidates", markup=False)
    console.print(f"Database: {report['database']}", markup=False)
    query = report["query"]
    for key, label in (("tools", "Tools"), ("hotspots", "Required hotspots"),
                       ("designs", "Explicit designs")):
        if query.get(key):
            console.print(f"{label}: {', '.join(query[key])}", markup=False)
    if query.get("min_length") is not None or query.get("max_length") is not None:
        console.print(f"Length: {query.get('min_length') or 'any'} … {query.get('max_length') or 'any'}")
    console.print(f"Sequence required: {'yes' if query.get('require_sequence') else 'no'}; "
                  f"order: {query.get('order', 'id')}", markup=False)
    if query.get("metric"):
        console.print(f"Metric: {query['metric']} · replicate {query['replicate']}\n"
                      f"Evaluator ID: {query['evaluator']}", markup=False)
        for key, sign in (("min_score", ">="), ("max_score", "<=")):
            if query.get(key) is not None:
                console.print(f"Required value {sign} {query[key]}", markup=False)
        console.print("Only finite OK measurements pass a threshold; no evaluator/replicate pooling.")
        for evaluator in report["evaluator"]:
            console.print(f"Evaluator: {evaluator['name']} ({evaluator['tool']}) · {evaluator['status']}",
                          markup=False)
            console.print(f"Model configuration: {evaluator['model_config_id']}", markup=False)
            if evaluator["model_source_uri"]:
                console.print(f"Recorded config: {evaluator['model_source_uri']}", markup=False)
            if evaluator["status"] != "succeeded":
                console.print("Evaluator is incomplete/unsuccessful: these recorded measurements "
                              "do not establish completion of its scoring protocol.", style="yellow")
    counts = Counter((row["run_id"], row["run_name"], row["tool"])
                     for row in report["candidates"])
    for (identifier, name, tool), count in sorted(counts.items()):
        console.print(f"Source: {name} ({tool}) · {count} candidates\n  ID: {identifier}", markup=False)
    view = Table(title=f"Reviewed candidates (showing first {min(20, report['candidate_count'])})")
    for heading in ("Design prefix", "Source", "Length", "Hotspots", "Metric / status"):
        view.add_column(heading, overflow="fold")
    for row in report["candidates"][:20]:
        value = row.get("metric_value")
        measurement = (f"{value:.6g}" if value is not None else "—")
        measurement += f" / {row.get('metric_status') or 'not selected'}"
        view.add_row(row["design_id"][:12], row["run_name"], str(row["length"] or "—"),
                     ", ".join(map(str, row.get("hotspots") or ())) or "none", measurement)
    console.print(view)
    console.print("This review covers ALL matching candidates, not just this table's first page.")
    for warning in report["warnings"]:
        console.print(f"Warning: {warning}", style="yellow", markup=False)
    console.print("Predicted scores are not experimental validation. No jobs submitted; database unchanged.")
    console.print(f"Review: {report['review']}\nApproval digest: {report['digest']}", markup=False)
    console.print(_next_step(report), markup=False)
    return stream.getvalue().rstrip()


def _next_step(report: dict) -> str:
    if report["state"] == "frozen":
        return (f"Manifest: {report['manifest']}\nFASTA: {report['fasta']}\n"
                f"Next, in this campaign: bindocracy score-run --selection {report['name']} --scorer SCORER --plan-only")
    return f"Not frozen. Review/freeze in this campaign: bindocracy selection-freeze {report['name']}"


def results_select(
    name: Annotated[str, typer.Argument(help="New named selection; existing selections are never overwritten.")],
    directory: Annotated[Path, typer.Option(help="Campaign directory.")] = Path("."),
    source_runs: SourceRuns = None,
    tools: Tools = None,
    hotspots: Hotspots = None,
    designs: Annotated[list[str] | None, typer.Option("--design", help="Exact ID or unique prefix; repeat for an explicit shortlist.")] = None,
    evaluator: Evaluator = None,
    metric: Metric = None,
    replicate: Replicate = 0,
    min_score: MinScore = None,
    max_score: MaxScore = None,
    min_length: MinLength = None,
    max_length: MaxLength = None,
    require_sequence: SequenceOnly = False,
    order: Order = "id",
    review_only: Annotated[bool, typer.Option(help="Save the review without offering to freeze it, even in a terminal.")] = False,
) -> None:
    """Review ALL matching candidates; a terminal asks before freezing the exact selection."""
    try:
        query = ResultsQuery(
            source_runs=tuple(source_runs or ()), tools=tuple(tools or ()),
            hotspots=tuple(hotspots or ()), designs=tuple(designs or ()),
            evaluator=evaluator, metric=metric, replicate=replicate,
            min_score=min_score, max_score=max_score, min_length=min_length, max_length=max_length,
            require_sequence=require_sequence, order=order,
        )
        report = review_selection(directory, name, query)
        if can_prompt() and not review_only:
            typer.echo(render_selection(report))
            if report["candidate_count"] and typer.confirm("Freeze these reviewed candidates?", default=False):
                report = freeze_selection(directory, name, report["digest"])
            emit(report, text=_next_step(report))
        else:
            emit(report, text=render_selection(report))
    except _ERRORS as error:
        fail(error, code="selection_error")


def selection_show(
    name: Annotated[str, typer.Argument(help="Saved review or frozen selection name.")],
    directory: Annotated[Path, typer.Option()] = Path("."),
) -> None:
    """Inspect saved membership and evidence, not a re-evaluated live query."""
    try:
        report = show_selection(directory, name)
    except _ERRORS as error:
        fail(error, code="selection_error")
    emit(report, text=render_selection(report))


def selection_freeze(
    name: Annotated[str, typer.Argument(help="Saved selection review name.")],
    directory: Annotated[Path, typer.Option()] = Path("."),
    approve: Annotated[str | None, typer.Option(help="Exact saved review digest; required for noninteractive approval.")] = None,
) -> None:
    """Freeze reviewed membership after checking its evidence has not changed."""
    try:
        report = show_selection(directory, name)
        if approve is None:
            if not can_prompt():
                raise ValueError("Review with selection-show, then use selection-freeze --approve REVIEW_DIGEST; "
                                 "a terminal can confirm without copying the digest.")
            typer.echo(render_selection(report))
            if not typer.confirm("Freeze these reviewed candidates?", default=False):
                emit(report, text="Not changed. " + _next_step(report))
                return
            approve = report["digest"]
        report = freeze_selection(directory, name, approve)
    except _ERRORS as error:
        fail(error, code="selection_error")
    emit(report, text="Selection frozen. " + _next_step(report))


def register(root: typer.Typer) -> None:
    root.command("results")(results_command)
    root.command("results-select")(results_select)
    root.command("selection-show")(selection_show)
    root.command("selection-freeze")(selection_freeze)
