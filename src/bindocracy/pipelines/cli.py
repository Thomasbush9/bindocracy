"""Human review and exact-digest automation for persistent Slurm pipelines."""
from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
import yaml

from bindocracy.cli_output import can_prompt, emit, fail
from bindocracy.launches.status import progress_text
from bindocracy.pipelines.execution import pipeline_status, submit_pipeline
from bindocracy.pipelines.planning import (
    current_plan,
    generator_launches,
    init_pipeline,
    load_pipeline,
    plan_pipeline,
    repair_pipeline,
)
from bindocracy.pipelines.results import pipeline_results

_ERRORS = (OSError, ValueError, TypeError, RuntimeError, KeyError, yaml.YAMLError)


def pipeline_init(
    name: Annotated[str, typer.Argument(help="Editable pipeline name.")],
    scorer: Annotated[list[str] | None, typer.Option(help="Named campaign/project scorer; repeat. Dependencies determine order.")] = None,
    directory: Annotated[Path, typer.Option()] = Path("."),
    preset: Annotated[str | None, typer.Option(help="MODEL-smoke: prediction, optional epitope geometry, and explicit smoke ranking.")] = None,
    metric: Annotated[list[str] | None, typer.Option(help="Exact input: STAGE:ALIAS=PRODUCER:METRIC[:REPLICATE]. Repeatable.")] = None,
    structures: Annotated[list[str] | None, typer.Option(help="Exact structure input: STAGE=PRODUCER. Repeatable.")] = None,
    design: Annotated[list[str] | None, typer.Option(help="Existing generator launch; repeat for parallel generation before scoring.")] = None,
    source_run: Annotated[str | None, typer.Option(help="Existing successfully ingested design run, e.g. r0001.")] = None,
    all_generators: Annotated[bool, typer.Option(help="Include every generator launch in this campaign before scoring.")] = False,
) -> None:
    """Save an editable YAML pipeline; preserve all existing scorer configurations."""
    try:
        if all_generators:
            if design or source_run:
                raise ValueError("Choose --all-generators, repeated --design, or --source-run")
            design = generator_launches(directory)
            if not design:
                raise ValueError("No generator configurations. Use bindocracy launch-add NAME --tool TOOL.")
        result = init_pipeline(directory, name, scorer or [], design=design, source_run=source_run,
                               preset=preset, metrics=metric or (), structures=structures or ())
    except _ERRORS as error:
        fail(error, code="pipeline_init_error")
    emit(result, text=f"Review pipeline: {result['config']}\nStandard dependencies are explicit in YAML; review smoke weights and deadlines. No jobs submitted.\nNext: bindocracy pipeline-plan {name} --directory {directory}")


def pipeline_repair(
    name: Annotated[str, typer.Argument(help="Existing, not yet frozen pipeline.")],
    directory: Annotated[Path, typer.Option()] = Path("."),
    metric: Annotated[list[str] | None, typer.Option(help="STAGE:ALIAS=PRODUCER:METRIC[:REPLICATE]. Repeatable.")] = None,
    structures: Annotated[list[str] | None, typer.Option(help="STAGE=PRODUCER. Repeatable.")] = None,
) -> None:
    """Fill missing unambiguous dependencies; never replace bindings or frozen plans."""
    try:
        result = repair_pipeline(directory, name, metrics=metric or (), structures=structures or ())
    except _ERRORS as error:
        fail(error, code="pipeline_repair_error")
    emit(result, text=f"Review pipeline: {result['config']}\nNext: bindocracy pipeline-plan {name} --directory {directory}")


def _summary(plan):
    document = plan["pipeline"]
    controller = document["controller"]
    lines = [f"Pipeline {plan['name']} — dependency-driven, up to {document['concurrency']} active stages",
             f"Approval digest: {plan['digest']}",
             f"Frozen plan: {Path(plan['plan_dir']) / 'plan.json'}",
             (f"Controller: {controller['account']}/{controller['partition']}; {controller['cpus']} CPU, "
              f"{controller['memory_gb']} GiB, {controller['walltime']}; zero GPUs"),
             f"Approval deadline: {document['deadline_seconds']} seconds (including queue wait)",
             f"Campaign ceiling: {plan['site']['max_workers']} workers, {plan['site']['max_total_gpus']} GPUs"]
    for stage in document["stages"]:
        resource = plan["launches"][stage["name"]]["resources"]
        workers = plan.get("stage_workers", {}).get(stage["name"], plan["site"]["max_workers"])
        tasks = plan.get("task_counts", {}).get(stage["name"])
        workload = f"{tasks} generation jobs" if tasks is not None else "exact committed candidate set"
        source = ", ".join(stage.get("sources", ())) or stage.get("source") or "target"
        lines.append(f"  {stage['name']}: {stage['launch']}; {workload}; up to {workers} workers")
        lines.append(f"    {resource['gpus']} GPU, {resource['cpus']} CPU, "
                     f"{resource['memory_gb']} GiB, {resource['walltime']} per worker; "
                     f"stage deadline {stage['deadline_seconds']}s; source={source}")
        if stage.get("after"):
            lines.append("    after committed completion: " + ", ".join(stage["after"]))
        if stage["structures_from"]:
            lines.append(f"    structures_from: {stage['structures_from']}")
        for alias, binding in stage["metric_inputs"].items():
            lines.append(f"    {alias}: {binding['stage']} / {binding['metric']} / replicate {binding['replicate']}")
    lines.extend(plan["verification_limits"])
    return "\n".join(lines)


def pipeline_plan(
    name: Annotated[str, typer.Argument()],
    directory: Annotated[Path, typer.Option()] = Path("."),
    source_run: Annotated[str | None, typer.Option()] = None,
) -> None:
    """Freeze configuration, scripts and resources; no Slurm jobs before approval."""
    try:
        result = plan_pipeline(directory, name, source_run=source_run)
    except _ERRORS as error:
        fail(error, code="pipeline_plan_error")
    emit(result, text=_summary(result) + "\nNothing submitted.\n" +
         f"Submit: bindocracy pipeline-run {name} --approve {result['digest']}")


def pipeline_run(
    name: Annotated[str, typer.Argument()],
    directory: Annotated[Path, typer.Option()] = Path("."),
    approve: Annotated[str | None, typer.Option(help="Exact pipeline-plan digest; no prompts.")] = None,
    resume: Annotated[bool, typer.Option(help="Explicitly restart a stopped controller, never failed stage jobs.")] = False,
    source_run: Annotated[str | None, typer.Option(help="Source for interactive planning only.")] = None,
) -> None:
    """Review once, then submit a persistent CPU controller; the terminal may close."""
    if approve is None and not can_prompt():
        fail("Use pipeline-plan, then pipeline-run NAME --approve DIGEST for noninteractive execution.")
    try:
        if approve is not None:
            if source_run is not None:
                raise ValueError("--source-run belongs to pipeline-plan; an approval cannot change its source")
            path = current_plan(directory, name, approve=approve)
        else:
            if resume:
                if source_run is not None:
                    raise ValueError("A resumed pipeline cannot change its source")
                path = current_plan(directory, name)
                plan = load_pipeline(path)
            else:
                plan = plan_pipeline(directory, name, source_run=source_run)
                path = Path(plan["plan_dir"]) / "plan.json"
            typer.echo(_summary(plan))
            if not typer.confirm("Submit this pipeline controller?", default=False):
                emit({"name": name, "digest": plan["digest"], "state": "WAITING"}, text="Not submitted. Frozen pipeline remains WAITING.")
                return
            approve = plan["digest"]
        result = submit_pipeline(path, approve, resume=resume)
    except _ERRORS as error:
        fail(error, code="pipeline_run_error")
    emit(result, text=f"Pipeline {name}: {result['state']}\nPersistent CPU controller recorded; this terminal may close.\nInspect: bindocracy pipeline-status {name} --digest {result['digest']}")


def _status_text(report):
    lines = [f"Pipeline {report['name']}: {report['state']}", f"Digest: {report['digest']}"]
    if report.get("error"):
        lines.append(report["error"])
    for stage in report["stages"]:
        lines.append(f"  {stage['name']:<24} {stage['state']:<20} {stage['run_id'] or 'not prepared'}")
        if stage.get("phase"):
            lines.append(f"    {stage['phase']}")
        if stage.get("waiting_reason"):
            lines.append(f"    {stage['waiting_reason']}")
        if stage.get("execution"):
            lines.append(f"    {progress_text(stage['execution'])}")
        if stage.get("database_run_id"):
            lines.append(f"    DB run: {stage['database_run_id']}")
        if stage.get("error"):
            lines.append(f"    {stage['error']}")
    for attempt in report["attempts"]:
        for job in attempt["jobs"]:
            lines.append(f"CPU controller {job['id'] or 'unconfirmed'}: {job['state']} (not a design job); log {attempt['log']}")
    return "\n".join(lines)


def pipeline_status_command(
    name: Annotated[str, typer.Argument()],
    directory: Annotated[Path, typer.Option()] = Path("."),
    digest: Annotated[str | None, typer.Option(help="Inspect a specific frozen revision; default latest planned.")] = None,
) -> None:
    """Show controller and exact stage runs without submitting or advancing anything."""
    try:
        result = pipeline_status(current_plan(directory, name, approve=digest))
    except _ERRORS as error:
        fail(error, code="pipeline_status_error")
    emit(result, text=_status_text(result))


def pipeline_results_command(
    name: Annotated[str, typer.Argument()],
    stage: Annotated[str, typer.Option(help="Exact completed stage name.")],
    metric: Annotated[str, typer.Option(help="Exact stored metric name.")],
    directory: Annotated[Path, typer.Option()] = Path("."),
    replicate: Annotated[int, typer.Option(min=0)] = 0,
    descending: Annotated[bool | None, typer.Option("--descending/--ascending", help="Default follows stored metric direction.")] = None,
    output: Annotated[Path | None, typer.Option(help="Write ranked rows to a new CSV file.")] = None,
    digest: Annotated[str | None, typer.Option()] = None,
) -> None:
    """Rank one exact stage/metric/replicate; exclude failed, missing and nonfinite rows."""
    try:
        result = pipeline_results(current_plan(directory, name, approve=digest), stage, metric,
                                  replicate=replicate, descending=descending, output=output)
    except _ERRORS as error:
        fail(error, code="pipeline_results_error")
    lines = [f"{name}/{stage}: {metric} replicate {replicate} ({result['direction']})"]
    lines.extend(f"{row['rank']:>4}  {row['value']:>12g}  {row['design_id']}  {row['sequence']}" for row in result["rows"])
    lines.append(f"{len(result['excluded'])} failed/missing/nonfinite measurements excluded.")
    if result["output"]:
        lines.append(f"CSV: {result['output']}")
    emit(result, text="\n".join(lines))


def register(root: typer.Typer) -> None:
    root.command("pipeline-init")(pipeline_init)
    root.command("pipeline-repair")(pipeline_repair)
    root.command("pipeline-plan")(pipeline_plan)
    root.command("pipeline-run")(pipeline_run)
    root.command("pipeline-status")(pipeline_status_command)
    root.command("pipeline-results")(pipeline_results_command)
