"""Human and machine entry points for the same campaign launch operations."""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Annotated
from uuid import uuid4

import typer
import yaml

from bindocracy.campaign.plan import load_plan
from bindocracy.campaign.plan_cli import workload_summary
from bindocracy.campaign.run_cli import _published_plan
from bindocracy.cli_output import can_prompt, emit, fail, human_style
from bindocracy.launches.authoring import add_launch, load_campaign, load_launch
from bindocracy.launches.execution import check_launch, prepare_launch, submit_launch
from bindocracy.launches.status import render_status, status_report
from bindocracy.onboarding.scorers import materialize_scorer

_ERRORS = (OSError, ValueError, RuntimeError, KeyError, yaml.YAMLError)


def launch_add(
    name: Annotated[str, typer.Argument(help="Name of the editable launch configuration.")],
    tool: Annotated[str, typer.Option(help="Registered generator or evaluator plugin.")],
    directory: Annotated[Path, typer.Option(help="Campaign directory.")] = Path("."),
    binder_length: Annotated[int | None, typer.Option(min=1)] = None,
    hotspots: Annotated[str | None, typer.Option(help="Comma-separated author residue IDs; overrides the campaign epitope for this launch only. Use an empty string for none.")] = None,
    config: Annotated[Path | None, typer.Option(help="Import an existing tool model YAML; required for evaluators.")] = None,
    account: Annotated[str | None, typer.Option()] = None,
    partition: Annotated[str | None, typer.Option(help="Worker partition; not the inherited controller partition.")] = None,
    gpus: Annotated[int | None, typer.Option(min=0)] = None,
    cpus: Annotated[int | None, typer.Option(min=1)] = None,
    memory_gb: Annotated[int | None, typer.Option(min=1)] = None,
    walltime: Annotated[str | None, typer.Option()] = None,
) -> None:
    """Add one tool configuration with its own sampling and launch resources."""
    try:
        resources = {key: value for key, value in {
            "gpus": gpus, "cpus": cpus, "memory_gb": memory_gb, "walltime": walltime,
        }.items() if value is not None}
        result = add_launch(
            directory, name, tool, binder_length=binder_length, config=config,
            hotspots=None if hotspots is None else tuple(hotspots.split(",")) if hotspots.strip() else (),
            resource_override=resources, account=account, partition=partition,
        )
    except _ERRORS as error:
        fail(error, code="launch_config_error")
    emit(result, text=(
        f"Launch configuration created: {result['config']}\n"
        "Edit settings and per-worker resources there. No job submitted.\n"
        f"Next: bindocracy launch-check {name}"
    ))


def _check_text(report: dict) -> str:
    resource = report["resources"]
    lines = [
        human_style(f"Ready: {report['config']} [{report['tool']}/{report['stage']}]", fg=typer.colors.GREEN),
        f"Target: {report['target']}; campaign: {report['campaign']}",
        "Hotspots: " + (", ".join(report["hotspots"]) or "none"),
        f"Tasks: {report['tasks']}; requested candidates per task: {report['requested_per_task']}",
        (
            f"Each worker: {resource['gpus']} GPU(s), {resource['cpus']} CPUs, "
            f"{resource['memory_gb']} GiB, {resource['walltime']}"
        ),
        f"Worker account/partition: {report['cluster']['account']}/{report['cluster']['default_partition']}",
        "Native inputs validated. Slurm access and model execution not tested. Nothing submitted.",
    ]
    lines.extend(f"Note: {note}" for note in report["warnings"])
    return "\n".join(lines)


def launch_check(
    name: Annotated[str, typer.Argument(help="Launch configuration name.")],
    directory: Annotated[Path, typer.Option()] = Path("."),
    source_run: Annotated[str | None, typer.Option(help="Completed design run for a scoring configuration.")] = None,
    selection_name: Annotated[str | None, typer.Option("--selection", help="Frozen reviewed selection instead of a complete source run.")] = None,
) -> None:
    """Validate current target, generated native inputs and worker resources locally."""
    try:
        result = check_launch(directory, name, source_run=source_run, selection_name=selection_name)
    except _ERRORS as error:
        fail(error, code="launch_validation_error")
    emit(result, text=_check_text(result))


def _prepare_on_compute(directory: Path, name: str, source_run: str | None,
                        selection_name: str | None = None) -> dict:
    campaign, root = load_campaign(directory)
    launch = load_launch(root, name)
    if os.environ.get("SLURM_JOB_ID"):
        return prepare_launch(root, name, source_run=source_run, selection_name=selection_name)
    # Generator preflight is read-only and needs no database. Catch invalid
    # authoring before requesting even the small planning allocation.
    if launch.stage == "design":
        check_launch(root, name, source_run=source_run, selection_name=selection_name)
    controller = campaign.site.controller
    if controller.gpus:
        raise ValueError("Compute planning requires a CPU controller in campaign.yaml.")
    if can_prompt():
        typer.echo(
            f"Planning on {controller.account}/{controller.partition} "
            "(1 CPU, 2 GiB, 5 min; no target job submitted yet)…"
        )
    cli = Path(sys.executable).absolute().with_name("bindocracy")
    completed = subprocess.run([
        "srun", "--nodes=1", "--ntasks=1", "--cpus-per-task=1", "--mem=2G", "--time=00:05:00",
        f"--account={controller.account}", f"--partition={controller.partition}",
        *([f"--constraint={controller.constraint}"] if controller.constraint else []),
        str(cli), "--json", "launch-plan", name, "--directory", str(root),
        *(["--source-run", source_run] if source_run else []),
        *(["--selection", selection_name] if selection_name else []),
    ], cwd=root, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False,
        env={key: value for key, value in os.environ.items()
             if not key.startswith(("SRUN_", "SBATCH_"))})
    if completed.returncode:
        diagnostic = completed.stderr.strip() or completed.stdout.strip()
        try:
            envelope, _ = json.JSONDecoder().raw_decode(diagnostic)
            diagnostic = envelope["error"]["message"]
        except (ValueError, KeyError, TypeError):
            pass
        raise ValueError(
            f"Planning failed (exit {completed.returncode}); no target job submitted.\n{diagnostic}"
        )
    try:
        envelope = json.loads(completed.stdout)
        if envelope["ok"] is not True:
            raise ValueError("Planning did not return success")
        result = envelope["result"]
        _published_plan(Path(result["plan"]), campaign.site.latency_wait)
        return result
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError(f"Cannot read compute planning result; inspect bindocracy status: {error}") from error


def launch_plan(
    name: Annotated[str, typer.Argument(help="Launch configuration name.")],
    directory: Annotated[Path, typer.Option()] = Path("."),
    source_run: Annotated[str | None, typer.Option()] = None,
    selection_name: Annotated[str | None, typer.Option("--selection", help="Frozen reviewed selection for scoring.")] = None,
    on_compute: Annotated[bool, typer.Option(help="Use the inherited CPU controller partition for preparation.")] = False,
) -> None:
    """Freeze a new run without submitting target jobs. Agents use the returned digest."""
    try:
        prepare = _prepare_on_compute if on_compute else prepare_launch
        result = prepare(directory, name, source_run=source_run, selection_name=selection_name)
    except _ERRORS as error:
        fail(error, code="launch_plan_error")
    emit(result, text=(
        f"Prepared {result['run_id']}: {result['tool']}/{result['config']} ({result['stage']})\n"
        f"Plan: {result['plan']}\nApproval digest: {result['digest']}\n"
        "WAITING means prepared, not queued in Slurm.\n"
        f"Submit: bindocracy launch-submit {result['run_id']} --approve {result['digest']}"
    ))


def launch_submit(
    run_id: Annotated[str, typer.Argument(help="Prepared run ID, e.g. r0001.")],
    approve: Annotated[str, typer.Option(help="Exact digest returned by launch-plan.")],
    directory: Annotated[Path, typer.Option()] = Path("."),
) -> None:
    """Submit a reviewed run idempotently, respecting campaign concurrency limits."""
    try:
        result = submit_launch(directory, run_id, approve)
    except _ERRORS as error:
        fail(error, code="launch_submit_error")
    emit(result, text=f"Run {run_id}: {result['state']}\nInspect: bindocracy status")


def _interactive_run(directory: Path, name: str, source_run: str | None = None,
                     selection_name: str | None = None) -> None:
    if not can_prompt():
        fail("Interactive launch requires a terminal. Use launch-plan, then launch-submit --approve for automation.")
    try:
        result = _prepare_on_compute(directory, name, source_run, selection_name=selection_name)
        plan = load_plan(result["plan"])
        typer.echo(f"Prepared {result['run_id']} — {result['tool']}/{result['config']} ({result['stage']})")
        typer.echo(workload_summary(plan))
        if not typer.confirm("Submit this run?", default=False):
            emit(result, text=(
                f"Not submitted. {result['run_id']} remains WAITING.\n"
                f"To submit later: bindocracy launch-submit {result['run_id']} --approve {result['digest']}"
            ))
            return
        result = submit_launch(directory, result["run_id"], result["digest"])
    except _ERRORS as error:
        fail(error, code="launch_error")
    emit(result, text=f"Run {result['run_id']}: {result['state']}\nInspect: bindocracy status")


def launch_run(
    name: Annotated[str, typer.Argument(help="Launch configuration name.")],
    directory: Annotated[Path, typer.Option()] = Path("."),
) -> None:
    """Validate, freeze, show resources and ask before submitting a design launch."""
    _interactive_run(directory, name)


def generate_all(
    directory: Annotated[Path, typer.Option()] = Path("."),
    name: Annotated[str | None, typer.Option(help="Persistent batch name; defaults to a new unique name.")] = None,
    plan_only: Annotated[bool, typer.Option(help="Freeze and print the batch for exact-digest automation; do not submit.")] = False,
) -> None:
    """Review once and run all generator configurations under shared campaign limits."""
    from bindocracy.pipelines.cli import pipeline_plan, pipeline_run
    from bindocracy.pipelines.planning import generator_launches, init_generation_pipeline

    if not plan_only and not can_prompt():
        fail("Use generate-all --name NAME --plan-only, then pipeline-run NAME --approve DIGEST.")
    try:
        choices = generator_launches(directory)
        if not choices:
            raise ValueError("No generator configurations. Use bindocracy launch-add NAME --tool TOOL.")
        name = name or "batch-" + uuid4().hex[:12]
        init_generation_pipeline(directory, name, choices)
    except _ERRORS as error:
        fail(error, code="launch_error")
    if plan_only:
        pipeline_plan(name, directory=directory)
    else:
        pipeline_run(name, directory=directory)


def run_command(
    name: Annotated[str | None, typer.Argument(help="Launch configuration; prompted if several exist.")] = None,
    directory: Annotated[Path, typer.Option()] = Path("."),
    all_launches: Annotated[bool, typer.Option("--all", help="Review and launch every generator configuration with a persistent pipeline controller.")] = False,
) -> None:
    """Start a launch from a target-scoped campaign, using saved per-worker resources."""
    if not can_prompt():
        fail(
            "run requires a terminal. Use pipeline-plan and pipeline-run --approve for batches; "
            "launch-plan and launch-submit --approve for a single configuration."
        )
    try:
        _, root = load_campaign(directory)
        if all_launches and name is not None:
            raise ValueError("Choose a configuration name or --all, not both.")
        if name is not None:
            if load_launch(root, name).stage != "design":
                raise ValueError("run requires a generator; use score-run for an evaluator configuration.")
            choices = [name]
        else:
            from bindocracy.pipelines.planning import generator_launches

            choices = generator_launches(root)
        if not choices:
            raise ValueError("No generator configurations. Use bindocracy launch-add NAME --tool TOOL.")
        if all_launches:
            generate_all(directory=root)
            return
        if name is None:
            if len(choices) == 1:
                name = choices[0]
            else:
                typer.echo("Launch configurations: " + ", ".join(choices))
                name = typer.prompt("Configuration")
        if name not in choices:
            raise ValueError("Choose a generator configuration: " + ", ".join(choices))
    except _ERRORS as error:
        fail(error, code="launch_error")
    _interactive_run(root, name)


def score_run(
    scorer: Annotated[str, typer.Option(help="Existing evaluator launch or named project scorer preset.")],
    source_run: Annotated[str | None, typer.Argument(help="Completed design run; omit when using --selection.")] = None,
    selection_name: Annotated[str | None, typer.Option("--selection", help="Exact frozen reviewed candidates, never the whole source run.")] = None,
    directory: Annotated[Path, typer.Option()] = Path("."),
    plan_only: Annotated[bool, typer.Option(help="Freeze scoring inputs without prompting/submitting.")] = False,
    author_only: Annotated[bool, typer.Option(help="Materialize editable launch only; no assets or completed source needed.")] = False,
) -> None:
    """Score a complete design run or a frozen reviewed selection."""
    try:
        if source_run is not None and selection_name is not None:
            raise ValueError("Choose a source run or --selection, not both.")
        if not author_only and source_run is None and selection_name is None:
            raise ValueError("Specify a completed source run or --selection NAME.")
        if author_only and plan_only:
            raise ValueError("Choose --author-only or --plan-only, not both.")
        authored = materialize_scorer(directory, scorer)
    except _ERRORS as error:
        fail(error, code="score_run_error")
    if author_only:
        issues = authored.get("installation_issues", ())
        emit(authored, text=(
            f"Edit scorer: {authored['config']}\n"
            + ("Created from project preset.\n" if authored["created"] else "Existing edits preserved.\n")
            + ("Installation needed before planning:\n- " + "\n- ".join(issues) + "\n" if issues else "")
            + "Nothing planned or submitted."
        ))
    elif plan_only:
        try:
            result = prepare_launch(directory, scorer, source_run=source_run, selection_name=selection_name)
        except _ERRORS as error:
            fail(error, code="launch_plan_error")
        emit({**result, "scorer_config": authored}, text=(
            f"Scorer configuration: {authored['config']}\n"
            f"Prepared {result['run_id']} from {source_run or 'selection ' + selection_name}\nPlan: {result['plan']}\n"
            f"Approval digest: {result['digest']}\nNothing submitted.\n"
            f"Submit: bindocracy launch-submit {result['run_id']} --approve {result['digest']}"
        ))
    else:
        _interactive_run(directory, scorer, source_run, selection_name=selection_name)


def status_command(
    directory: Annotated[Path, typer.Option(help="Campaign or configured project directory.")] = Path("."),
    campaign: Annotated[str | None, typer.Option()] = None,
    target: Annotated[str | None, typer.Option()] = None,
    tool: Annotated[str | None, typer.Option()] = None,
    config: Annotated[str | None, typer.Option()] = None,
) -> None:
    """Show runs grouped by target/campaign, using recorded identities and Slurm IDs."""
    try:
        report = status_report(directory, campaign=campaign, target=target, tool=tool, config=config)
    except _ERRORS as error:
        fail(error, code="status_error")
    emit(report, text=render_status(report))


def register(root: typer.Typer) -> None:
    root.command("launch-add")(launch_add)
    root.command("launch-check")(launch_check)
    root.command("launch-plan")(launch_plan)
    root.command("launch-run")(launch_run)
    root.command("launch-submit")(launch_submit)
    root.command("score-run")(score_run)
    root.command("status")(status_command)
    root.command("campaign-status")(status_command)
    root.command("run")(run_command)
    root.command("generate-all")(generate_all)
