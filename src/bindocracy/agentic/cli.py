"""Installed, explicitly opt-in agent workflow commands."""
from pathlib import Path
from typing import Annotated, Callable

import typer

from bindocracy.agentic import service
from bindocracy.agentic.execution.state import RunnerError
from bindocracy.cli_output import emit, fail

app = typer.Typer(help="Prepare reviewed agent runs; execution always requires --execute.", no_args_is_help=True)


def _dispatch(operation: Callable, *args, **kwargs) -> None:
    try:
        result = operation(*args, **kwargs)
    except (RunnerError, OSError, ValueError) as error:
        fail(error, code="agent_run_error")
    except KeyboardInterrupt:
        fail("Agent command interrupted; inspect the saved run before resuming. Jobs were not cancelled.",
             code="interrupted", exit_code=130)
    emit(result)
    if result.get("exit_code", 0):
        raise typer.Exit(code=result["exit_code"])


@app.command("init")
def initialize(
    project: Annotated[Path | None, typer.Option(help="Existing project directory or bindocracy.yaml; otherwise discover from here.")] = None,
    campaign: Annotated[Path | None, typer.Option(help="Existing campaign directory or campaign.yaml; required if selection is ambiguous.")] = None,
    design: Annotated[str | None, typer.Option(help="RFD4 launch name, if the campaign has several.")] = None,
    scorer: Annotated[str | None, typer.Option(help="ESMFold2 launch or project scorer name, if several are configured.")] = None,
    output: Annotated[Path | None, typer.Option(help="New bundle directory; default: <campaign>/agent. Never overwritten.")] = None,
) -> None:
    """Add editable goals, roles and policy referencing an existing campaign. No execution."""
    from bindocracy.agentic.scaffold import initialize as scaffold
    _dispatch(scaffold, project=project, campaign=campaign, design=design, scorer=scorer, output=output)


@app.command("run")
def run(
    config: Annotated[Path, typer.Option(help="Reviewed run.yaml; relative references resolve beside it.")],
    execute: Annotated[bool, typer.Option(help="Authorize the configured model calls and scientific jobs.")] = False,
) -> None:
    """Preview by default; --execute snapshots inputs into a fresh <config-dir>/runs/ directory."""
    _dispatch(service.run, config, execute=execute,
              on_started=lambda work: typer.echo(f"Run directory: {work}", err=True))


@app.command("status")
def status(
    run: Annotated[Path, typer.Option(help="Saved run directory, not the editable bundle directory.")],
) -> None:
    """Read last saved state, calls and reservations without contacting models or the scheduler."""
    _dispatch(service.status, run)


@app.command("resume")
def resume(
    run: Annotated[Path, typer.Option(help="Existing adaptive run; only its frozen inputs are used.")],
    execute: Annotated[bool, typer.Option(help="Continue within the original deadline and remaining budgets.")] = False,
) -> None:
    """Preview a continuation by default; never reset budgets or reread editable configuration."""
    _dispatch(service.resume, run, execute=execute)


@app.command("report")
def report(
    run: Annotated[Path, typer.Option(help="Saved run containing the evidence to render.")],
) -> None:
    """Rebuild HTML and public conversation exports offline; no models or scientific jobs."""
    _dispatch(service.report, run)
