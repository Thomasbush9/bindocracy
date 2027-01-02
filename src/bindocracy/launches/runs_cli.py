"""Human prompts and machine flags call the same authored-run services."""
from pathlib import Path
from typing import Annotated

import duckdb
import typer
import yaml

from bindocracy.cli_output import can_prompt, emit, fail
from bindocracy.launches.campaign_settings import BUDGET_HELP, read_settings, save_settings
from bindocracy.launches.run_configuration import read_configuration, save_configuration
from bindocracy.launches.runs import (
    add_campaign_scorer,
    installed_tools,
    new_run,
    run_campaign,
)
from bindocracy.launches.scoring import score_database
from bindocracy.onboarding.scorers import PRESETS

_ERRORS = (OSError, ValueError, RuntimeError, KeyError, yaml.YAMLError, duckdb.Error)


def new_run_command(
    name: Annotated[str, typer.Argument(help="Stable authored run name.")],
    directory: Annotated[Path, typer.Option(help="Campaign directory.")] = Path("."),
    config: Annotated[Path | None, typer.Option(help="Run YAML with generators, scorers and orchestration.")] = None,
    generator: Annotated[list[str] | None, typer.Option(help="Installed generator tool; repeat for parallel generators.")] = None,
    scorer: Annotated[list[str] | None, typer.Option(help="Campaign scorer name or explicit preset; repeat as needed.")] = None,
    binder_length: Annotated[int | None, typer.Option(min=1)] = None,
    interactive: Annotated[bool, typer.Option("--interactive", help="Use text prompts (never in JSON mode).")] = False,
    tui: Annotated[bool, typer.Option("--tui", help="Open the terminal run editor (never in JSON mode).")] = False,
) -> None:
    """Author a generator+scorer run with independent editable tool YAML files."""
    try:
        if interactive and tui:
            raise ValueError("Use --interactive or --tui, not both")
        if config is not None and (interactive or tui):
            raise ValueError("Use --config or an interactive editor, not both")
        if (interactive or tui) and not can_prompt():
            raise ValueError("--interactive/--tui requires a terminal and cannot be used with --json")
        if config is not None and (generator or scorer or binder_length is not None):
            raise ValueError("Use --config or tool-selection flags, not both")
        if tui:
            from bindocracy.launches.runs_tui import run_new_run_tui

            result = run_new_run_tui(directory, name, generators=generator or (),
                                     scorers=scorer or (), binder_length=binder_length)
            if result is None:
                return
        else:
            if config is None and (interactive or not generator or not scorer):
                if not can_prompt():
                    raise ValueError("Supply --config RUN.yaml or both --generator TOOL and --scorer NAME")
                choices = installed_tools(directory)
                typer.echo("Installed generators: " + ", ".join(choices["generators"]))
                models = [
                    row["name"] + (f" ({', '.join(row['variants'])})" if row["variants"] else "")
                    for row in choices["scorer_models"]
                ]
                typer.echo("Installed scorer models: " + (", ".join(models) or "none"))
                typer.echo("Choose a campaign scorer or explicit preset: " + ", ".join(choices["scorer_choices"]))
                if not generator:
                    generator = [item.strip() for item in typer.prompt("Generators (comma-separated)").split(",") if item.strip()]
                if not scorer:
                    scorer = [item.strip() for item in typer.prompt("Scorers (comma-separated)").split(",") if item.strip()]
                if binder_length is None:
                    binder_length = typer.prompt("Binder length", type=int)
            result = new_run(directory, name, config=config, generators=generator or (),
                             scorers=scorer or (), binder_length=binder_length)
    except _ERRORS as error:
        fail(error, code="run_config_error")
    emit(result, text=f"Created {result['config']}\nEdit per-tool settings/resources there; launch with bindocracy run {result['name']}.")


def edit_run_command(
    name: Annotated[str, typer.Argument(help="Saved, unsubmitted authored run name.")],
    directory: Annotated[Path, typer.Option(help="Campaign directory.")] = Path("."),
    config: Annotated[Path | None, typer.Option(help="Replacement run YAML; never opens an editor.")] = None,
    tui: Annotated[bool, typer.Option("--tui", help="Edit all settings in a terminal (never in JSON mode).")] = False,
) -> None:
    """Edit a saved draft without submitting; submitted runs require a new named run."""
    try:
        if tui and config is not None:
            raise ValueError("Use --config or --tui, not both")
        if tui:
            if not can_prompt():
                raise ValueError("--tui requires a terminal and cannot be used with --json")
            from bindocracy.launches.run_config_tui import run_edit_run_tui

            result = run_edit_run_tui(directory, name)
            if result is None:
                return
        else:
            if config is None:
                raise ValueError("Supply --tui or --config RUN.yaml to edit an unsubmitted run")
            original = read_configuration(directory, name)
            result = save_configuration(directory, name, config, original=original)
    except _ERRORS as error:
        fail(error, code="run_config_error")
    emit(result, text=f"Saved {result['config']}\nNo jobs submitted.")


def run_command(
    name: Annotated[str, typer.Argument(help="Authored run name or 'all'.")],
    directory: Annotated[Path, typer.Option()] = Path("."),
) -> None:
    """Dispatch enabled runs under shared campaign limits; repeat safely to attach."""
    try:
        result = run_campaign(directory, name)
    except _ERRORS as error:
        fail(error, code="run_error")
    emit(result, text="\n".join(f"{run['name']}: {run['state']}" for run in result["runs"]))


def add_scorer_command(
    name: Annotated[str, typer.Argument(help="Campaign-local scorer configuration name.")],
    directory: Annotated[Path, typer.Option()] = Path("."),
    config: Annotated[Path | None, typer.Option(help="Explicit native model protocol or LaunchConfig YAML.")] = None,
    preset: Annotated[str | None, typer.Option(help="Explicit scientific preset, e.g. sequence or boltz2-smoke.")] = None,
) -> None:
    """Add a scorer without generating any new candidates."""
    try:
        if config is None and preset is None and can_prompt():
            typer.echo("Presets: " + ", ".join(PRESETS))
            preset = typer.prompt("Scoring preset (or enter a YAML file path)")
            if preset not in PRESETS:
                config, preset = Path(preset), None
        result = add_campaign_scorer(directory, name, config=config, preset=preset)
    except _ERRORS as error:
        fail(error, code="scorer_config_error")
    emit(result, text=f"Created {result['config']}\nScore existing candidates: bindocracy score all --scorer {name}")


def score_command(
    scope: Annotated[str, typer.Argument(help="Use 'all' for campaign database candidates.")],
    directory: Annotated[Path, typer.Option()] = Path("."),
    scorer: Annotated[str | None, typer.Option(help="Campaign scorer; omitted means every configured campaign scorer.")] = None,
) -> None:
    """Score missing exact protocol/metric/replica measurements, without regeneration."""
    try:
        if scope != "all":
            raise ValueError("Use bindocracy score all [--scorer NAME]")
        result = score_database(directory, scorer=scorer)
    except _ERRORS as error:
        fail(error, code="score_error")
    emit(result, text="\n".join(
        f"{item['scorer']}: {item['complete']}/{item['candidates']} complete; "
        f"{item['missing']} missing, {item['new_candidates']} newly dispatched"
        for item in result["scorers"]
    ))


def campaign_settings_command(
    directory: Annotated[Path, typer.Option(help="Campaign directory.")] = Path("."),
    config: Annotated[Path | None, typer.Option(
        help="Budget YAML: site.max_workers, site.max_total_gpus and optional site.controller.walltime.",
    )] = None,
    max_workers: Annotated[int | None, typer.Option(min=1, help="Explicit campaign-wide shared worker ceiling.")] = None,
    max_total_gpus: Annotated[int | None, typer.Option(min=0, help="Explicit campaign-wide shared GPU ceiling.")] = None,
    controller_walltime: Annotated[str | None, typer.Option(help="Controller Slurm walltime; not worker walltime.")] = None,
    tui: Annotated[bool, typer.Option("--tui", help="Open the campaign budget form (never in JSON mode).")] = False,
) -> None:
    """Inspect or explicitly change shared campaign budgets; never submit jobs.

    With no edit options, prints a config-compatible snapshot. Flags and --config
    use the same validation and save service as --tui.
    """
    try:
        flags = max_workers is not None or max_total_gpus is not None or controller_walltime is not None
        if sum((tui, config is not None, flags)) > 1:
            raise ValueError("Use --tui, --config, or budget flags, not a mixture")
        if tui:
            if not can_prompt():
                raise ValueError("--tui requires a terminal and cannot be used with --json")
            from bindocracy.launches.campaign_settings_tui import run_campaign_settings_tui

            result = run_campaign_settings_tui(directory)
            if result is None:
                return
        elif config is not None:
            result = save_settings(directory, config)
        elif flags:
            original = read_settings(directory)
            document = {"site": {
                **original["site"], "controller": dict(original["site"]["controller"]),
            }}
            if max_workers is not None:
                document["site"]["max_workers"] = max_workers
            if max_total_gpus is not None:
                document["site"]["max_total_gpus"] = max_total_gpus
            if controller_walltime is not None:
                document["site"]["controller"]["walltime"] = controller_walltime
            result = save_settings(directory, document, original=original)
        else:
            result = read_settings(directory)
    except _ERRORS as error:
        fail(error, code="campaign_settings_error")
    edited = tui or config is not None or flags
    emit(result, text=("Saved campaign budgets. No jobs submitted.\n" if edited else "")
         + yaml.safe_dump({"site": result["site"]}, sort_keys=False) + "\n" + BUDGET_HELP)


def register(root: typer.Typer) -> None:
    root.command("new-run")(new_run_command)
    root.command("edit-run")(edit_run_command)
    root.command("campaign-settings")(campaign_settings_command)
    root.command("run")(run_command)
    root.command("add-scorer")(add_scorer_command)
    root.command("score")(score_command)
