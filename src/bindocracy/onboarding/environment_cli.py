"""Human and automation entry points to the same installation services."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated

import typer

from bindocracy.cli_output import can_prompt, emit, fail
from bindocracy.discovery import describe_tool, list_tools
from bindocracy.provisioning.cli import (
    Accept,
    Assets,
    DryRun,
    Project,
    Replace,
    Root,
    Settings,
    tools_catalog,
    tools_install,
)
from bindocracy.provisioning.cli import (
    tools_link as link_recipe,
)
from bindocracy.provisioning.gpu_test import tools_test

from .environment import (
    initialize,
    link_environment,
    user_config_path,
    validate_environment,
)


def register(root: typer.Typer) -> None:
    tools = typer.Typer(help="Manage persistent user tools and shared cached assets.",
                        invoke_without_command=True)
    tools.callback()(manage_tools)
    tools.command("init")(tools_init)
    tools.command("list")(list_tools)
    tools.command("describe")(describe_tool)
    tools.command("catalog")(tools_catalog)
    tools.command("install")(tools_install)
    tools.command("link")(tools_link)
    tools.command("validate")(tools_validate)
    tools.command("test")(tools_test)
    from bindocracy.provisioning.weights import weights_install

    from .msa import msa_setup

    # Same commands as the top-level weights-install and msa-setup, grouped with the tools.
    tools.command("weights")(weights_install)
    tools.command("msa")(msa_setup)
    root.add_typer(tools, name="tools")
    root.command("tui")(tui_command)


def tools_init(
    cache: Annotated[Path | None, typer.Option("--cache", help="Shared campaign-independent asset cache. BINDOCRACY_CACHE takes precedence.")] = None,
    config: Annotated[Path | None, typer.Option("--config", help="Native Project YAML; relative tool paths resolve beside this file.")] = None,
) -> None:
    """Save ~/.bindocracy/config.yaml (BINDOCRACY_CONFIG overrides); no Slurm required."""
    try:
        project, destination = initialize(cache, config)
        emit({"config": str(destination), "cache": str(project.images_dir),
              "tools": list(project.tools), "execution_configured": project.cluster is not None and project.site is not None},
             text=f"User environment: {destination}\nAsset cache: {project.images_dir}\n"
                  "Next: bindocracy tools list; tools install RECIPE or tools link DIRECTORY.")
    except (OSError, ValueError) as error:
        fail(error)


def tools_link(
    recipe: Annotated[str | None, typer.Argument(help="Previously validated Bindocracy directory/config, recipe ID, or recipe YAML.")] = None,
    project: Project = None, asset: Assets = None, settings: Settings = None, root: Root = None,
    directory: Annotated[Path | None, typer.Option(help="Source for a recipe link, or previous environment when no recipe is given.")] = None,
    accept_license: Accept = False,
    replace_registration: Replace = False,
    dry_run: DryRun = False,
) -> None:
    """Link external assets without copying them or changing shared configuration."""
    try:
        source = Path(recipe).expanduser() if recipe is not None else directory
        whole_environment = recipe is None or (source is not None and source.is_dir())
        if source is not None and source.is_file() and not whole_environment:
            from .project import _read_yaml

            # Project exports and recipe documents have different native schemas.
            whole_environment = "images_dir" in _read_yaml(source)
        if whole_environment:
            if source is None:
                raise ValueError("Supply a previous environment directory or a recipe ID")
            if dry_run:
                raise ValueError("--dry-run reviews one recipe; name a recipe ID with --directory SOURCE")
            if project is not None or asset or settings or root is not None or accept_license:
                raise ValueError("Recipe options require a recipe ID; whole environments link into the private user config")
            if recipe is not None and directory is not None:
                raise ValueError("Choose a source directory argument or --directory, not both")
            linked, destination = link_environment(source, replace=replace_registration)
            emit({"config": str(destination), "source": str(source.absolute()),
                  "tools": list(linked.tools), "mode": "link", "runtime_qualified": False},
                 text=f"Linked tool paths in {destination}. Shared assets/configuration were not changed.\n"
                      "Static validation only; GPU runtime and model inference are not qualified.")
        else:
            link_recipe(recipe, project, asset, settings, root, directory,
                        accept_license, replace_registration, dry_run)
    except (OSError, ValueError) as error:
        fail(error)


def tools_validate(
    tool: Annotated[str | None, typer.Argument(help="Configured tool or msa; omit to validate all.")] = None,
    project: Project = None,
) -> None:
    """Validate declared paths and image headers without executing tools."""
    try:
        result = validate_environment(tool, project)
        emit(result, text="Validated: " + ", ".join(result["tools"]) + "\n" + result["qualification"])
    except (OSError, ValueError) as error:
        fail(error)


def open_app(section: str) -> None:
    try:
        if not can_prompt() or not sys.stdout.isatty():
            raise ValueError("The terminal app requires an interactive terminal; do not combine it with --json")
        first = not user_config_path().exists()
        if first:
            initialize()
        from bindocracy.provisioning.tui import run_setup_tui

        run_setup_tui(config=user_config_path(), section=section, welcome=first)
    except (OSError, ValueError) as error:
        fail(error)


def tui_command(
    section: Annotated[str, typer.Argument(help="Where to open: tools, targets or campaigns.")] = "tools",
) -> None:
    """Open the terminal app: install tools, create targets and campaigns, author and start runs."""
    open_app(section)


def manage_tools(
    ctx: typer.Context,
    tui: Annotated[bool, typer.Option("--tui", help="Open the full-screen terminal tool manager using the persistent user environment.")] = False,
) -> None:
    """Show the installed tools; --tui opens the full-screen manager."""
    if ctx.invoked_subcommand is not None:
        if tui:
            fail("Use tools --tui without a subcommand")
        return
    if tui:
        open_app("tools")
        return
    try:
        if not user_config_path().exists():
            initialize()
        list_tools()
        if can_prompt():
            typer.echo("\nManage them: bindocracy tools --tui   ·   all commands: bindocracy tools --help")
    except (OSError, ValueError) as error:
        fail(error)
