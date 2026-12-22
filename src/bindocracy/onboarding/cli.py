"""Human and machine entry points for project onboarding."""

import shlex
import subprocess
import sys
from http.client import HTTPException
from pathlib import Path
from typing import Annotated

import typer
import yaml

from bindocracy.cli_output import can_prompt, emit, fail, human_style
from bindocracy.onboarding.campaign import create_campaign, read_overrides
from bindocracy.onboarding.project import load_project, setup
from bindocracy.onboarding.scorers import PRESETS, add_scorer
from bindocracy.onboarding.targets import add_target
from bindocracy.onboarding.templates import generator_tools

ProjectOption = Annotated[Path | None, typer.Option(help="Project directory or bindocracy.yaml; otherwise find from here.")]


def setup_command(
    config: Annotated[Path | None, typer.Option(help="Complete or partial setup YAML; relative paths use its directory.")] = None,
    project_dir: Annotated[Path | None, typer.Option(help="Project directory; defaults to the setup file's directory or here.")] = None,
    images_dir: Annotated[Path | None, typer.Option(help="Shared assets directory or a new storage directory; defaults to project/images.")] = None,
    account: Annotated[str | None, typer.Option(help="Slurm account inherited by workers and the CPU controller.")] = None,
    gpu_partition: Annotated[str | None, typer.Option(help="Default GPU worker partition.")] = None,
    cpu_partition: Annotated[str | None, typer.Option(help="CPU-only planning/controller partition.")] = None,
    max_workers: Annotated[int | None, typer.Option(min=1, help="Concurrent workers within a campaign (default 1).")] = None,
    max_gpus: Annotated[int | None, typer.Option(min=0, help="Campaign GPU admission ceiling (default 1).")] = None,
    non_interactive: Annotated[bool, typer.Option(help="Report missing values instead of asking questions.")] = False,
    tui: Annotated[bool, typer.Option("--tui", help="Open the optional terminal setup interface. Requires an interactive terminal.")] = False,
    link: Annotated[list[str] | None, typer.Option("--link", help="Link a store recipe; repeat for different tools.")] = None,
    install: Annotated[list[str] | None, typer.Option("--install", help="Install a store recipe; repeat for different tools.")] = None,
    directory: Annotated[Path | None, typer.Option(help="Existing project, repository or assets directory for linking.")] = None,
    root: Annotated[Path | None, typer.Option(help="New managed installation library; defaults to images_dir/tools.")] = None,
    asset: Annotated[list[str] | None, typer.Option("--asset", help="ID=PATH override for a single selected recipe.")] = None,
    settings: Annotated[list[str] | None, typer.Option("--set", help="RUNTIME.FIELD=TEXT for a single selected recipe.")] = None,
    accept_license: Annotated[bool, typer.Option(help="Acknowledge selected recipes' license requirements; does not grant access.")] = False,
    allow_build: Annotated[bool, typer.Option(help="Approve trusted source/container builds on CPU Slurm resources.")] = False,
    builder: Annotated[str, typer.Option(help="Container builder: singularity or apptainer.")] = "singularity",
    fakeroot: Annotated[bool, typer.Option(help="Use the builder's unprivileged --fakeroot mode.")] = False,
    build_cpus: Annotated[int | None, typer.Option(min=1, help="Build CPUs; default: recipe recommendation.")] = None,
    build_memory_gb: Annotated[int | None, typer.Option(min=1, help="Build RAM in GiB; default: recipe recommendation.")] = None,
    build_walltime: Annotated[str | None, typer.Option(help="Build time limit; default: recipe recommendation.")] = None,
) -> None:
    """Save project defaults, then browse, link or install tools from the store."""
    try:
        overrides = {
            key: value for key, value in {
                "images_dir": images_dir.expanduser().absolute() if images_dir is not None else None,
                "cluster.account": account,
                "site.controller.account": account,
                "cluster.default_partition": gpu_partition,
                "site.controller.partition": cpu_partition,
                "site.max_workers": max_workers,
                "site.max_total_gpus": max_gpus,
            }.items() if value is not None
        }
        interactive = can_prompt() and not non_interactive
        if tui:
            if not interactive or not sys.stdout.isatty():
                raise ValueError("--tui requires an interactive terminal; do not combine it with --json or --non-interactive")
            if (link or install or directory or root or asset or settings or accept_license
                    or allow_build or fakeroot or builder != "singularity"
                    or build_cpus is not None or build_memory_gb is not None or build_walltime is not None):
                raise ValueError("--tui uses its own tool/asset/build forms; use explicit installation flags without --tui")
            from bindocracy.provisioning.tui import run_setup_tui

            project, path, installations = run_setup_tui(
                config=config, project_dir=project_dir, overrides=overrides,
            )
        else:
            project, path = setup(config, project_dir, interactive=interactive, overrides=overrides)
            from bindocracy.provisioning.setup import setup_tools

            installations = setup_tools(
                path, links=link, installs=install, directory=directory, root=root,
                assets=asset, settings=settings, interactive=interactive,
                accept_license=accept_license, allow_build=allow_build, builder=builder,
                fakeroot=fakeroot, build_cpus=build_cpus, build_memory_gb=build_memory_gb,
                build_walltime=build_walltime,
            )
        project, _ = load_project(path)
    except (OSError, HTTPException, ValueError, KeyError, yaml.YAMLError, subprocess.SubprocessError) as error:
        fail(error, code="setup_error")
    emit({"project": path, "tools": tuple(project.tools), "images_dir": project.images_dir,
          "installations": installations}, text=(
        human_style(f"Project configured: {project.project_dir}", fg=typer.colors.GREEN, bold=True)
        + f"\nSettings: {path}\nImages: {project.images_dir}\n"
        + "Configured tools: " + (", ".join(project.tools) or "none")
        + "\nPaths and container headers checked; model execution and GPU scheduler access are not tested.\n"
        + f"\nNext:\n  cd {shlex.quote(str(project.project_dir))}\n"
          "  bindocracy check-install\n"
          "  bindocracy tools\n"
        + ("  bindocracy setup  # browse the store to link or install tools\n" if not project.tools else "")
        + "  bindocracy target-add NAME --directory /path/to/target\n"
          "  bindocracy new-campaign"
    ))


def tools_command(
    project: ProjectOption = None,
    tui: Annotated[bool, typer.Option("--tui", help="Open the optional terminal tool manager.")] = False,
) -> None:
    """Browse or add tools using saved project settings; no cluster setup repetition."""
    from bindocracy.provisioning.catalog import catalog_report, render_catalog
    from bindocracy.provisioning.setup import setup_tools

    try:
        if tui and (not can_prompt() or not sys.stdout.isatty()):
            raise ValueError("--tui requires an interactive terminal; use tools-list or tools-catalog for scripts")
        _, path = load_project(project, validate_installation=False)
        if tui:
            from bindocracy.provisioning.tui import run_setup_tui

            _, path, installations = run_setup_tui(config=path)
        elif can_prompt():
            installations = setup_tools(path, interactive=True)
        else:
            report = catalog_report(path)
            emit(report, text=render_catalog(report))
            return
        emit({"project": path, "installations": installations},
             text=f"Tool settings saved: {path}\nRun bindocracy tools to add tools or review registrations.")
    except (OSError, HTTPException, ValueError, KeyError, yaml.YAMLError, subprocess.SubprocessError) as error:
        fail(error, code="setup_error")


def target_add_command(
    name: Annotated[str, typer.Argument(help="Unique target name within this project.")],
    directory: Annotated[Path, typer.Option(help="Directory holding target structures, FASTA and optional MSA.")],
    project: ProjectOption = None,
    structure: Annotated[list[Path] | None, typer.Option(help="Explicit structure; repeat for CIF and PDB. Paths are relative to the target directory or absolute.")] = None,
    fasta: Annotated[Path | None, typer.Option(help="Explicit FASTA; otherwise discover or derive it from structure.")] = None,
    chain: Annotated[str | None, typer.Option(help="Target chain; required when structure chains are ambiguous.")] = None,
    hotspots: Annotated[str | None, typer.Option(help="Comma-separated author residue IDs; empty means no hotspots.")] = None,
    non_interactive: Annotated[bool, typer.Option(help="Refuse ambiguous inputs instead of prompting.")] = False,
) -> None:
    """Register a target directory without copying shared structures or inventing hotspots."""
    try:
        settings, _ = load_project(project, validate_installation=False)
        selected = None if hotspots is None else tuple(value.strip() for value in hotspots.split(",") if value.strip())
        manifest = add_target(
            settings, name, directory, structure=tuple(structure) if structure else None, fasta=fasta, chain=chain,
            hotspots=selected, interactive=can_prompt() and not non_interactive,
        )
    except (OSError, ValueError, KeyError, yaml.YAMLError) as error:
        fail(error, code="target_registration_error")
    emit({"target": name, "manifest": manifest}, text=(
        human_style(f"Target registered: {name}", fg=typer.colors.GREEN, bold=True)
        + f"\nManifest: {manifest}\nNext: bindocracy new-campaign --target {shlex.quote(name)}"
    ))


def new_campaign(
    directory: Annotated[Path, typer.Argument(help="New campaign directory; never overwritten.")] = Path("my-campaign"),
    project: ProjectOption = None,
    target: Annotated[str | None, typer.Option(help="Previously registered target name.")] = None,
    tools: Annotated[str | None, typer.Option(help="Comma-separated configured generators; omit for an empty campaign.")] = None,
    binder_length: Annotated[int | None, typer.Option(min=1, help="Explicit designed binder length when generators are selected.")] = None,
    hotspots: Annotated[str | None, typer.Option(help="Override target hotspots: comma-separated author IDs or residue numbers; empty clears them.")] = None,
    interactive: Annotated[bool, typer.Option(help="Prompt for target, generators and binder length.")] = False,
    config: Annotated[Path | None, typer.Option(help="Partial campaign overrides: cluster, site, resources, tools.")] = None,
    account: Annotated[str | None, typer.Option(help="Override the GPU workers' Slurm account.")] = None,
    partition: Annotated[str | None, typer.Option(help="Override the GPU workers' partition, not the CPU controller.")] = None,
    site: Annotated[Path | None, typer.Option(help="Partial site YAML overriding controller/concurrency settings.")] = None,
    gpus: Annotated[int | None, typer.Option(min=0, help="Override GPUs per worker; generators require at least one.")] = None,
    cpus: Annotated[int | None, typer.Option(min=1, help="Override CPUs per worker for every selected tool.")] = None,
    memory_gb: Annotated[int | None, typer.Option(min=1, help="Override GiB per worker for every selected tool.")] = None,
    walltime: Annotated[str | None, typer.Option(help="Override worker walltime, HH:MM:SS.")] = None,
    non_interactive: Annotated[bool, typer.Option(help="Report missing selections instead of prompting.")] = False,
) -> None:
    """Create a target-scoped campaign with optional generator launch configurations."""
    try:
        settings, project_path = load_project(project, validate_installation=False)
        overrides = read_overrides(config)
        if interactive and (non_interactive or not can_prompt()):
            raise ValueError("--interactive requires an interactive terminal and cannot use --non-interactive.")
        if interactive:
            if target is None:
                targets = sorted(path.stem for path in (settings.project_dir / "targets").glob("*.yaml"))
                if not targets:
                    raise ValueError("No targets registered. Use bindocracy target-add NAME --directory DIRECTORY.")
                typer.echo("Registered targets: " + ", ".join(targets))
                target = typer.prompt("Target", default=targets[0] if len(targets) == 1 else None)
            if tools is None:
                generators = tuple(tool for tool in settings.tools if tool in generator_tools())
                typer.echo("Configured generators: " + (", ".join(generators) or "none"))
                tools = typer.prompt("Generators (comma-separated)", default=",".join(generators))
            if tools and binder_length is None:
                binder_length = typer.prompt("Binder length (residues)", type=int)
        selected = tuple(tool.strip() for tool in (tools or "").split(",") if tool.strip())
        missing = ["--target"] if target is None else []
        if selected and binder_length is None:
            missing.append("--binder-length")
        if missing:
            raise ValueError("Missing required selections: " + ", ".join(missing))
        selected_hotspots = None if hotspots is None else tuple(
            value.strip() for value in hotspots.split(",") if value.strip()
        )
        site_values = yaml.safe_load(site.read_text()) if site is not None else None
        if site_values is not None and not isinstance(site_values, dict):
            raise ValueError("The site override YAML must be a mapping.")
        resource_values = {key: value for key, value in {
            "gpus": gpus, "cpus": cpus, "memory_gb": memory_gb, "walltime": walltime,
        }.items() if value is not None}
        result = create_campaign(
            settings, project_path, directory, target, selected, binder_length,
            overrides=overrides, account=account, partition=partition,
            site_override=site_values, resource_override=resource_values, hotspots=selected_hotspots,
        )
    except (OSError, ValueError, KeyError, yaml.YAMLError) as error:
        fail(error, code="campaign_init_error")
    report = result["readiness"]
    lines = [
        human_style(f"Campaign created: {result['directory']}", fg=typer.colors.GREEN, bold=True),
        f"Target: {target}; generators: {', '.join(selected) or 'none (empty campaign)'}",
        "Target and project defaults: campaign.yaml. Launch settings: launches/<config>/config.yaml.",
        "Native model inputs are regenerated from the campaign target and launch binder_length.",
        "Existing generator launches retain campaign defaults. Nothing submitted.",
        f"Static readiness: {report['static_status']}. Scheduler/GPU execution: not tested.",
    ]
    for run in report["runs"]:
        lines.append(f"  {run['name']}: {run['status']}")
        lines.extend(f"    {item['message']}" for item in run["checks"] if item["status"] != "ready")
    lines.extend(f"  {item['message']}" for item in report["checks"] if item["status"] != "ready")
    lines.extend(f"Note: {warning}" for warning in result["warnings"])
    lines.extend([
        "", "Review your configuration and resources before launch:",
        f"  cd {shlex.quote(str(result['directory']))}",
        *(["  bindocracy launch-check " + shlex.quote(selected[0]), "  bindocracy run"]
          if selected else ["  bindocracy launch-add NAME --tool TOOL --binder-length N"]),
        "Automated launch: launch-plan CONFIG, then launch-submit RUN with a reviewed --approve digest.",
    ])
    emit(result, text="\n".join(lines))


def scorer_add_command(
    name: Annotated[str, typer.Argument(help="Unique project scorer name.")],
    project: ProjectOption = None,
    preset: Annotated[str | None, typer.Option(help="Explicit protocol preset: " + ", ".join(PRESETS))] = None,
    config: Annotated[Path | None, typer.Option(help="Explicit evaluator model YAML instead of a built-in preset.")] = None,
    account: Annotated[str | None, typer.Option(help="Worker Slurm account override.")] = None,
    partition: Annotated[str | None, typer.Option(help="Worker Slurm partition override.")] = None,
    gpus: Annotated[int | None, typer.Option(min=0)] = None,
    cpus: Annotated[int | None, typer.Option(min=1)] = None,
    memory_gb: Annotated[int | None, typer.Option(min=1)] = None,
    walltime: Annotated[str | None, typer.Option()] = None,
    condition: Annotated[
        list[str] | None, typer.Option(help="Mosaic fold condition: complex or monomer; repeat for both."),
    ] = None,
    custom_loss: Annotated[
        bool, typer.Option(help="Create an editable Mosaic objective.py; reuses the complex prediction."),
    ] = False,
    term: Annotated[
        list[str] | None, typer.Option(help="Weighted objective ALIAS=WEIGHT; repeat for each input."),
    ] = None,
) -> None:
    """Add an editable scoring protocol; no installation, inference or submission."""
    resources = {key: value for key, value in {
        "gpus": gpus, "cpus": cpus, "memory_gb": memory_gb, "walltime": walltime,
    }.items() if value is not None}
    try:
        result = add_scorer(
            name, project=project, preset=preset, config=config, resource_override=resources,
            account=account, partition=partition, conditions=condition,
            custom_loss=custom_loss, terms=term,
        )
    except (OSError, ValueError, KeyError, yaml.YAMLError) as error:
        fail(error, code="scorer_add_error")
    chosen = preset or f"explicit protocol from {config}"
    issues = result["installation_issues"]
    emit(result, text="\n".join([
        f"Scorer {name}: {chosen}",
        f"Edit: {result['config']}",
        "Protocol:\n" + yaml.safe_dump(result["protocol"], sort_keys=False).rstrip(),
        "Worker resources:\n" + yaml.safe_dump(result["resources"], sort_keys=False).rstrip(),
        f"Slurm: {result['cluster']['account']} / {result['cluster']['default_partition']}",
        *(["Installation needed before planning:\n- " + "\n- ".join(issues)] if issues else []),
        f"Use in a campaign: bindocracy score-run r0002 --scorer {name} --author-only",
        *(["Bind every required_metrics alias in pipeline.yaml metric_inputs or the scorer config."]
          if preset == "weighted-objective" else []),
        *(["Sequence properties only: no pLM, folding model or GPU."]
          if preset == "sequence" else []),
        *(["CPU geometry over a saved complex; bind structures_from to a prediction stage/run."]
          if preset == "epitope" else []),
        *(["Edit objective.py and its declared metrics/parameters; this evaluates loss, not optimization."]
          if custom_loss else []),
        "Nothing submitted.",
    ]))


def register(root: typer.Typer) -> None:
    root.command("setup")(setup_command)
    root.command("tools")(tools_command)
    root.command("target-add")(target_add_command)
    root.command("new-campaign")(new_campaign)
    root.command("scorer-add")(scorer_add_command)
    add = typer.Typer(help="Add editable project configurations.")
    add.command("scorer")(scorer_add_command)
    root.add_typer(add, name="add")
