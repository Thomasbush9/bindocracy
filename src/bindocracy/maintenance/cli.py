"""Safe installation checks, campaign ingestion repair and cache previews."""
from pathlib import Path
from typing import Annotated

import typer

from bindocracy.cli_output import emit, fail

from .install import check_install
from .operations import clean, update_database


def _render(report: dict, title: str) -> str:
    lines = [title]
    if "checks" in report:
        lines.extend(f"  {check['name']}: {check['status']} — {check['message']}"
                     + (f"\n    Next: {check['next_step']}" if check.get("next_step") else "")
                     for check in report["checks"])
        lines.append(f"Scheduler: {report['scheduler']['message']}")
        config = report["configuration"]
        lines.append(f"Configuration: {config['status']}")
        if config["project"]:
            lines.append(f"  Project: {config['project']}")
        if config["campaign"]:
            lines.append(f"  Campaign: {config['campaign']['name']} — {config['campaign']['path']}")
        lines.extend(f"  {asset['setting']}: {asset.get('path', asset.get('value')) or 'not configured'}"
                     for asset in config["assets"])
        lines.extend(f"  Launch {launch['name']} [{launch['tool']}]: {launch['status']}"
                     for launch in config["launches"])
        lines.extend(f"  {error}" for error in config["errors"])
        lines.extend(f"  Next: {step}" for step in config["next_steps"])
        lines.extend([f"GPU: {report['gpu']['status']} — {report['gpu']['message']}",
                      f"  Next: {report['gpu']['next_step']}"])
    else:
        if "scope" in report:
            lines.extend(["PREVIEW — nothing deleted." if report["preview"] else "Confirmed cache cleanup.", report["scope"]])
        lines.append("; ".join(f"{key}: {value}" for key, value in report["counts"].items()))
        for row in report["runs"]:
            lines.append(f"  {row['campaign_directory']}/{row['run_id']}: {row['action']}"
                         + (f" ({row['outcome']})" if row.get("outcome") else ""))
            if row.get("error"):
                lines.append(f"    {row['error']}")
            for item in row.get("files", []):
                lines.append(f"    {item['path']} ({item['bytes']} bytes)")
        lines.extend(report["errors"])
    return "\n".join(lines)


def register(root: typer.Typer) -> None:
    """Register check-install, db-update and clean on the shared JSON-aware CLI."""
    @root.command("check-install")
    def check_install_command(
        directory: Annotated[Path | None, typer.Argument(help="Optional project/campaign directory or project YAML; defaults to the current directory.")] = None,
        probe_site: Annotated[bool, typer.Option("--probe-site", help="Bounded, read-only Slurm queue/accounting probe; never submit.")] = False,
    ) -> None:
        """Check Python, installed assets, Slurm and runtime availability; never claim GPU qualification."""
        try:
            report = check_install(directory, probe_site=probe_site)
        except (OSError, ValueError, RuntimeError, KeyError) as error:
            fail(error)
        emit(report, text=_render(report, "Installation readiness"))
        if report["status"] != "ready":
            raise typer.Exit(1)

    @root.command("db-update")
    def db_update_command(
        directory: Annotated[Path, typer.Argument(help="Campaign or registered project directory.")] = Path("."),
    ) -> None:
        """Re-collect finished immutable runs into the existing locked campaign database, idempotently."""
        try:
            report = update_database(directory)
        except (OSError, ValueError, RuntimeError) as error:
            fail(error)
        emit(report, text=_render(report, "Campaign database update"))
        if report["status"] != "ready":
            raise typer.Exit(1)

    @root.command("clean")
    def clean_command(
        directory: Annotated[Path, typer.Argument(help="Campaign or registered project directory.")] = Path("."),
        apply: Annotated[bool, typer.Option("--apply", help="Delete only listed disposable cache files; also requires --yes.")] = False,
        yes: Annotated[bool, typer.Option("--yes", help="Explicitly confirm deletion with --apply. Omit both flags to preview.")] = False,
    ) -> None:
        """Preview only Snakemake stat-cache cleanup; never remove scientific data or resume evidence."""
        try:
            report = clean(directory, apply=apply, yes=yes)
        except (OSError, ValueError, RuntimeError) as error:
            fail(error)
        emit(report, text=_render(report, "Execution cache cleanup"))
        if report["status"] != "ready":
            raise typer.Exit(1)
