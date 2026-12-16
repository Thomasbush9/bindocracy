"""CLI adapter for the read-only campaign readiness report."""

from pathlib import Path
from typing import Annotated

import typer

from bindocracy.campaign.check import check_campaign
from bindocracy.cli_output import emit, fail, human_style


def _summary(report: dict) -> str:
    lines = [
        human_style("Campaign readiness", bold=True),
        f"Static inputs/resources: {report['static_status']}",
        f"Scheduler visibility: {report['scheduler_status']}",
    ]
    for run in report["runs"]:
        lines.append(f"  {run['name']}: {run['status']}")
        lines.extend(
            f"    {check['message']}" for check in run["checks"] if check["status"] != "ready"
        )
    lines.extend(
        f"  {check['message']}"
        for check in [*report["checks"], *report["scheduler_checks"]]
        if check["status"] != "ready"
    )
    lines.extend(["", report["scope"], "Nothing submitted."])
    return "\n".join(lines)


def register(app: typer.Typer) -> None:
    @app.command("check")
    def check(
        index: Annotated[
            Path, typer.Argument(help="Workflow index YAML; paths use the current directory.")
        ],
        site: Annotated[
            Path | None, typer.Option("--site", help="Controller and campaign budget policy.")
        ] = None,
        probe_site: Annotated[
            bool, typer.Option("--probe-site", help="Bounded, read-only Slurm queries.")
        ] = False,
    ) -> None:
        """Check every run without planning, reserving directories or submitting jobs."""
        try:
            report = check_campaign(index, site, probe_site=probe_site)
        except (ValueError, RuntimeError, OSError) as error:
            fail(error)
        emit(report, text=_summary(report))
        if report["status"] != "ready":
            raise typer.Exit(1)
