"""Interactive launch from an authored campaign directory on a Slurm submit host."""

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Annotated

import typer

from bindocracy.campaign import control
from bindocracy.campaign.models import Site
from bindocracy.campaign.plan import load_plan
from bindocracy.campaign.plan_cli import workload_summary
from bindocracy.campaign.qualify import qualify
from bindocracy.cli_output import can_prompt, fail
from bindocracy.config.load import load_yaml


def _compute(work: Path, site: Site, *args: str, quiet: bool = False) -> None:
    controller = site.controller
    if os.environ.get("SLURM_JOB_ID"):
        raise ValueError("Run bindocracy run from the login shell, outside an existing Slurm allocation.")
    if controller.gpus:
        raise ValueError("Interactive setup requires a CPU controller partition in site.yaml. "
                         "Use campaign plan/submit for a GPU controller.")
    cli = Path(sys.executable).absolute().with_name("bindocracy")
    # The controller's account and partition, never the worker's GPU/QoS settings.
    subprocess.run([
        "srun", "--nodes=1", "--ntasks=1", "--cpus-per-task=1", "--mem=2G", "--time=00:05:00",
        f"--account={controller.account}", f"--partition={controller.partition}",
        *([f"--constraint={controller.constraint}"] if controller.constraint else []),
        str(cli), *args,
    ], cwd=work, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL if quiet else None, check=True)


def _published_plan(path: Path, latency_wait: int) -> dict:
    # The submit host may have cached ENOENT before the compute node's atomic
    # rename. Wait only for visibility, never repeat planning or submission.
    deadline = time.monotonic() + latency_wait
    while not path.is_file():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ValueError(f"Planning exited successfully, but {path} is not visible here. "
                             "Check that this directory is shared with the compute nodes.")
        time.sleep(min(1, remaining))
    return load_plan(path)


def _starter(work: Path, plan: dict) -> bool:
    return ((work / "expected.json").is_file() and plan["database"] == str(work / "campaign.duckdb")
            and plan["run_root"] == str(work / "runs")
            and [(r["name"], r["tool"]) for r in plan["runs"]] == [("count-lf", "function")])


def _verify(work: Path, plan: dict) -> None:
    typer.echo("Checking the stored result on a compute node…")
    _compute(work, Site.model_validate(plan["site"]), "experiment", "verify", str(work))


def run_command(
    directory: Annotated[Path, typer.Argument(help="Campaign directory (default: here).")] = Path("."),
    timeout: Annotated[int, typer.Option(min=1, max=1800, help="Starter qualification deadline in seconds.")] = 600,
) -> None:
    """Plan on Slurm, show the resource request, and ask before submitting. Verify the CPU starter."""
    if not can_prompt():
        fail("run needs an interactive terminal. For automation use campaign plan and campaign submit "
             "with an explicitly reviewed digest.")
    work = directory.resolve()
    plan_path = work / "plan" / "plan.json"
    try:
        if plan_path.exists():
            # Historical status works after upgrades and never launches a job. A fresh
            # approval still requires build_plan's authored-config and installation checks.
            view = control.status(plan_path)
            if view["attempts"]:
                typer.echo(f"Already launched: {view['state']}. No new campaign job submitted.")
                if view["state"] == "completed":
                    plan = load_plan(plan_path, verify=False)
                    if _starter(work, plan):
                        _verify(work, plan)
                elif view["state"] != "active":
                    fail(f"Inspect the previous attempt with bindocracy campaign status {plan_path}")
                return
        if not (work / "index.yaml").is_file() or not (work / "site.yaml").is_file():
            raise ValueError("This advanced launcher needs index.yaml and site.yaml. "
                             "For target-scoped campaigns use bindocracy run; "
                             "create one with bindocracy new-campaign.")
        site = load_yaml(work / "site.yaml", Site)
        typer.echo(f"Planning on {site.controller.account}/{site.controller.partition} "
                   "(1 CPU, 2 GiB, 5 min; no campaign job submitted yet)…")
        _compute(work, site, "campaign", "plan", "index.yaml", "--site", "site.yaml", "--output-dir", "plan", quiet=True)
        plan = _published_plan(plan_path, site.latency_wait)
        typer.echo(workload_summary(plan))
        starter = _starter(work, plan)
        if not typer.confirm("Submit this plan?", default=False):
            typer.echo("Not submitted. Run bindocracy campaign run again to review the plan.")
            return
        if starter:
            typer.echo("Submitting the CPU starter and waiting for Slurm accounting…")
            report = qualify(plan_path, plan["digest"], timeout=timeout)
            if report["outcome"] != "passed":
                raise ValueError(f"Qualification {report['outcome']}: {report['reason']}. "
                                 f"See {report['report_path']}")
            _verify(work, plan)
            typer.echo("Starter passed: Slurm completion and the stored result were verified.")
        else:
            view = control.submit(plan_path, plan["digest"])
            typer.echo(f"Campaign state: {view['state']}. Run bindocracy campaign run again to check status.")
    except subprocess.CalledProcessError as exc:
        fail(f"Compute step failed (exit {exc.returncode}); inspect the validation or Slurm "
             "diagnostic above. This does not necessarily indicate a partition/account error.")
    except (OSError, ValueError, RuntimeError) as exc:
        fail(exc)
