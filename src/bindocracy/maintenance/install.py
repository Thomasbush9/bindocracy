"""Static installation diagnostics; never install, invoke callbacks or submit jobs."""
from __future__ import annotations

import os
import shutil
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement

from bindocracy import __version__
from bindocracy.campaign import control
from bindocracy.launches.authoring import find_campaign, load_campaign, load_launch
from bindocracy.onboarding.project import find_project, load_project, validate_tool_settings
from bindocracy.onboarding.templates import runtime_fields
from bindocracy.paths import IO_HELPER, SNAKEFILE
from bindocracy.runs.msa import validate_msa_installation


def check_install(directory: Path | None = None, *, probe_site: bool = False, scheduler=None) -> dict:
    """Describe Python/package, host executables, configuration and GPU separately."""
    checks = []

    def add(name, ready, message, next_step=None, **details):
        checks.append({"name": name, "status": "ready" if ready else "missing",
                       "message": message, "next_step": next_step if not ready else None, **details})

    add("python", sys.version_info >= (3, 12), f"Python {sys.version.split()[0]}: {sys.executable}",
        "Create a Python 3.12+ virtual environment and install the Bindocracy wheel.")
    try:
        distribution = metadata.distribution("bindocracy")
        add("package", True, f"Bindocracy {distribution.version}")
        for text in distribution.requires or ():
            requirement = Requirement(text)
            if requirement.marker is not None and not requirement.marker.evaluate({"extra": ""}):
                continue
            try:
                installed = metadata.version(requirement.name)
                ready = requirement.specifier.contains(installed, prereleases=True)
            except metadata.PackageNotFoundError:
                installed, ready = "not installed", False
            add(f"dependency:{requirement.name}", ready, f"{requirement.name}: {installed}; requires {requirement.specifier}",
                "Reinstall the Bindocracy wheel with its dependencies in this virtual environment.")
    except metadata.PackageNotFoundError:
        add("package", False, f"Importable source {__version__}, but installed package metadata is missing",
            "Install the Bindocracy wheel in this virtual environment.")
    for name, path in (("workflow", SNAKEFILE), ("driver_io", IO_HELPER)):
        add(name, path.is_file(), str(path), "Reinstall the complete Bindocracy wheel; packaged runtime assets are missing.")
    snakemake = Path(sys.executable).parent / "snakemake"
    add("snakemake", snakemake.is_file() and os.access(snakemake, os.X_OK), str(snakemake),
        "Install the wheel dependencies in this same virtual environment; Snakemake must be beside Python.")
    executables = {name: shutil.which(name) for name in ("sbatch", "squeue", "sacct", "scancel", "apptainer", "singularity")}
    for name in ("sbatch", "squeue", "sacct", "scancel"):
        add(f"slurm:{name}", executables[name] is not None, f"{name}: {executables[name] or 'not on PATH'}",
            "Use your cluster login/submit host and load its Slurm module, then rerun check-install.")
    add("container_runtime", bool(executables["apptainer"] or executables["singularity"]),
        f"Apptainer: {executables['apptainer'] or 'not on PATH'}; Singularity: {executables['singularity'] or 'not on PATH'}",
        "Load your site's Apptainer/Singularity module for container-backed tools; no GPU execution has been tested.")
    scheduler_check = {"status": "not_tested", "message": "Executable discovery only; use --probe-site for a read-only Slurm query."}
    if probe_site:
        try:
            (scheduler or control.Slurm(timeout=10)).snapshot(datetime.now(UTC).isoformat())
            scheduler_check = {"status": "ready", "message": "Read-only Slurm queue/accounting query succeeded; submission permissions and GPUs are not qualified."}
        except (OSError, RuntimeError, ValueError) as error:
            scheduler_check = {"status": "unavailable", "message": str(error),
                               "next_step": "Load Slurm on a submit host and check queue/accounting access with your cluster administrator."}
    configuration = _configuration(directory)
    package_checks = [c for c in checks if not c["name"].startswith("slurm:") and c["name"] != "container_runtime"]
    return {"schema_version": 1, "checks": checks, "executables": executables,
            "package_status": "ready" if all(c["status"] == "ready" for c in package_checks) else "attention",
            "status": "ready" if all(c["status"] == "ready" for c in checks)
                      and configuration["status"] != "attention" and scheduler_check["status"] != "unavailable" else "attention",
            "scheduler": scheduler_check, "configuration": configuration,
            "gpu": {"status": "not_qualified", "message": "No GPU computation, container launch, callback execution or scheduler submission was performed.",
                    "next_step": "After configuring a campaign and launch, review bindocracy launch-run --help and submit an explicitly approved small real run; inspect its status and scientific outputs."}}


def _configuration(directory: Path | None) -> dict:
    start = Path(directory).expanduser().absolute() if directory is not None else Path.cwd()
    report = {"status": "not_configured", "project": None, "campaign": None,
              "assets": [], "launches": [], "errors": [],
              "next_steps": ["Run bindocracy setup --help to configure installation paths and Slurm defaults."]}
    if not start.exists():
        report.update(status="attention", errors=[f"Configuration path does not exist: {start}"])
        return report
    base = start.parent if start.is_file() else start
    campaign_root = None
    if any((p / "campaign.yaml").exists() for p in (base, *base.parents)):
        try:
            campaign_root = find_campaign(base)
            campaign, campaign_root = load_campaign(campaign_root)
            report["campaign"] = {"name": campaign.name, "path": str(campaign_root / "campaign.yaml")}
            project_path = campaign.project_config
            for field in ("sequence_fasta", "structure_cif", "structure_pdb", "msa"):
                path = getattr(campaign.target, field)
                if path is not None:
                    good = path.is_file() and os.access(path, os.R_OK)
                    report["assets"].append({"setting": f"target.{field}", "path": str(path), "status": "ready" if good else "missing"})
                    if not good:
                        report["errors"].append(f"target.{field}: restore the readable target asset at {path}")
            launches = campaign_root / "launches"
            if launches.is_symlink():
                raise ValueError(f"Launch directory must not be a symlink: {launches}")
            if launches.exists():
                for path in sorted(launches.iterdir()):
                    try:
                        launch = load_launch(campaign_root, path.name)
                        problems = validate_tool_settings(launch.tool, launch.settings)
                        report["launches"].append({"name": path.name, "tool": launch.tool,
                                                   "status": "attention" if problems else "ready", "errors": problems})
                        report["errors"].extend(f"launch {path.name}: {problem}" for problem in problems)
                    except (OSError, ValueError, KeyError) as error:
                        report["errors"].append(f"launch {path.name}: {error}")
        except (OSError, ValueError, KeyError) as error:
            report["errors"].append(str(error))
            project_path = None
    else:
        project_path = next((p / "bindocracy.yaml" for p in (base, *base.parents)
                             if (p / "bindocracy.yaml").exists()), None)
        if start.is_file() and start.name != "bindocracy.yaml":
            project_path = start
    if project_path is not None:
        try:
            config = find_project(project_path)
            project, config = load_project(config, validate_installation=False)
            report["project"] = str(config)
            if project.msa is not None:
                try:
                    validate_msa_installation(project.msa)
                    report["msa"] = {"status": "ready", "runtime_tested": False}
                except (OSError, ValueError) as error:
                    report["msa"] = {"status": "attention", "runtime_tested": False}
                    report["errors"].append(str(error))
                for field in ("container", "database", "cache"):
                    report["assets"].append({"setting": f"msa.{field}", "value": str(getattr(project.msa, field)),
                                             "kind": "file" if field == "container" else "directory", "required": True})
            if not project.images_dir.is_dir():
                report["errors"].append(f"images_dir: create/configure a readable directory at {project.images_dir}")
            for tool, settings in project.tools.items():
                report["errors"].extend(validate_tool_settings(tool, settings))
                for field in runtime_fields(tool):
                    value = settings
                    for part in field.path.split("."):
                        value = value.get(part) if isinstance(value, dict) else None
                    report["assets"].append({"setting": f"tools.{tool}.{field.path}", "value": str(value) if value is not None else None,
                                             "kind": field.kind, "required": field.required})
        except (OSError, ValueError, KeyError) as error:
            report["errors"].append(str(error))
    if report["errors"]:
        report.update(status="attention", next_steps=["Edit the reported settings in bindocracy.yaml or the named launch's config.yaml; restore missing assets, then rerun check-install."])
    elif report["project"] is not None or report["campaign"] is not None:
        report.update(status="ready", next_steps=["Run bindocracy launch-check CONFIG from the campaign to validate scientific inputs before approval."])
    return report
