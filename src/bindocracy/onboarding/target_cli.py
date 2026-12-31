"""Public target creation with shared YAML and terminal configuration."""
from __future__ import annotations

import copy
import sys
import time
from pathlib import Path
from typing import Annotated

import typer

from bindocracy.cli_output import emit, fail
from bindocracy.onboarding.project import Project, _model_paths, _read_yaml, load_project
from bindocracy.onboarding.target_creation import (
    TargetCreationConfig,
    create_target,
    target_sequence,
)
from bindocracy.onboarding.targets import _manifest, add_target, load_target
from bindocracy.tools.scorer.config import ACCEPTS_TARGET_MSA, DEPRECATED_MODELS, HAS_SAMPLER

_MODELS = tuple(name for name, accepts in ACCEPTS_TARGET_MSA.items() if accepts and name not in DEPRECATED_MODELS)


def _prompt(data: dict) -> None:
    if not data.get("sequence") and not data.get("fasta"):
        value = typer.prompt("Protein sequence or FASTA path")
        if set("".join(value.split()).upper()) - set("ACDEFGHIKLMNPQRSTVWY") and Path(value).expanduser().is_file():
            data["fasta"] = str(Path(value).expanduser().resolve())
        else:
            data["sequence"] = value
    model = data.setdefault("predictor", {})
    if not model.get("name"):
        typer.echo("Supported installed-scorer backends: " + ", ".join(_MODELS))
        model["name"] = typer.prompt("Predictor (its weights must already be installed)")
    if model["name"] not in _MODELS:
        raise ValueError("Select an MSA-capable predictor: " + ", ".join(_MODELS))
    for field, label, default in (("recycling_steps", "Trunk passes", 3), ("seed", "Prediction seed", 42)):
        if field not in model:
            model[field] = typer.prompt(label, default=default, type=int)
    if HAS_SAMPLER[model["name"]] and "sampling_steps" not in model:
        model["sampling_steps"] = typer.prompt("Diffusion sampling steps", type=int)
    if model["name"] == "protenix" and not model.get("variant"):
        model["variant"] = typer.prompt("Installed Protenix variant (mini/base)")
    model.setdefault("num_samples", 1)
    model.setdefault("use_target_msa", True)
    resources = data.setdefault("resources", {})
    resources.setdefault("gpus", 1)
    for field, label in (("cpus", "Prediction CPUs"), ("memory_gb", "Prediction RAM (GiB)")):
        if field not in resources:
            resources[field] = typer.prompt(label, type=int)
    if "walltime" not in resources:
        resources["walltime"] = typer.prompt("Prediction walltime (HH:MM:SS)")


def _registered(project: Project, name: str, destination: Path) -> bool:
    manifest = _manifest(project, name)
    if not manifest.exists():
        if manifest.is_symlink() or (manifest.parent / name).exists():
            raise ValueError(f"Target registry name {name!r} is already occupied")
        return False
    target = load_target(project, name)
    for field, suffix in (("sequence_fasta", "fasta"), ("msa", "a3m"),
                          ("structure_pdb", "pdb"), ("structure_cif", "cif")):
        expected = (destination / f"{name}.{suffix}").resolve()
        if getattr(target, field) != expected:
            raise ValueError(f"Registered target {name!r} refers to other inputs; choose a new name")
    return True


def create_target_command(
    name: Annotated[str, typer.Argument(help="Target name (safe slug).")],
    sequence: Annotated[str | None, typer.Option(help="Protein sequence, not a digest.")] = None,
    fasta: Annotated[Path | None, typer.Option(help="Single-record protein FASTA.")] = None,
    config: Annotated[Path | None, typer.Option(help="Target creation YAML; relative paths resolve beside it.")] = None,
    output: Annotated[Path | None, typer.Option("--output", "--output-dir", help="Published target directory; defaults to NAME.")] = None,
    predictor: Annotated[str | None, typer.Option(help="Installed scorer backend; scientific settings come from YAML or prompts.")] = None,
    project: Annotated[Path | None, typer.Option(help="Installation configuration; otherwise persistent user environment.")] = None,
    interactive: Annotated[bool, typer.Option("--interactive", "--tui", help="Terminal prompts for sequence, predictor and resource settings.")] = False,
    wait: Annotated[bool, typer.Option("--wait", help="Wait for MSA and prediction; otherwise advance once and rerun to collect.")] = False,
) -> None:
    """Search a real MSA, predict a monomer, and publish matching target inputs.

    Repeating the same request attaches to its durable receipt, never resubmits
    failed or uncertain work. No model/database acquisition is performed.
    """
    try:
        data = copy.deepcopy(_read_yaml(config)) if config is not None else {}
        base = config.expanduser().resolve().parent if config is not None else Path.cwd()
        _model_paths(TargetCreationConfig, data, base)
        if sequence is not None:
            data["sequence"] = sequence
        if fasta is not None:
            data["fasta"] = str(fasta.expanduser().resolve())
        if output is not None:
            data["output"] = str(output.expanduser().absolute())
        data.setdefault("output", str((Path.cwd() / name).absolute()))
        if predictor is not None:
            data.setdefault("predictor", {})["name"] = predictor
        # A complete standalone document needs no unrelated project or site.
        installation = None
        if project is not None or any(field not in data for field in ("runtime", "msa", "cluster")):
            installation, _ = load_project(project, validate_installation=False)
            if "runtime" not in data:
                runtime = installation.tools.get("scorer", {}).get("runtime")
                if runtime is None:
                    raise ValueError("No installed scorer runtime; link/install scorer with bindocracy tools, or supply runtime in YAML")
                data["runtime"] = runtime
            if "msa" not in data:
                if installation.msa is None:
                    raise ValueError("Missing MSA settings: configure an existing ColabFold container, GPU-prepared database and cache with msa-setup, or supply msa in YAML")
                data["msa"] = installation.msa.model_dump(mode="json")
            if "cluster" not in data:
                installation.require_execution()
                data["cluster"] = installation.cluster.model_dump(mode="json")
        prompts = interactive or sys.stdin.isatty()
        if prompts:
            _prompt(data)
        if "predictor" not in data:
            raise ValueError("Missing predictor settings: supply predictor in YAML or use --interactive")
        if "resources" not in data:
            raise ValueError("Missing prediction resources: supply resources in YAML or use --interactive")
        settings = TargetCreationConfig.model_validate(data)
        target_sequence(settings)  # Validate input before any allocation or state writes.
        if installation is not None:
            _registered(installation, name, settings.output)
        while True:
            result = create_target(name, settings)
            if not wait or result["state"] not in {"running", "submitting", "prepared"}:
                break
            time.sleep(2)
        if result["state"] == "completed":
            if installation is not None:
                if not _registered(installation, name, settings.output):
                    try:
                        add_target(installation, name, settings.output)
                    except FileExistsError:
                        if not _registered(installation, name, settings.output):
                            raise
                result["registered_target"] = name
            else:
                result["import_hint"] = f"bindocracy target-add {name} --directory {settings.output}"
    except (OSError, ValueError) as error:
        fail(error, code="target_creation_error")
    emit(result, text=f"Target {name}: {result['state']}\nReceipt: {result['receipt']}\nOutput: {result['output']}" +
         (f"\n{result['error']}" if result.get("error") else "") +
         (f"\nRegistered target: {name}" if result.get("registered_target") else "") +
         (f"\nImport for campaigns: {result['import_hint']}" if result.get("import_hint") else ""))
    if result["state"] in {"failed", "unknown"}:
        raise typer.Exit(1)


def register(root: typer.Typer) -> None:
    root.command("create-target")(create_target_command)
