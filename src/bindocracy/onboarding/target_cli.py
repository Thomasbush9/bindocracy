"""Public target creation with shared YAML and terminal configuration."""
from __future__ import annotations

import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Annotated

import typer
import yaml

from bindocracy.cli_output import emit, fail
from bindocracy.onboarding.model_inventory import scorer_models
from bindocracy.onboarding.project import Project, _model_paths, _read_yaml, load_project
from bindocracy.onboarding.target_creation import (
    TargetCreationConfig,
    create_target,
    target_sequence,
    validate_target_name,
)
from bindocracy.onboarding.targets import _manifest, add_target, load_target
from bindocracy.onboarding.templates import merge
from bindocracy.provisioning import events
from bindocracy.tools.scorer.config import HAS_SAMPLER

_UNKNOWN_GRACE_SECONDS = 60


def _sequence_input(data: dict) -> None:
    typer.echo("Paste a protein sequence or single-record FASTA; finish with a blank line. "
               "Or enter a FASTA file path.")
    value = typer.prompt("Protein sequence / FASTA")
    # Interpret paths by syntax, never by stat-ing arbitrary pasted protein text.
    path_input = not value.lstrip().startswith(">") and (
        "/" in value or "\\" in value or value.startswith("~")
        or value.lower().endswith((".fa", ".faa", ".fasta", ".fas", ".fna"))
    )
    if path_input:
        data["fasta"] = str(Path(value.strip()).expanduser().resolve())
        return
    lines = [value]
    while line := typer.prompt("More sequence/FASTA (Enter to finish)",
                               default="", show_default=False):
        lines.append(line)
    data["sequence"] = "\n".join(lines)


def _installed_predictor(model: dict, available: dict) -> dict:
    name = model.get("name")
    if name not in available:
        choices = ", ".join(available) or "none"
        raise ValueError(f"Predictor {name!r} has no complete installed weights in this configuration. "
                         f"Installed predictors: {choices}. See bindocracy tools list.")
    return available[name]


def _prompt(data: dict, available: dict, resource_defaults: dict) -> None:
    if not data.get("sequence") and not data.get("fasta"):
        _sequence_input(data)
    model = data.setdefault("predictor", {})
    if not model.get("name"):
        if not available:
            raise ValueError("No installed scorer weights in this configuration. See bindocracy tools list.")
        typer.echo("Installed predictors: " + ", ".join(available))
        model["name"] = typer.prompt("Predictor", default=next(iter(available)) if len(available) == 1 else None)
    installed = _installed_predictor(model, available)
    for field, label, default in (("recycling_steps", "Recycling steps (trunk passes)", 3),
                                   ("seed", "Prediction seed", 42)):
        if field not in model:
            model[field] = typer.prompt(label, default=default, type=int)
    if HAS_SAMPLER[model["name"]] and "sampling_steps" not in model:
        model["sampling_steps"] = typer.prompt("Diffusion sampling steps", type=int)
    if model["name"] == "protenix" and not model.get("variant"):
        variants = installed["variants"]
        model["variant"] = typer.prompt("Installed Protenix variant (" + "/".join(variants) + ")",
                                       default=variants[0] if len(variants) == 1 else None)
    model.setdefault("num_samples", 1)
    model.setdefault("use_target_msa", installed["accepts_target_msa"])
    if not model["use_target_msa"]:
        typer.echo("The MSA will be generated and saved for analysis, but not passed to this predictor.")
    resources = data.setdefault("resources", {})
    resources.setdefault("gpus", 1)
    for field, label in (("cpus", "Prediction CPUs"), ("memory_gb", "Prediction RAM (GiB)")):
        if field not in resources:
            resources[field] = typer.prompt(label, default=resource_defaults.get(field), type=int)
    if "walltime" not in resources:
        resources["walltime"] = typer.prompt("Prediction walltime (HH:MM:SS)",
                                             default=resource_defaults.get("walltime"))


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
    sequence: Annotated[str | None, typer.Option(help="Protein sequence or single-record FASTA text.")] = None,
    fasta: Annotated[Path | None, typer.Option(help="Single-record protein FASTA.")] = None,
    config: Annotated[Path | None, typer.Option(help="Target creation YAML; relative paths resolve beside it.")] = None,
    output: Annotated[Path | None, typer.Option("--output", "--output-dir", help="Published target directory; defaults to NAME.")] = None,
    predictor: Annotated[str | None, typer.Option(help="Installed scorer backend; scientific settings come from YAML or prompts.")] = None,
    project: Annotated[Path | None, typer.Option(help="Installation configuration; otherwise persistent user environment.")] = None,
    interactive: Annotated[bool, typer.Option("--interactive", "--tui", help="Terminal prompts for sequence, installed predictor and resource settings.")] = False,
    configure: Annotated[bool, typer.Option("--configure", help="Write NAME.creation.yaml beside the target for editing; do not submit jobs.")] = False,
    wait: Annotated[bool, typer.Option("--wait", help="Wait for MSA and prediction; otherwise advance once and rerun to collect.")] = False,
) -> None:
    """Search a real MSA, predict a monomer, and publish matching target inputs.

    Repeating the same request attaches to its durable receipt, never resubmits
    failed or uncertain work. No model/database acquisition is performed.
    """
    try:
        validate_target_name(name)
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
        destination = Path(data["output"]).expanduser().absolute()
        work = destination.parent / f".{destination.name}.creation"
        receipt = work / "creation.json"
        replay = (
            not configure and not work.is_symlink() and not receipt.is_symlink()
            and receipt.is_file() and work.stat().st_uid == os.getuid()
            and receipt.stat().st_uid == os.getuid()
        )
        if replay:
            # Resume frozen science, including values originally entered at
            # prompts. Explicit options still win; create_target checks the
            # full request identity under its lock before doing any work.
            frozen = json.loads(receipt.read_text())
            data = merge(frozen["request"]["config"], data)
        # A complete standalone document needs no unrelated project or site.
        installation = None
        inherited = set()
        if project is not None or any(field not in data for field in ("runtime", "msa", "cluster")):
            installation, _ = load_project(project, validate_installation=False)
            if "runtime" not in data:
                runtime = installation.tools.get("scorer", {}).get("runtime")
                if runtime is None:
                    raise ValueError("No installed scorer runtime; link/install scorer with bindocracy tools, or supply runtime in YAML")
                data["runtime"] = runtime
                inherited.add("runtime")
            if "msa" not in data:
                if installation.msa is None:
                    raise ValueError("Missing MSA settings: configure an existing ColabFold container, GPU-prepared database and cache with msa-setup, or supply msa in YAML")
                data["msa"] = installation.msa.model_dump(mode="json")
                inherited.add("msa")
            if "cluster" not in data:
                if installation.cluster is None:
                    raise ValueError("Missing scheduler settings: configure them with bindocracy tools --tui")
                data["cluster"] = installation.cluster.model_dump(mode="json")
                inherited.add("cluster")
        available = {} if replay else {row["name"]: row for row in scorer_models(data["runtime"])}
        prompts = interactive or (config is None and sys.stdin.isatty())
        if prompts and not replay:
            defaults = installation.resources.model_dump(mode="json") if installation is not None else {}
            _prompt(data, available, defaults)
        if "predictor" not in data:
            raise ValueError("Missing predictor settings: supply predictor in YAML or use --interactive")
        if "resources" not in data:
            raise ValueError("Missing prediction resources: supply resources in YAML or use --interactive")
        settings = TargetCreationConfig.model_validate(data)
        normalized = target_sequence(settings)  # Validate before allocation or state writes.
        if not replay:
            installed = _installed_predictor(data["predictor"], available)
            if settings.predictor.name == "protenix" and settings.predictor.variant not in installed["variants"]:
                raise ValueError("Installed Protenix variants: " + ", ".join(installed["variants"]))
        if installation is not None:
            _registered(installation, name, settings.output)
        if configure:
            destination = settings.output.with_name(settings.output.name + ".creation.yaml")
            document = settings.model_dump(mode="json", exclude_none=True, exclude=inherited)
            if settings.fasta is None:
                document["sequence"] = normalized
            destination.parent.mkdir(parents=True, exist_ok=True)
            try:
                with destination.open("x") as stream:
                    yaml.safe_dump(document, stream, sort_keys=False)
            except FileExistsError:
                raise ValueError(f"Target configuration already exists: {destination}. "
                                 "Edit it and run create-target with --config.") from None
            emit({"name": name, "state": "configured", "config": str(destination)},
                 text=f"Target configuration: {destination}\n"
                      "Edit predictor.recycling_steps and other settings before running.\n"
                      "No jobs submitted.")
            return
        unknown_since = None
        while True:
            result = create_target(name, settings)
            events.emit("step", step=f"{result.get('stage') or ''} {result['state']}".strip())
            if result.get("job_id"):
                events.emit("slurm", job=result["job_id"], state=result["state"])
            if not wait:
                break
            if result["state"] == "unknown":
                now = time.monotonic()
                if unknown_since is None:
                    unknown_since = now
                    typer.echo(
                        f"Scheduler status unconfirmed; waiting up to {_UNKNOWN_GRACE_SECONDS} seconds "
                        "for visibility to recover. No job will be resubmitted.",
                        err=True,
                    )
                elif now - unknown_since >= _UNKNOWN_GRACE_SECONDS:
                    break
            elif result["state"] in {"running", "submitting", "prepared"}:
                unknown_since = None
            else:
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
         (f"\nImport for campaigns: {result['import_hint']}" if result.get("import_hint") else "") +
         ("\nRerun the same command to resume tracking; no job will be resubmitted."
          if result["state"] == "unknown" else ""))
    if result["state"] in {"failed", "unknown"}:
        raise typer.Exit(1)


def register(root: typer.Typer) -> None:
    root.command("create-target")(create_target_command)
