"""User or project configuration and explicit, reusable target MSA preparation."""
from __future__ import annotations

import fcntl
import os
import tempfile
import time
from pathlib import Path
from typing import Annotated

import typer
import yaml

from bindocracy.cli_output import _MACHINE, emit, fail, human_style
from bindocracy.config.models import ClusterConfig, ResourceConfig
from bindocracy.onboarding.environment import initialize, user_config_path
from bindocracy.onboarding.project import load_project, setup
from bindocracy.onboarding.targets import _manifest, load_target
from bindocracy.runs.msa import (
    MsaConfig,
    _plan_digest,
    _sync_directory,
    advance_target_msa,
    plan_target_msa,
    validate_msa_installation,
)

ProjectOption = Annotated[Path | None, typer.Option(help="Project directory or bindocracy.yaml; otherwise find from here.")]


def msa_setup(
    project: ProjectOption = None,
    container: Annotated[Path | None, typer.Option(help="Existing ColabFold/GPU MMseqs2 SIF. No image build or download.")] = None,
    database: Annotated[Path | None, typer.Option(help="Existing GPU-prepared ColabFold database directory; never downloaded.")] = None,
    cache: Annotated[Path | None, typer.Option(help="Existing alignment-cache directory; writable for new searches, not model weights.")] = None,
    runtime: Annotated[str | None, typer.Option(help="auto, singularity or apptainer.")] = None,
    uniref_db: Annotated[str | None, typer.Option(help="UniRef database prefix inside --database.")] = None,
    environment_db: Annotated[str | None, typer.Option(help="Environmental database prefix inside --database.")] = None,
    use_env: Annotated[bool | None, typer.Option("--use-env/--no-use-env", help="Also search environmental sequences (default yes).")] = None,
    cpus: Annotated[int | None, typer.Option(min=1)] = None,
    memory_gb: Annotated[int | None, typer.Option(min=1)] = None,
    walltime: Annotated[str | None, typer.Option()] = None,
) -> None:
    """Link existing MSA assets and save reusable defaults; no jobs submitted."""
    try:
        settings, path = load_project(project, validate_installation=False)
        data = settings.msa.model_dump(mode="json") if settings.msa is not None else {}
        for name, value in (("container", container), ("database", database), ("cache", cache)):
            if value is not None:
                data[name] = str(value.expanduser().resolve())
        for name, value in (("runtime", runtime), ("uniref_db", uniref_db),
                            ("environment_db", environment_db), ("use_env", use_env)):
            if value is not None:
                data[name] = value
        resources = data.get("resources", MsaConfig.model_fields["resources"].default.model_dump(mode="json"))
        data["resources"] = {**resources, **{name: value for name, value in (
            ("cpus", cpus), ("memory_gb", memory_gb), ("walltime", walltime)) if value is not None}}
        config = MsaConfig.model_validate(data)
        validate_msa_installation(config)
        overrides = {"msa": config.model_dump(mode="json")}
        if path.resolve() == user_config_path().resolve():
            initialize(config=path, overrides=overrides)
        else:
            from bindocracy.provisioning.install import _lock

            with _lock(path.parent, ".tools-install.lock", wait=True):
                setup(config=path, overrides=overrides)
    except (OSError, ValueError, yaml.YAMLError) as error:
        fail(error, code="msa_setup_error")
    emit({"project": path, "msa": config, "jobs_submitted": False}, text=(
        human_style("MSA preparation configured", fg=typer.colors.GREEN, bold=True)
        + f"\nContainer: {config.container}\nDatabase (read-only): {config.database}"
        + f"\nAlignment cache: {config.cache}\nResources: 1 GPU, {config.resources.cpus} CPUs, "
          f"{config.resources.memory_gb} GiB, {config.resources.walltime}"
        + "\nExisting files checked; runtime/GPU execution not yet qualified. Nothing downloaded."
        + "\nNext: bindocracy target-msa TARGET --dry-run\n      bindocracy target-msa TARGET"
    ))


def _registered_bytes(original: bytes, output: str) -> bytes:
    data = yaml.safe_load(original)
    if data.get("msa") == output:
        return original
    data["msa"] = output
    return yaml.safe_dump(data, sort_keys=False).encode()


def _register_alignment(manifest: Path, original: bytes, output: str) -> None:
    expected = _registered_bytes(original, output)
    current = manifest.read_bytes()
    if manifest.is_symlink() or current not in (original, expected):
        raise ValueError("Target registration changed during MSA preparation; alignment retained but registration not overwritten")
    if current == expected:
        return  # Also covers a crash after replacement but before action acknowledgement.
    with tempfile.NamedTemporaryFile(mode="wb", dir=manifest.parent, prefix=".target-msa-", delete=False) as stream:
        staged = Path(stream.name)
        try:
            stream.write(expected)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(staged, manifest)
            _sync_directory(manifest.parent)
        finally:
            staged.unlink(missing_ok=True)


def prepare_project_msa(
    name: str, *, project: Path | None = None, output: Path | None = None,
    cpus: int | None = None, memory_gb: int | None = None, walltime: str | None = None,
    account: str | None = None, partition: str | None = None,
) -> dict:
    """Prepare and price a registered-target request without scheduling or writes."""
    settings, _ = load_project(project, validate_installation=False)
    if settings.msa is None:
        raise ValueError("MSA preparation is not configured; run bindocracy msa-setup --container IMAGE --database DB --cache CACHE")
    resources = ResourceConfig.model_validate({**settings.msa.resources.model_dump(), **{
        key: value for key, value in (("cpus", cpus), ("memory_gb", memory_gb), ("walltime", walltime))
        if value is not None}})
    config = settings.msa.model_copy(update={"resources": resources})
    if settings.cluster is None and (account is None or partition is None):
        raise ValueError("Configure cluster in your user settings or supply --account and --partition before preparing an MSA search")
    cluster = ClusterConfig.model_validate({
        **(settings.cluster.model_dump() if settings.cluster is not None else {"executor": "slurm"}),
        **{key: value for key, value in (("account", account), ("default_partition", partition)) if value is not None},
    })
    manifest = _manifest(settings, name)
    original = manifest.read_bytes()
    if manifest.is_symlink():
        raise ValueError("Target registration cannot be a symlink")
    target = load_target(settings, name)
    if manifest.read_bytes() != original:
        raise ValueError("Target registration changed during request preparation")
    destination = output.expanduser().absolute() if output is not None else target.msa or manifest.parent / name / "target.a3m"
    plan = plan_target_msa(target, config=config, cluster=cluster, output=destination)
    plan["registration"] = {"manifest": str(manifest), "original": original.decode(), "name": name}
    plan["identity"] = _plan_digest(plan)
    return plan


def advance_project_msa(plan: dict) -> dict:
    """Advance a reserved request; register exactly once after validated success."""
    if plan.get("identity") != _plan_digest(plan):
        raise ValueError("Frozen MSA plan changed; prepare and reserve a new request")
    registration = plan["registration"]
    manifest = Path(registration["manifest"])
    original = registration["original"].encode()
    # Check registration before any first submission. Later changes are checked
    # at registration too, without keeping a manifest lock across the allocation.
    namespace = Path(plan["config"]["cache"]) / "bindocracy-msa-v1"
    if not (namespace / f".{plan['cache_key']}-attempt").exists():
        current = manifest.read_bytes()
        if manifest.is_symlink() or current not in (original, _registered_bytes(original, plan["output"])):
            raise ValueError("Target registration changed during MSA preparation; registration not overwritten")
    outcome = advance_target_msa(plan)
    result = outcome["result"]
    result.update(target=registration["name"], registered=False,
                  resources=plan["resources"], cluster=plan["cluster"])
    if outcome["state"] == "completed":
        with manifest.with_suffix(".yaml.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                outcome["state"] = "running"
                result.update(status="running", waiting="another process is registering this target")
                return outcome
            _register_alignment(manifest, original, result["output"])
        result["registered"] = True
    return outcome


def target_msa(
    name: Annotated[str, typer.Argument(help="Registered target name; no generator or scorer is launched.")],
    project: ProjectOption = None,
    output: Annotated[Path | None, typer.Option(help="New A3M destination; existing files are never replaced.")] = None,
    dry_run: Annotated[bool, typer.Option(help="Validate inputs and inspect reuse; no files changed or jobs submitted.")] = False,
    cpus: Annotated[int | None, typer.Option(min=1)] = None,
    memory_gb: Annotated[int | None, typer.Option(min=1)] = None,
    walltime: Annotated[str | None, typer.Option()] = None,
    account: Annotated[str | None, typer.Option(help="Override saved GPU worker account for this preparation.")] = None,
    partition: Annotated[str | None, typer.Option(help="Override saved GPU worker partition for this preparation.")] = None,
) -> None:
    """Generate or reuse one target A3M, then register it for future campaigns.

    Waits for an uncached Slurm search. Database and cache must already be linked
    using msa-setup or setup --config. Existing campaigns and runs are unchanged.
    """
    try:
        plan = prepare_project_msa(name, project=project, output=output, cpus=cpus,
                                   memory_gb=memory_gb, walltime=walltime, account=account, partition=partition)
        resources, cluster = plan["resources"], plan["cluster"]
        if not dry_run and not _MACHINE.get():
            typer.echo(human_style(f"Preparing MSA only: {name}", bold=True))
            typer.echo(f"Uncached search: {cluster['account']}/{cluster['default_partition']}; 1 GPU, "
                       f"{resources['cpus']} CPUs, {resources['memory_gb']} GiB, {resources['walltime']}.\n"
                       "Matching alignments are reused. Waiting for completion if a search is needed…")
        if dry_run:
            result = {**plan["preview"], "target": name, "registered": False,
                      "resources": resources, "cluster": cluster}
        else:
            while True:
                outcome = advance_project_msa(plan)
                if outcome["state"] == "completed":
                    result = outcome["result"]
                    break
                if outcome["state"] != "running":
                    raise ValueError(outcome["result"]["error"])
                time.sleep(1)
    except (OSError, ValueError, yaml.YAMLError) as error:
        fail(error, code="msa_preparation_error")
    lines = [human_style(f"MSA {result['status']}: {name}", fg=typer.colors.GREEN, bold=True),
             f"Alignment: {result['output']}"]
    if result.get("reuse"):
        lines.append(f"Reuse: {result['reuse']} — no new search")
    if result["sequences"] is not None:
        lines.append(f"Depth: {result['sequences']} records; {result['unique_sequences']} unique sequences")
        if result["unique_sequences"] <= 1:
            lines.append("Warning: query-only alignment; no homologs were found.")
    for key, label in (("job_id", "Search job"), ("log", "Log"), ("provenance", "Provenance")):
        if result.get(key):
            lines.append(f"{label}: {result[key]}")
    lines.append("No changes or jobs submitted." if dry_run else
                 "Registered for future campaigns. Existing campaigns, generators and scorers were not changed or launched.")
    emit(result, text="\n".join(lines))


def register(root: typer.Typer) -> None:
    root.command("msa-setup")(msa_setup)
    root.command("target-msa")(target_msa)
