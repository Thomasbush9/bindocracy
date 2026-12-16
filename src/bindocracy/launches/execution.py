"""Validate editable launches, freeze executions and admit them to Slurm safely."""

from __future__ import annotations

import contextlib
import fcntl
import json
import re
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import yaml

from bindocracy.campaign import control
from bindocracy.campaign.models import Controller, Site
from bindocracy.campaign.plan import build_plan, load_plan
from bindocracy.config.load import sha256_file
from bindocracy.config.models import GeneralConfig, TargetConfig
from bindocracy.config.preflight import read_single_fasta
from bindocracy.launches.authoring import effective_target, load_campaign, load_launch
from bindocracy.launches.models import LaunchConfig
from bindocracy.onboarding.project import validate_tool_settings
from bindocracy.onboarding.templates import render_template
from bindocracy.runs.designset import build_design_set, write_design_set
from bindocracy.runs.inputs import TargetDigest
from bindocracy.runs.manifest import RunManifest
from bindocracy.runs.selection import select
from bindocracy.store.query import DesignQuery
from bindocracy.store.records import RunKind, canonical_json, sha256_text
from bindocracy.tools import load_configs, plugin_for

_RUN_ID = re.compile(r"r[0-9]{4,}")
_IDENTITY = ("campaign", "target", "tool", "config", "run_id", "stage", "parent_run_id")


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, bytes):
        path.write_bytes(value)
    elif isinstance(value, str):
        path.write_text(value)
    elif path.suffix == ".json":
        path.write_text(json.dumps(value, indent=2) + "\n")
    else:
        path.write_text(yaml.safe_dump(value, sort_keys=False))


@contextlib.contextmanager
def _locked(root: Path):
    directory = root / ".bindocracy"
    directory.mkdir(exist_ok=True)
    with (directory / "launch.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def _target_digest(campaign) -> str:
    files = {
        key: sha256_file(path)
        for key in ("sequence_fasta", "structure_cif", "structure_pdb", "msa")
        if (path := getattr(campaign.target, key)) is not None
    }
    return sha256_text(canonical_json({
        "target": campaign.target.model_dump(mode="json"), "files": files,
    }))


def _records(root: Path):
    for directory in sorted((root / "runs").glob("r*")):
        if _RUN_ID.fullmatch(directory.name) and (directory / "manifest.json").is_file():
            yield read_record(root, directory.name)


def read_record(directory: Path, run_id: str) -> dict:
    if not _RUN_ID.fullmatch(run_id):
        raise ValueError("Run IDs must look like r0001; use bindocracy status.")
    _, root = load_campaign(directory)
    run_dir = root / "runs" / run_id
    if run_dir.is_symlink():
        raise ValueError(f"Run directories must not be symlinks: {run_dir}")
    record = json.loads((run_dir / "manifest.json").read_text())
    expected = {
        "run_id": run_id,
        "plan": str(run_dir / "plan" / "plan.json"),
        "database": str(root / "campaign.duckdb"),
        "result_directory": str(run_dir / "results" / run_id),
        "campaign_config": str(run_dir / "inputs" / "campaign.yaml"),
        "launch_config": str(run_dir / "inputs" / "launch.yaml"),
    }
    if any(record.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Run {run_id} has inconsistent identity or artifact paths")
    return record


def _unchanged_target(campaign, root: Path, digest: str) -> None:
    for record in _records(root):
        if record.get("target_digest") != digest or record["campaign"] != campaign.name:
            raise ValueError(
                "The campaign target, epitope, source files or name changed after a run was "
                "prepared. Create a new campaign for a different scientific objective."
            )


def _verify_source(manifest: RunManifest) -> None:
    """Validate legacy inputs too: some generators did not fingerprint the target FASTA."""
    manifest.verify_inputs()
    if manifest.target is not None:
        target = TargetConfig.model_validate(manifest.config.general_config_json["target"])
        current = TargetDigest.of(target.name, read_single_fasta(target.sequence_fasta))
        if current != manifest.target:
            raise ValueError(
                f"Source run {manifest.name} target sequence no longer matches its frozen identity; "
                "restore the original input before preparing downstream work."
            )


def _source(root: Path, run_id: str | None) -> RunManifest:
    if run_id is None:
        raise ValueError("Scoring requires a source run: score-run RUN --scorer CONFIG.")
    record = read_record(root, run_id)
    if record["stage"] != "design":
        raise ValueError("The scoring source must be a design run, not another scoring run.")
    result = Path(record["result_directory"])
    if not (result / "generation.done").is_file() or not (result / "ingested.json").is_file():
        raise ValueError(f"Run {run_id} has not finished collection/ingestion; inspect bindocracy status.")
    manifest = RunManifest.read(result / "run.json")
    if manifest.name != run_id or manifest.tool != record["tool"]:
        raise ValueError(f"Source run {run_id} does not match its archived execution")
    _verify_source(manifest)
    return manifest


def _materialize(campaign, root: Path, launch, inputs: Path, source_run: str | None, *, validate: bool = True):
    inputs.mkdir(parents=True, exist_ok=True)
    source = _source(root, source_run) if launch.stage == "score" else None
    target = effective_target(
        campaign, launch,
        source_target=TargetConfig.model_validate(source.config.general_config_json["target"]) if source else None,
    )
    general = GeneralConfig(
        schema_version=1, campaign={"name": campaign.name},
        target=target, cluster=launch.cluster,
    )
    notes = ()
    if launch.stage == "design":
        if source_run is not None:
            raise ValueError("A design launch cannot be used as a scorer.")
        model, files, notes = render_template(
            launch.tool, target, launch.settings, inputs,
            launch.resources.model_dump(mode="json"), launch.binder_length,
        )
        for name, content in files.items():
            relative = Path(name)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Unsafe generated input path: {name}")
            _write(inputs / relative, content)
    else:
        problems = validate_tool_settings(launch.tool, launch.settings)
        if problems:
            raise ValueError("Scorer installation requires attention:\n- " + "\n- ".join(problems))
        database = root / "campaign.duckdb"
        query = DesignQuery(run_names=(source.name,))
        rows, query = select(database, query)
        if any(row.run_id != source.run_id for row in rows):
            raise ValueError(f"Source run name {source.name} is ambiguous in the campaign database.")
        _, design_set = write_design_set(
            build_design_set(rows, database=database, query=query), inputs / "selection",
        )
        model = {
            **launch.settings, "schema_version": 1, "tool": launch.tool,
            "name": f"{campaign.name}-{launch.tool}",
            "resources": launch.resources.model_dump(mode="json"),
            "design_set": str(design_set),
        }
        if "database" in plugin_for(launch.tool).config_type.model_fields:
            model["database"] = str(root / "campaign.duckdb")
    _write(inputs / "general.yaml", general.model_dump(mode="json", exclude_none=True))
    _write(inputs / "model.yaml", model)
    if not validate:
        return None, notes, target
    loaded = load_configs(inputs / "general.yaml", inputs / "model.yaml")
    tool_plan = plugin_for(launch.tool).tool_plan(loaded)
    expected = RunKind.GENERATE if launch.stage == "design" else RunKind.EVALUATE
    if tool_plan.kind != expected:
        raise ValueError(f"{launch.tool} plans {tool_plan.kind}, not the requested {launch.stage} stage")
    if tool_plan.jobs <= 0 or tool_plan.designs_per_task <= 0:
        raise ValueError("The launch must request positive task and candidate counts")
    if launch.resources.gpus + campaign.site.controller.gpus > campaign.site.max_total_gpus:
        raise ValueError("One worker exceeds the campaign GPU ceiling; adjust campaign.site.max_total_gpus.")
    return tool_plan, notes, target


def _execution_target_digest(campaign, root: Path, launch, source_run: str | None) -> str:
    if launch.stage == "score":
        # The base campaign stays immutable for new designs. Scoring an old run
        # does not reinterpret it through today's editable target or epitope.
        if source_run is None:
            raise ValueError("Scoring requires a source run: score-run RUN --scorer CONFIG.")
        return read_record(root, source_run)["target_digest"]
    return _target_digest(campaign)


def check_launch(directory: Path, name: str, *, source_run: str | None = None) -> dict:
    """Validate on the submit host without creating a run or contacting Slurm."""
    campaign, root = load_campaign(directory)
    launch = load_launch(root, name)
    digest = _execution_target_digest(campaign, root, launch, source_run)
    _unchanged_target(campaign, root, digest)
    with tempfile.TemporaryDirectory(prefix="bindocracy-check-") as temporary:
        tool_plan, notes, target = _materialize(campaign, root, launch, Path(temporary), source_run)
    return {
        "campaign": campaign.name, "target": target.name, "hotspots": list(target.hotspots), "config": name,
        "tool": launch.tool, "stage": launch.stage, "status": "ready",
        "tasks": tool_plan.jobs, "requested_per_task": tool_plan.designs_per_task,
        "resources": launch.resources.model_dump(mode="json"),
        "cluster": launch.cluster.model_dump(mode="json"), "warnings": list(notes),
        "scheduler_tested": False,
    }


def prepare_launch(
    directory: Path, name: str, *, source_run: str | None = None,
    launch_override: LaunchConfig | None = None, preparation_key: str | None = None,
    controller_override: Controller | None = None,
) -> dict:
    """Freeze an execution; an optional durable key never allocates a second run.

    Pipeline callers supply an already-approved launch with exact dependency IDs.
    It is archived normally, without rewriting the user's editable launch.
    Interrupted, unpublished preparations remain evidence, not replacement runs.
    """
    campaign, root = load_campaign(directory)
    with _locked(root):
        campaign, _ = load_campaign(root)
        if controller_override is not None:
            campaign = campaign.model_copy(update={
                "site": Site.model_validate({
                    **campaign.site.model_dump(mode="json"),
                    "controller": controller_override.model_dump(mode="json"),
                }),
            })
        launch = launch_override or load_launch(root, name)
        digest = _execution_target_digest(campaign, root, launch, source_run)
        _unchanged_target(campaign, root, digest)
        request = {
            "name": name, "source_run": source_run,
            "launch": launch.model_dump(mode="json"), "target_digest": digest,
            "controller": campaign.site.controller.model_dump(mode="json"),
        }
        reservation = None
        if preparation_key is not None:
            reservations = root / ".bindocracy" / "preparations"
            reservations.mkdir(exist_ok=True)
            reservation = reservations / (sha256_text(preparation_key).split(":")[1] + ".json")
            if reservation.exists():
                saved = json.loads(reservation.read_text())
                if saved["key"] != preparation_key or saved["request"] != request:
                    raise ValueError("Preparation key belongs to a different approved request")
                if not (root / "runs" / saved["run_id"] / "manifest.json").is_file():
                    raise ValueError(
                        f"Preparation {saved['run_id']} was interrupted before publication; "
                        "its reserved identity is retained. No replacement run was created."
                    )
                record = read_record(root, saved["run_id"])
                if record.get("preparation_key") != preparation_key:
                    raise ValueError("Reserved preparation belongs to a different execution")
                if not Path(record["plan"]).is_file():
                    raise ValueError(
                        f"Preparation {saved['run_id']} was interrupted before publication; "
                        "inspect its retained inputs. No replacement run was created."
                    )
                plan = load_plan(record["plan"])
                return {**record, "digest": plan["digest"], "warnings": [], "state": "WAITING"}
        with tempfile.TemporaryDirectory(prefix="bindocracy-check-") as temporary:
            _materialize(campaign, root, launch, Path(temporary), source_run)
        runs = root / "runs"
        if runs.is_symlink():
            raise ValueError(f"Campaign runs directory must not be a symlink: {runs}")
        runs.mkdir(exist_ok=True)
        numbers = [int(path.name[1:]) for path in runs.iterdir() if _RUN_ID.fullmatch(path.name)]
        # A crash after persisting a reservation but before mkdir still owns its
        # number; unrelated launches must not claim that identity.
        for path in (root / ".bindocracy" / "preparations").glob("*.json"):
            numbers.append(int(json.loads(path.read_text())["run_id"][1:]))
        run_id = f"r{max(numbers, default=0) + 1:04d}"
        destination = runs / run_id
        if reservation is not None:
            control._atomic(reservation, {
                "key": preparation_key, "request": request, "run_id": run_id,
            })
        destination.mkdir()
        inputs = destination / "inputs"
        try:
            _, notes, target = _materialize(campaign, root, launch, inputs, source_run, validate=False)
            identity = {
                "campaign": campaign.name, "target": target.name, "tool": launch.tool,
                "config": name, "run_id": run_id, "stage": launch.stage,
                "parent_run_id": source_run,
            }
            _write(inputs / "campaign.yaml", campaign.model_dump(mode="json"))
            _write(inputs / "launch.yaml", launch.model_dump(mode="json"))
            _write(inputs / "site.yaml", campaign.site.model_dump(mode="json"))
            _write(inputs / "index.yaml", {
                "database": str(root / "campaign.duckdb"),
                "run_root": str(destination / "results"),
                "general_config": str(inputs / "general.yaml"),
                "runs": [{"name": run_id, "config": str(inputs / "model.yaml")}],
                "launch": identity,
            })
            record = {
                "schema_version": 1, **identity,
                "created_at": datetime.now(UTC).isoformat(),
                "plan": str(destination / "plan" / "plan.json"),
                "database": str(root / "campaign.duckdb"),
                "result_directory": str(destination / "results" / run_id),
                "campaign_config": str(inputs / "campaign.yaml"),
                "launch_config": str(inputs / "launch.yaml"),
                "resources": launch.resources.model_dump(mode="json"),
                "target_digest": digest,
                "effective_target": target.model_dump(mode="json", exclude_none=True),
                **({"preparation_key": preparation_key} if preparation_key is not None else {}),
            }
            _write(destination / "manifest.json", record)
        except BaseException:
            # Nothing was submitted/published; retain failed backend plans below,
            # but do not leave invalid input staging masquerading as a run.
            if preparation_key is None:
                shutil.rmtree(destination)
            raise
        plan = build_plan(inputs / "index.yaml", inputs / "site.yaml", destination / "plan")
        return {**record, "digest": plan["digest"], "warnings": list(notes), "state": "WAITING"}


def _reservation(plan: dict) -> tuple[int, int]:
    workers = min(plan["site"]["max_workers"], sum(run["tasks"] for run in plan["runs"]))
    gpu = max(run["resources"]["gpu"] for run in plan["runs"])
    if gpu:
        workers = min(workers, (plan["site"]["max_total_gpus"] - plan["site"]["controller"]["gpus"]) // gpu)
    return workers, workers * gpu + plan["site"]["controller"]["gpus"]


def submit_launch(directory: Path, run_id: str, approve: str, *, scheduler=None) -> dict:
    """Apply campaign-wide admission and the backend's durable idempotent submit."""
    campaign, root = load_campaign(directory)
    scheduler = scheduler or control.Slurm(timeout=10)
    with _locked(root):
        record = read_record(root, run_id)
        plan = load_plan(record["plan"])
        if approve != plan["digest"]:
            raise ValueError("--approve must exactly match the frozen plan digest")
        if any(plan.get("launch", {}).get(key) != record.get(key) for key in _IDENTITY):
            raise ValueError("Execution record differs from the frozen launch identity")
        current = control.status(record["plan"], scheduler=scheduler)
        if current["attempts"]:
            # A retry never reserves twice or starts a second execution.
            return {**record, "state": current["state"], "execution": current}
        reserved_workers = reserved_gpus = 0
        active = []
        for previous in _records(root):
            if previous["run_id"] == run_id or not Path(previous["plan"]).is_file():
                continue
            view = control.status(previous["plan"], scheduler=scheduler)
            if view["state"] in {"active", "unknown", "cancelling"}:
                workers, gpus = _reservation(load_plan(previous["plan"], verify=False))
                reserved_workers += workers
                reserved_gpus += gpus
                active.append(previous["run_id"])
        workers, gpus = _reservation(plan)
        if (workers + reserved_workers > campaign.site.max_workers or
                gpus + reserved_gpus > campaign.site.max_total_gpus):
            raise ValueError(
                f"Campaign concurrency/GPU budget is occupied (active or uncertain: {', '.join(active) or 'none'}). "
                f"Run {run_id} remains WAITING, not submitted. Inspect status, then retry "
                f"launch-submit {run_id} --approve {approve}. No automatic queue is running."
            )
        view = control.submit(record["plan"], approve, scheduler=scheduler)
        return {**record, "state": view["state"], "execution": view}
