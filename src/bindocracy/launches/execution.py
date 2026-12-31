"""Validate editable launches, freeze executions and admit them to Slurm safely."""

from __future__ import annotations

import contextlib
import fcntl
import json
import re
import shutil
import tempfile
from collections.abc import Sequence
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
from bindocracy.launches.selections import load_frozen_selection, selection_target
from bindocracy.onboarding.project import validate_tool_settings
from bindocracy.onboarding.templates import render_template
from bindocracy.runs.designset import DesignSet, build_design_set, write_design_set
from bindocracy.runs.inputs import TargetDigest
from bindocracy.runs.manifest import RunManifest
from bindocracy.runs.selection import read_only
from bindocracy.runs.status import read_task_status
from bindocracy.store.query import DesignQuery, select_designs
from bindocracy.store.records import RunKind, canonical_json, sha256_text
from bindocracy.tools import load_configs, plugin_for

_RUN_ID = re.compile(r"r[0-9]{4,}")
_IDENTITY = ("campaign", "target", "tool", "config", "run_id", "stage", "parent_run_id", "selection_name")


class AdmissionUnavailable(ValueError):
    """Other executions currently occupy the campaign's worker or GPU budget."""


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


def _completed_manifest(root: Path, run_id: str, connection) -> RunManifest:
    record = read_record(root, run_id)
    result = Path(record["result_directory"])
    if not all((result / name).is_file() for name in ("generation.done", "collected.json", "ingested.json")):
        raise ValueError(f"Run {run_id} has not finished collection/ingestion; inspect bindocracy status.")
    manifest = RunManifest.read(result / "run.json")
    expected_kind = RunKind.GENERATE if record["stage"] == "design" else RunKind.EVALUATE
    if (manifest.name != run_id or manifest.tool != record["tool"]
            or manifest.kind != expected_kind or manifest.directory != result):
        raise ValueError(f"Run {run_id} manifest differs from the recorded execution")
    plan = load_plan(record["plan"], verify=False)
    frozen = plan.get("launch", {})
    if (any(frozen.get(key) != record.get(key) for key in _IDENTITY)
            or frozen.get("parent_run_ids", []) != record.get("parent_run_ids", [])
            or plan["database"] != record["database"]
            or len(plan["runs"]) != 1 or plan["runs"][0]["manifest"] != str(result / "run.json")
            or plan.get("artifacts", {}).get(str(result / "run.json")) != sha256_file(result / "run.json")):
        raise ValueError(f"Run {run_id} manifest differs from its frozen execution identity")
    _verify_source(manifest)
    if not manifest.tasks:
        raise ValueError(f"Run {run_id} contains no tasks")
    if expected_kind == RunKind.EVALUATE:
        # Planning computed these from exact frozen DesignSet.shard membership,
        # not ceiling(size / jobs) * jobs. The final shard can be shorter or empty.
        scope = plan["runs"][0]["scope"]
        requested = manifest.workflow["n_designs"]
        task_counts = scope["shard_candidates"]
        if (scope["input_candidates"] != requested or sum(task_counts) != requested
                or len(task_counts) != len(manifest.tasks)):
            raise ValueError(f"Run {run_id} has inconsistent frozen scoring membership")
    else:
        requested = manifest.designs_per_task * len(manifest.tasks)
        task_counts = [manifest.designs_per_task] * len(manifest.tasks)
    for task, expected_count in zip(manifest.tasks, task_counts, strict=True):
        status = read_task_status(manifest.path(task.status))
        wrong_count = status is not None and status.n_produced is not None and (
            status.n_produced != expected_count if expected_kind == RunKind.EVALUATE
            else status.n_produced < expected_count
        )
        if (status is None or status.task_id != task.task_id or status.status != "succeeded"
                or status.finished_at is None or status.exit_code not in (None, 0)
                or wrong_count or not manifest.path(task.designs).is_file()):
            raise ValueError(f"Run {run_id} contains failed, partial or missing task results")
    rows = connection.execute(
        "SELECT run_id, name, tool, kind, status, n_produced, n_requested, model_config_id "
        "FROM runs WHERE run_id = ? OR name = ?", [manifest.run_id, run_id],
    ).fetchall()
    if (len(rows) != 1 or rows[0][:4] != (manifest.run_id, run_id, manifest.tool, expected_kind.value)
            or rows[0][7] != manifest.model_config_id):
        raise ValueError(f"Run {run_id} has no unique matching database ingestion")
    row = rows[0]
    if (row[4] != "succeeded" or row[5] <= 0 or row[5] < row[6] or row[6] != requested
            or expected_kind == RunKind.EVALUATE and row[5] != requested):
        raise ValueError(f"Run {run_id} is failed, partial or empty in the database; no downstream stage may start")
    if expected_kind == RunKind.GENERATE:
        count = connection.execute("SELECT count(*) FROM designs WHERE run_id = ?", [manifest.run_id]).fetchone()[0]
        if count != row[5]:
            raise ValueError(f"Run {run_id} has partial or inconsistent committed candidates")
    return manifest


def completed_run(root: Path, run_id: str) -> dict:
    """Prove successful tasks and committed ingestion before downstream work."""
    record = read_record(root, run_id)
    result = Path(record["result_directory"])
    if not all((result / name).is_file() for name in ("generation.done", "collected.json", "ingested.json")):
        raise ValueError(f"Run {run_id} has not finished collection/ingestion")
    with read_only(record["database"]) as connection:
        manifest = _completed_manifest(root, run_id, connection)
    return {
        "run_id": run_id, "database_run_id": manifest.run_id,
        "result_directory": str(result), "tool": manifest.tool, "stage": record["stage"],
        "target": GeneralConfig.model_validate(manifest.config.general_config_json).target.model_dump(mode="json"),
    }


def _source(root: Path, run_id: str | None) -> RunManifest:
    if run_id is None:
        raise ValueError("Scoring requires a source run: score-run RUN --scorer CONFIG.")
    completed_run(root, run_id)
    record = read_record(root, run_id)
    if record["stage"] != "design":
        raise ValueError("The scoring source must be a design run, not another scoring run.")
    return RunManifest.read(Path(record["result_directory"]) / "run.json")


def _source_ids(source_run: str | None, source_runs: Sequence[str] | None) -> tuple[str, ...]:
    if source_run is not None and source_runs is not None:
        raise ValueError("source_run and source_runs are mutually exclusive")
    if source_runs is None:
        return (source_run,) if source_run is not None else ()
    if isinstance(source_runs, (str, bytes)) or not source_runs:
        raise ValueError("source_runs must be a nonempty sequence of run IDs")
    if any(not isinstance(item, str) or not _RUN_ID.fullmatch(item) for item in source_runs):
        raise ValueError("Source run IDs must look like r0001")
    if len(set(source_runs)) != len(source_runs):
        raise ValueError("Source runs must be unique")
    return tuple(sorted(source_runs))


def _selection(root: Path, source_ids: tuple[str, ...], *, freeze: bool = False):
    if not source_ids:
        raise ValueError("Scoring requires a source run: score-run RUN --scorer CONFIG.")
    for run_id in source_ids:
        record = read_record(root, run_id)
        if record["stage"] != "design":
            raise ValueError("The scoring source must be a design run, not another scoring run.")
        if not (Path(record["result_directory"]) / "ingested.json").is_file():
            raise ValueError(f"Run {run_id} has not finished collection/ingestion")
    database = root / "campaign.duckdb"
    query = DesignQuery(run_names=source_ids, require_sequence=False)
    # The same advisory lock used by ingestion covers validation AND selection.
    with read_only(database) as connection:
        sources = tuple(_completed_manifest(root, run_id, connection) for run_id in source_ids)
        target = TargetConfig.model_validate(sources[0].config.general_config_json["target"])
        if any(TargetConfig.model_validate(source.config.general_config_json["target"]) != target
               for source in sources[1:]):
            raise ValueError("Source runs have mixed target contexts; score each target/epitope separately")
        rows = select_designs(connection, query)
        identities = {source.name: source.run_id for source in sources}
        if any(identities.get(row.run_name) != row.run_id for row in rows):
            raise ValueError("Source selection differs from the exact committed database identities")
        if {row.run_id for row in rows} != set(identities.values()) or any(not row.sequence for row in rows):
            raise ValueError("Every source run must contribute nonempty sequence candidates; none may be silently omitted")
    selection = build_design_set(rows, database=database, query=query)
    if freeze:
        # Independent scorers must not silently select different memberships if
        # an operator subsequently changes a supposedly committed source run.
        group = {"sources": identities, "digest": selection.digest}
        key = sha256_text(canonical_json(identities)).split(":")[1]
        path = root / ".bindocracy" / "source-groups" / f"{key}.json"
        if path.exists():
            if json.loads(path.read_text()) != group:
                raise ValueError("Committed source-group membership changed after it was frozen")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            control._atomic(path, group)
    return sources[0], selection


def _materialize(
    campaign, root: Path, launch, inputs: Path, source_run: str | None, *,
    validate: bool = True, source: RunManifest | None = None, selection: DesignSet | None = None,
):
    inputs.mkdir(parents=True, exist_ok=True)
    if launch.stage == "score" and source is None and selection is None:
        source, selection = _selection(root, _source_ids(source_run, None))
    source_target = TargetConfig.model_validate(source.config.general_config_json["target"]) if source else None
    if selection is not None and selection.query.get("reviewed_selection"):
        source_target = selection_target(selection)
    target = effective_target(campaign, launch, source_target=source_target)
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
        _, design_set = write_design_set(selection, inputs / "selection")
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


def _execution_target_digest(campaign, root: Path, launch, source_run: str | None,
                             selection: DesignSet | None = None) -> str:
    if selection is not None:
        selection_target(selection)
        recorded = []
        for source in selection.query["sources"]:
            output = source["output_uri"]
            if output and "://" not in output and (Path(output) / "run.json").is_file():
                manifest = RunManifest.read(Path(output) / "run.json")
                if (manifest.run_id != source["run_id"]
                        or manifest.model_config_id != source["model_config_id"]):
                    raise ValueError("Selected source manifest disagrees with database provenance")
                _verify_source(manifest)
            name = source["name"]
            if _RUN_ID.fullmatch(name) and (root / "runs" / name / "manifest.json").is_file():
                record = read_record(root, name)
                if record["result_directory"] != output:
                    raise ValueError("Selected source differs from the campaign execution record")
                recorded.append(record["target_digest"])
        if len(set(recorded)) > 1:
            raise ValueError("Selected sources have different campaign target identities")
        return recorded[0] if recorded else _target_digest(campaign)
    if launch.stage == "score":
        # The base campaign stays immutable for new designs. Scoring an old run
        # does not reinterpret it through today's editable target or epitope.
        if source_run is None:
            raise ValueError("Scoring requires a source run: score-run RUN --scorer CONFIG.")
        return read_record(root, source_run)["target_digest"]
    return _target_digest(campaign)


def check_launch(directory: Path, name: str, *, source_run: str | None = None,
                 selection_name: str | None = None) -> dict:
    """Validate on the submit host without creating a run or contacting Slurm."""
    campaign, root = load_campaign(directory)
    campaign.require_execution()
    launch = load_launch(root, name)
    if selection_name is not None and (source_run is not None or launch.stage != "score"):
        raise ValueError("--selection is only for scoring, and cannot be combined with --source-run")
    selection = load_frozen_selection(root, selection_name) if selection_name is not None else None
    digest = _execution_target_digest(campaign, root, launch, source_run, selection)
    _unchanged_target(campaign, root, digest)
    with tempfile.TemporaryDirectory(prefix="bindocracy-check-") as temporary:
        tool_plan, notes, target = _materialize(campaign, root, launch, Path(temporary), source_run,
                                               selection=selection)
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
    source_runs: Sequence[str] | None = None, worker_limit: int | None = None,
    selection_name: str | None = None,
) -> dict:
    """Freeze an execution; an optional durable key never allocates a second run.

    Pipeline callers supply an already-approved launch with exact dependency IDs.
    It is archived normally, without rewriting the user's editable launch.
    Interrupted, unpublished preparations remain evidence, not replacement runs.
    """
    source_ids = _source_ids(source_run, source_runs)
    source_run = source_ids[0] if len(source_ids) == 1 else None
    if worker_limit is not None and (type(worker_limit) is not int or worker_limit <= 0):
        raise ValueError("worker_limit must be a positive integer")
    campaign, root = load_campaign(directory)
    with _locked(root):
        campaign, _ = load_campaign(root)
        campaign.require_execution()
        if controller_override is not None:
            campaign = campaign.model_copy(update={
                "site": Site.model_validate({
                    **campaign.site.model_dump(mode="json"),
                    "controller": controller_override.model_dump(mode="json"),
                }),
            })
        launch = launch_override or load_launch(root, name)
        if launch.stage == "design" and source_ids:
            raise ValueError("A design launch cannot be used as a scorer.")
        if selection_name is not None and (source_ids or launch.stage != "score"):
            raise ValueError("--selection is only for scoring, and cannot be combined with source runs")
        selection = load_frozen_selection(root, selection_name) if selection_name is not None else None
        digest = _execution_target_digest(campaign, root, launch, source_ids[0] if source_ids else None,
                                         selection)
        _unchanged_target(campaign, root, digest)
        request = {
            "name": name, "source_run": source_run,
            "launch": launch.model_dump(mode="json"), "target_digest": digest,
            "controller": campaign.site.controller.model_dump(mode="json"),
            **({"source_runs": list(source_ids)} if len(source_ids) > 1 else {}),
            **({"worker_limit": worker_limit} if worker_limit is not None else {}),
            **({"selection_name": selection_name, "selection_digest": selection.digest,
                "review_digest": selection.query["review_digest"]} if selection is not None else {}),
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
        source = None
        if launch.stage == "score" and selection is None:
            source, selection = _selection(root, source_ids, freeze=True)
        with tempfile.TemporaryDirectory(prefix="bindocracy-check-") as temporary:
            tool_plan, _, _ = _materialize(
                campaign, root, launch, Path(temporary), source_run, source=source, selection=selection,
            )
        if worker_limit is not None:
            workers = min(worker_limit, campaign.site.max_workers, tool_plan.jobs)
            if launch.resources.gpus:
                workers = min(
                    workers,
                    (campaign.site.max_total_gpus - campaign.site.controller.gpus) // launch.resources.gpus,
                )
            campaign = campaign.model_copy(update={
                "site": Site.model_validate({**campaign.site.model_dump(mode="json"), "max_workers": workers}),
            })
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
            _, notes, target = _materialize(
                campaign, root, launch, inputs, source_run,
                validate=False, source=source, selection=selection,
            )
            identity = {
                "campaign": campaign.name, "target": target.name, "tool": launch.tool,
                "config": name, "run_id": run_id, "stage": launch.stage,
                "parent_run_id": source_run,
                **({"parent_run_ids": list(source_ids)} if len(source_ids) > 1 else {}),
                **({"selection_name": selection_name} if selection_name is not None else {}),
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
    campaign.require_execution()
    scheduler = scheduler or control.Slurm(timeout=10)
    with _locked(root):
        record = read_record(root, run_id)
        plan = load_plan(record["plan"])
        if approve != plan["digest"]:
            raise ValueError("--approve must exactly match the frozen plan digest")
        if (any(plan.get("launch", {}).get(key) != record.get(key) for key in _IDENTITY)
                or plan.get("launch", {}).get("parent_run_ids", []) != record.get("parent_run_ids", [])):
            raise ValueError("Execution record differs from the frozen launch identity")
        current = control.status(record["plan"], scheduler=scheduler)
        if current["attempts"]:
            # A retry never reserves twice or starts a second execution.
            return {**record, "state": current["state"], "execution": current}
        workers, gpus = _reservation(plan)
        if workers > campaign.site.max_workers or gpus > campaign.site.max_total_gpus:
            raise ValueError("Frozen run reservation exceeds the campaign worker/GPU limits")
        reserved_workers = reserved_gpus = 0
        active = []
        for previous in _records(root):
            if previous["run_id"] == run_id or not Path(previous["plan"]).is_file():
                continue
            view = control.status(previous["plan"], scheduler=scheduler)
            if view["state"] in {"active", "unknown", "cancelling"}:
                previous_workers, previous_gpus = _reservation(load_plan(previous["plan"], verify=False))
                reserved_workers += previous_workers
                reserved_gpus += previous_gpus
                active.append(previous["run_id"])
        if (workers + reserved_workers > campaign.site.max_workers or
                gpus + reserved_gpus > campaign.site.max_total_gpus):
            raise AdmissionUnavailable(
                f"Campaign concurrency/GPU budget is occupied (active or uncertain: {', '.join(active) or 'none'}). "
                f"Run {run_id} remains WAITING, not submitted. Inspect status, then retry "
                f"launch-submit {run_id} --approve {approve}. No automatic queue is running."
            )
        view = control.submit(record["plan"], approve, scheduler=scheduler)
        return {**record, "state": view["state"], "execution": view}
