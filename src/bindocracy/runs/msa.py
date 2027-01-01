"""Explicit target preparation using ProtForge's local ColabFold search contract.

Only the search invocation is adapted: Bindocracy owns configuration, Slurm
resources, validation, provenance and a sequence-addressed cache. No database
installation, prediction or binder generation happens here.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator

from bindocracy.assets import _check_sif
from bindocracy.config.models import ClusterConfig, ConfigModel, ResourceConfig, TargetConfig
from bindocracy.config.preflight import ConfigPreflightError, read_single_fasta
from bindocracy.publication import publish_directory
from bindocracy.runs.inputs import digest_of
from bindocracy.runs.manifest import write_json_atomic


class MsaConfig(ConfigModel):
    container: Path
    database: Path
    cache: Path
    runtime: Literal["auto", "singularity", "apptainer"] = "auto"
    uniref_db: str = Field(default="uniref30_2302_db", pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
    environment_db: str = Field(default="colabfold_envdb_202108_db", pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
    use_env: bool = True
    resources: ResourceConfig = ResourceConfig(gpus=1, cpus=8, memory_gb=64, walltime="08:00:00")

    @field_validator("container", "database", "cache")
    @classmethod
    def absolute_path(cls, value: Path) -> Path:
        if not value.is_absolute():
            raise ValueError("must be an absolute path (YAML paths resolve relative to its file)")
        # Singularity -B uses ':' and ',' as separators even inside shell quotes.
        if any(character in str(value) for character in (":", ",", "\n", "\r")):
            raise ValueError("container bind paths cannot contain colon, comma or newline")
        return value

    @field_validator("resources")
    @classmethod
    def one_gpu(cls, value: ResourceConfig) -> ResourceConfig:
        if value.gpus != 1:
            raise ValueError("local ColabFold MSA preparation uses exactly one GPU")
        return value


def _sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_record(path: Path, data: dict) -> None:
    """Durably commit intent before crossing a scheduler/publication boundary."""
    write_json_atomic(path, data)
    with path.open("rb") as stream:
        os.fsync(stream.fileno())
    _sync_directory(path.parent)


def _database_files(config: MsaConfig) -> list[Path]:
    prefixes = [config.uniref_db]
    if config.use_env:
        prefixes.append(config.environment_db)
    suffixes = ("", ".dbtype", ".index", ".GPU_READY", "_seq", "_seq.dbtype", "_seq.index",
                "_seq_h", "_seq_h.dbtype", "_seq_h.index", "_aln", "_aln.dbtype", "_aln.index")
    return [config.database / (prefix + suffix) for prefix in prefixes for suffix in suffixes]


def validate_msa_installation(config: MsaConfig) -> None:
    """Check existing assets only; never create/download a database or cache root."""
    for label, path in (("database", config.database), ("cache", config.cache)):
        if not path.is_dir() or not os.access(path, os.R_OK | os.X_OK):
            raise ConfigPreflightError(f"MSA {label}: supply an existing readable directory: {path}")
    if not config.container.is_file():
        raise ConfigPreflightError(f"MSA container not found: {config.container}")
    with config.container.open("rb") as stream:
        _check_sif(stream.read(42))
    missing = [str(path) for path in _database_files(config)
               if not path.is_file() or not os.access(path, os.R_OK)]
    if missing:
        raise ConfigPreflightError(
            "MSA database is incomplete or not GPU-prepared; ask the database administrator. "
            "Bindocracy does not download or modify it:\n- " + "\n- ".join(missing)
        )


def _identity(path: Path) -> dict:
    info = path.stat()
    return {"path": str(path.resolve()), "size": info.st_size, "mtime_ns": info.st_mtime_ns}


def _request(sequence: str, config: MsaConfig) -> tuple[str, dict]:
    data = {
        "schema_version": 1, "engine": "colabfold-search-gpu-v1", "sequence": sequence,
        "container": _identity(config.container),
        "database_files": [_identity(path) for path in _database_files(config)],
        "uniref_db": config.uniref_db, "environment_db": config.environment_db if config.use_env else None,
        "use_env": config.use_env, "use_templates": False,
    }
    key = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    return key, data


def _alignment_info(path: Path, sequence: str) -> dict:
    """Count FASTA records, not lines; A3M lowercase insertions are not columns."""
    count = 0
    unique: set[str] = set()
    parts: list[str] = []
    header = False

    def record() -> None:
        nonlocal count
        raw = "".join(parts)
        if not raw or any(not ("A" <= char <= "Z" or "a" <= char <= "z" or char in "-.") for char in raw):
            raise ConfigPreflightError(f"Malformed or empty A3M record in {path}")
        aligned = "".join(char for char in raw if not char.islower() and char != ".")
        if len(aligned) != len(sequence):
            raise ConfigPreflightError(f"A3M alignment width does not match target in {path}")
        if count == 0 and aligned != sequence:
            raise ConfigPreflightError(f"MSA is not an alignment of the selected target: {path}")
        count += 1
        unique.add(raw)

    with path.open() as stream:
        for line in stream:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith(">"):
                if header:
                    record()
                header, parts = True, []
            elif not header:
                raise ConfigPreflightError(f"A3M sequence before FASTA header: {path}")
            else:
                parts.append(line)
    if not header:
        raise ConfigPreflightError(f"No alignment records in {path}")
    record()
    return {"sequences": count, "unique_sequences": len(unique)}


def _publish_alignment(source: Path, output: Path) -> None:
    """Exclusive publication also across cache/project filesystems."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, prefix=".msa-", delete=False) as stream:
        staged = Path(stream.name)
        try:
            with source.open("rb") as reader:
                shutil.copyfileobj(reader, stream)
            stream.flush()
            os.fsync(stream.fileno())
            os.link(staged, output)
        finally:
            staged.unlink()


def _cached(entry: Path, key: str, sequence: str) -> dict:
    path = entry / "target.a3m"
    receipt = entry / "preparation.json"
    try:
        data = json.loads(receipt.read_text())
        if data["cache_key"] != key or data["status"] != "completed":
            raise ValueError("incomplete or mismatched receipt")
        if data["alignment"] != digest_of(path).model_dump(mode="json"):
            raise ValueError("alignment digest changed")
        return {**data, **_alignment_info(path, sequence)}
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ConfigPreflightError(f"Invalid MSA cache entry {entry}: {error}; no automatic replacement") from error


_ACTIVE = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "SUSPENDED",
           "RESIZING", "REQUEUED", "REQUEUE_FED", "REQUEUE_HOLD", "SIGNALING", "STAGE_OUT"}
_FAILED = {"BOOT_FAIL", "CANCELLED", "DEADLINE", "FAILED", "NODE_FAIL",
           "OUT_OF_MEMORY", "PREEMPTED", "REVOKED", "TIMEOUT"}


def _scheduler():
    from bindocracy.campaign.control import Slurm
    return Slurm(run=subprocess.run, timeout=30)


def _job_result(job_id: str) -> dict:
    """Use live queue evidence during accounting gaps, never to prove success."""
    from bindocracy.campaign.control import CampaignError

    scheduler = _scheduler()
    accounting_error = None
    status = {"state": "UNKNOWN", "exit_code": None}
    try:
        output = scheduler._call([
            "sacct", "--allocations", "--noheader", "--parsable2", "--jobs", job_id,
            "--format=JobIDRaw,State%64,ExitCode",
        ])
    except CampaignError as error:
        accounting_error = error
        output = ""
    for line in output.splitlines():
        fields = line.strip().split("|")
        if len(fields) >= 3 and fields[0] == job_id and fields[1].strip():
            status = {"state": fields[1].split()[0].rstrip("+"), "exit_code": fields[2].strip()}
            if (status["state"] in _ACTIVE or status["state"] in _FAILED
                    or status["state"] == "COMPLETED" and status["exit_code"]):
                return status
            break
    # A completed allocation may disappear between queries. Listing this user's
    # queue avoids squeue --jobs turning that normal race into "Invalid job id".
    queue = scheduler._call([
        "squeue", "--user", str(os.getuid()), "--noheader", "--format=%i|%T",
    ])
    for line in queue.splitlines():
        fields = line.strip().split("|")
        if len(fields) >= 2 and fields[0] == job_id and fields[1].strip():
            state = fields[1].split()[0].rstrip("+")
            if state in _ACTIVE:
                return {"state": state, "exit_code": None}
    if accounting_error is not None:
        raise accounting_error
    return status


def _plan_digest(plan: dict) -> str:
    return hashlib.sha256(json.dumps(
        {key: value for key, value in plan.items() if key != "identity"},
        sort_keys=True,
    ).encode()).hexdigest()


def plan_target_msa(
    target: TargetConfig, *, config: MsaConfig, cluster: ClusterConfig, output: Path,
) -> dict:
    """Freeze a JSON-safe request and conservative costs without writes or probes.

    Callers must persist this plan and reserve its costs before advance_target_msa.
    A zero-cost reuse plan can never fall back to submitting a search.
    """
    validate_msa_installation(config)
    sequence = read_single_fasta(target.sequence_fasta)
    if not sequence or set(sequence) - set("ACDEFGHIKLMNPQRSTVWY"):
        raise ConfigPreflightError("MSA target must contain the 20 standard protein amino acids")
    output = output.expanduser().absolute()
    if any(char in str(output) for char in (":", ",", "\n", "\r")):
        raise ConfigPreflightError("MSA output path cannot contain colon, comma or newline")
    key, request = _request(sequence, config)
    namespace = config.cache / "bindocracy-msa-v1"
    entry = namespace / key
    sidecar = output.with_suffix(output.suffix + ".json")
    result = {"status": "planned", "output": str(output), "cache_key": key,
              "provenance": None, "job_id": None, "log": None,
              "sequences": None, "unique_sequences": None, "reuse": None}
    existing = None
    if output.exists():
        result.update(_alignment_info(output, sequence))
        if sidecar.exists():
            previous = json.loads(sidecar.read_text())
            if previous.get("cache_key") != key:
                raise ConfigPreflightError("Existing MSA used different search assets/settings; choose a new --output path")
            if previous.get("alignment") != digest_of(output).model_dump(mode="json"):
                raise ConfigPreflightError(f"Existing MSA changed since publication: {output}")
            result.update(provenance=previous.get("provenance"), job_id=previous.get("job_id"))
        else:
            result["cache_key"] = None
        existing = digest_of(output).model_dump(mode="json")
        result.update(status="reused", reuse="existing alignment")
    elif sidecar.exists():
        previous = json.loads(sidecar.read_text())
        if previous.get("cache_key") != key or previous.get("status") != "publishing":
            raise ConfigPreflightError(f"MSA receipt exists without its alignment: {sidecar}; choose a new --output path")
    if existing is None and entry.exists():
        cached = _cached(entry, key, sequence)
        result.update(reuse="shared cache", provenance=str(entry / "preparation.json"),
                      sequences=cached["sequences"], unique_sequences=cached["unique_sequences"])
    hours = 0.0 if result["reuse"] else config.resources.walltime_seconds / 3600
    costs = {"gpu_hours": hours * config.resources.gpus, "cpu_hours": hours * config.resources.cpus}
    journal = namespace / f".{key}-attempt" / "preparation.json"
    if not result["reuse"] and journal.is_file():
        pending = json.loads(journal.read_text())
        pending_resources = ResourceConfig.model_validate(pending["config"]["resources"])
        pending_hours = pending_resources.walltime_seconds / 3600
        costs = {"gpu_hours": max(costs["gpu_hours"], pending_hours * pending_resources.gpus),
                 "cpu_hours": max(costs["cpu_hours"], pending_hours * pending_resources.cpus)}
    plan = {
        "schema_version": 1, "target": target.model_dump(mode="json"),
        "config": config.model_dump(mode="json"), "cluster": cluster.model_dump(mode="json"),
        "resources": config.resources.model_dump(mode="json"),
        "request": request, "cache_key": key, "output": str(output),
        "source": digest_of(target.sequence_fasta).model_dump(mode="json"),
        "existing_alignment": existing, "preview": result,
        "costs": costs,
    }
    plan["identity"] = _plan_digest(plan)
    return plan


def _validate_sources(plan: dict, config: MsaConfig) -> None:
    if digest_of(Path(plan["target"]["sequence_fasta"])).model_dump(mode="json") != plan["source"]:
        raise ConfigPreflightError("Target FASTA changed during MSA preparation; not publishing or submitting")
    if _request(plan["request"]["sequence"], config)[0] != plan["cache_key"]:
        raise ConfigPreflightError("MSA search assets changed during preparation; not publishing or submitting")


def _publish_cached(plan: dict, entry: Path, cached: dict, *, created: bool = False) -> dict:
    output = Path(plan["output"])
    sidecar = output.with_suffix(output.suffix + ".json")
    output.parent.mkdir(parents=True, exist_ok=True)
    # Separate output locking protects destinations shared by different cache keys.
    with sidecar.with_suffix(sidecar.suffix + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        expected = digest_of(entry / "target.a3m", uri=str(output)).model_dump(mode="json")
        previous = json.loads(sidecar.read_text()) if sidecar.exists() else None
        if previous is not None and (
            previous.get("cache_key") != plan["cache_key"] or previous.get("alignment") != expected
        ):
            raise ConfigPreflightError(f"Another process created {output}; refusing to replace it")
        if output.exists():
            if previous is None or digest_of(output).model_dump(mode="json") != expected:
                raise ConfigPreflightError(f"Another process created {output}; refusing to replace it")
        else:
            # Intent precedes exclusive link: a crash on either side is recoverable.
            receipt = {"status": "publishing", "cache_key": plan["cache_key"],
                       "provenance": str(entry / "preparation.json"), "job_id": cached["job_id"],
                       "alignment": expected}
            _write_record(sidecar, receipt)
            _publish_alignment(entry / "target.a3m", output)
            previous = receipt
        if previous.get("status") != "completed":
            _write_record(sidecar, {**previous, "status": "completed"})
    return {**plan["preview"], "status": "completed" if created else "reused",
            "reuse": None if created else "shared cache", "provenance": str(entry / "preparation.json"),
            "job_id": cached["job_id"], "log": cached["log"],
            "sequences": cached["sequences"], "unique_sequences": cached["unique_sequences"],
            "scheduler": cached.get("scheduler")}


def _publication_result(plan: dict, entry: Path, cached: dict, *, created: bool = False) -> dict:
    try:
        result = _publish_cached(plan, entry, cached, created=created)
    except BlockingIOError:
        return {"state": "running", "result": {**plan["preview"], "status": "running",
                "provenance": str(entry / "preparation.json"), "job_id": cached["job_id"],
                "waiting": "another process is publishing this destination"}}
    return {"state": "completed", "result": result}


def _stage_request(plan: dict, config: MsaConfig, attempt: Path) -> dict:
    runtime = next((value for name in ("singularity", "apptainer")
                    if (value := shutil.which(name))), None) if config.runtime == "auto" else shutil.which(config.runtime)
    if runtime is None or any(shutil.which(name) is None for name in ("sbatch", "sacct", "squeue")):
        raise ConfigPreflightError("MSA generation requires sbatch, sacct, squeue and the selected Singularity/Apptainer runtime")
    attempt.mkdir()
    fasta = attempt / "target.fasta"
    fasta.write_text(f">target\n{plan['request']['sequence']}\n")
    work = attempt / "search"
    (work / "tmp").mkdir(parents=True)
    argv = [runtime, "exec", "--nv", "-B", f"{fasta}:{fasta}:ro",
            "-B", f"{config.database}:{config.database}:ro", "-B", f"{work}:{work}",
            str(config.container), "colabfold_search", str(fasta), str(config.database), str(work),
            "--gpu", "1", "--thread", str(config.resources.cpus),
            "--db1", config.uniref_db, "--db3", config.environment_db,
            "--use-env", str(int(config.use_env)), "--use-templates", "0"]
    script = attempt / "search.sbatch"
    script.write_text("#!/bin/bash\nset -euo pipefail\nexec " + shlex.join(argv) + "\n")
    log = attempt / "search.log"
    # Deterministic within the owned cache namespace, independent of model/action IDs.
    marker = "bindocracy-msa-" + hashlib.sha256(
        f"{os.getuid()}:{attempt.resolve()}".encode()
    ).hexdigest()
    cluster = plan["cluster"]
    submit = ["sbatch", "--parsable", "--export=ALL", "--job-name=bindocracy-msa",
              f"--comment={marker}", f"--account={cluster['account']}",
              f"--partition={cluster['default_partition']}", "--gres=gpu:1",
              f"--cpus-per-task={config.resources.cpus}", f"--mem={config.resources.memory_gb}G",
              f"--time={config.resources.walltime}", f"--output={log}", f"--error={log}",
              f"--chdir={attempt}", str(script)]
    record = {"schema_version": 2, "status": "submitting", "cache_key": plan["cache_key"],
              "request": plan["request"], "config": plan["config"], "cluster": cluster,
              "command": argv, "submission": submit, "marker": marker, "owner_uid": os.getuid(),
              "submitted_at": datetime.now(UTC).isoformat(), "job_id": None,
              "source": "ProtForge workflow/rules/msa.smk:run_colabfold_search",
              "identity_method": "container/database paths, sizes and mtimes; not full content hashes",
              "input": digest_of(fasta).model_dump(mode="json"), "log": str(log)}
    # A submitting record is NEVER submitted again, even when no job can be found.
    _write_record(attempt / "preparation.json", record)
    _sync_directory(attempt.parent)
    return record


def _evidence(plan: dict, record: dict, journal: Path, state: str, error: str | None = None) -> dict:
    result = {**plan["preview"], "status": state, "job_id": record.get("job_id"),
              "log": record.get("log"), "provenance": str(journal),
              "marker": record.get("marker"), "scheduler": record.get("scheduler")}
    if error:
        result["error"] = error
    return {"state": state, "result": result}


def _advance_locked(plan: dict, config: MsaConfig, namespace: Path) -> dict:
    from bindocracy.campaign.control import CampaignError

    key, sequence = plan["cache_key"], plan["request"]["sequence"]
    entry = namespace / key
    attempt = namespace / f".{key}-attempt"
    journal = attempt / "preparation.json"
    if entry.exists():
        _validate_sources(plan, config)
        return _publication_result(plan, entry, _cached(entry, key, sequence))
    if plan["preview"]["reuse"]:
        raise ConfigPreflightError("Planned MSA cache reuse is unavailable; refusing an unbudgeted submission")
    if not attempt.exists():
        _validate_sources(plan, config)
        record = _stage_request(plan, config, attempt)
        try:
            record["job_id"] = _scheduler().submit(record["submission"][1:])
        except CampaignError as error:
            record.update(status="unknown", error=str(error))
            _write_record(journal, record)
            return _evidence(plan, record, journal, "unknown", str(error))
        record["status"] = "submitted"
        _write_record(journal, record)  # Capture ID before any status lookup.
    elif not journal.is_file():
        return _evidence(plan, {}, journal, "unknown", "MSA attempt has no durable intent; refusing duplicate submission")
    else:
        record = json.loads(journal.read_text())
        if record.get("cache_key") != key or record.get("request") != plan["request"]:
            raise ConfigPreflightError("MSA journal identity changed; refusing submission or publication")
    if record["status"] == "failed":
        return _evidence(plan, record, journal, "failed", record["error"])
    allocated = ResourceConfig.model_validate(record["config"]["resources"])
    allocated_hours = allocated.walltime_seconds / 3600
    if (allocated_hours * allocated.gpus > plan["costs"]["gpu_hours"]
            or allocated_hours * allocated.cpus > plan["costs"]["cpu_hours"]):
        raise ConfigPreflightError("Concurrent MSA owner reserved larger resources; prepare and reserve an updated request")
    if not record.get("job_id"):
        if record.get("owner_uid") != os.getuid():
            return _evidence(plan, record, journal, "unknown", "Cannot reconcile another user's MSA submission")
        try:
            matches = [row for row in _scheduler().snapshot(record["submitted_at"])
                       if row["tag"] == record["marker"]]
        except CampaignError as error:
            return _evidence(plan, record, journal, "unknown", str(error))
        if len(matches) != 1:
            return _evidence(plan, record, journal, "unknown",
                             f"MSA submission outcome unknown: found {len(matches)} owned jobs; never resubmitting")
        record.update(job_id=matches[0]["id"], status="submitted")
        record.pop("error", None)
        _write_record(journal, record)
    try:
        scheduler = _job_result(record["job_id"])
        record["scheduler"] = scheduler
        state = scheduler["state"]
    except CampaignError as error:
        record.update(status="unknown", error=str(error))
        _write_record(journal, record)
        return _evidence(plan, record, journal, "unknown", str(error))
    if state in _ACTIVE:
        record["status"] = "running"
        _write_record(journal, record)
        return _evidence(plan, record, journal, "running")
    if state in _FAILED or (state == "COMPLETED" and scheduler["exit_code"] not in {"0:0", None, ""}):
        record.update(status="failed",
                      error=f"MSA job {record['job_id']}: Slurm {state} (exit {scheduler['exit_code']}); no alignment published")
        _write_record(journal, record)
        return _evidence(plan, record, journal, "failed", record["error"])
    if scheduler != {"state": "COMPLETED", "exit_code": "0:0"}:
        record.update(status="unknown", error=f"MSA job {record['job_id']}: Slurm {state}; completion unconfirmed")
        _write_record(journal, record)
        return _evidence(plan, record, journal, "unknown", record["error"])
    try:
        _validate_sources(plan, config)
        alignment = attempt / "target.a3m"
        if not alignment.exists():
            work = attempt / "search"
            outputs = [path for path in work.glob("*.a3m")
                       if not path.with_suffix(".a3m.dbtype").exists()
                       and not path.with_suffix(".a3m.index").exists()]
            if len(outputs) != 1:
                raise ConfigPreflightError(f"MSA search must produce exactly one A3M; found {len(outputs)}")
            _alignment_info(outputs[0], sequence)
            shutil.move(outputs[0], alignment)
        info = _alignment_info(alignment, sequence)
        record.update(status="completed", **info)
        record["alignment"] = digest_of(alignment, uri=str(entry / "target.a3m")).model_dump(mode="json")
        record["input"] = digest_of(attempt / "target.fasta", uri=str(entry / "target.fasta")).model_dump(mode="json")
        record["log"] = str(entry / "search.log")
        record.pop("error", None)
        _write_record(journal, record)
        # Intermediates are not needed after validation; resume tolerates partial cleanup.
        if (attempt / "search").exists():
            shutil.rmtree(attempt / "search")
        attempt.chmod(config.cache.stat().st_mode & 0o777)
        publish_directory(attempt, entry)
        _sync_directory(namespace)
    except (OSError, ValueError) as error:
        if journal.exists():
            record.update(status="failed", error=str(error))
            _write_record(journal, record)
        return _evidence(plan, record, journal, "failed", str(error))
    return _publication_result(plan, entry, _cached(entry, key, sequence), created=True)


def advance_target_msa(plan: dict) -> dict:
    """Submit once or recover/poll once; never wait for an allocation to finish.

    UNKNOWN is fail-closed but may be polled again. Neither transport failure nor
    an absent scheduler row permits resubmission. Completed cache trees are immutable.
    """
    if plan.get("identity") != _plan_digest(plan):
        raise ConfigPreflightError("Frozen MSA plan changed; prepare and reserve a new request")
    config = MsaConfig.model_validate(plan["config"])
    namespace = config.cache / "bindocracy-msa-v1"
    entry = namespace / plan["cache_key"]
    if plan["existing_alignment"] is not None:
        _validate_sources(plan, config)
        if digest_of(Path(plan["output"])).model_dump(mode="json") != plan["existing_alignment"]:
            raise ConfigPreflightError("Existing MSA changed since request preparation")
        return {"state": "completed", "result": dict(plan["preview"])}
    # Readers of immutable completed entries need no write access to cache locks.
    if entry.exists():
        _validate_sources(plan, config)
        cached = _cached(entry, plan["cache_key"], plan["request"]["sequence"])
        return _publication_result(plan, entry, cached)
    if not os.access(config.cache, os.W_OK):
        raise ConfigPreflightError(f"MSA cache must be writable for publication/locking: {config.cache}")
    namespace.mkdir(exist_ok=True)
    _sync_directory(config.cache)
    with os.fdopen(os.open(namespace / f"{plan['cache_key']}.lock", os.O_RDONLY | os.O_CREAT, 0o666)) as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"state": "running", "result": {**plan["preview"], "status": "running",
                    "ownership": str(namespace / f".{plan['cache_key']}-attempt"),
                    "waiting": "another cache owner is advancing this request"}}
        return _advance_locked(plan, config, namespace)


def prepare_target_msa(
    target: TargetConfig, *, config: MsaConfig, cluster: ClusterConfig,
    output: Path, dry_run: bool = False,
) -> dict:
    """Synchronous CLI compatibility around the durable nonblocking interface."""
    plan = plan_target_msa(target, config=config, cluster=cluster, output=output)
    if dry_run:
        return plan["preview"]
    while True:
        outcome = advance_target_msa(plan)
        if outcome["state"] == "completed":
            return outcome["result"]
        if outcome["state"] != "running":
            raise ConfigPreflightError(outcome["result"]["error"])
        time.sleep(1)
