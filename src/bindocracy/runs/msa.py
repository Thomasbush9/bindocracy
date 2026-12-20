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
import re
import shlex
import shutil
import subprocess
import tempfile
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


def _job_result(job_id: str) -> dict:
    # sbatch --wait may report exit zero even when Slurm terminated the job.
    # Reuse the bounded scheduler transport, but require positive completion
    # evidence for this allocation rather than accepting leftover search files.
    from bindocracy.campaign.control import CampaignError, Slurm

    if re.fullmatch(r"[1-9][0-9]*", job_id) is None:
        raise ConfigPreflightError(f"Unrecognized sbatch reply; search outcome unknown: {job_id!r}")
    try:
        output = Slurm(run=subprocess.run, timeout=30)._call([
            "sacct", "--allocations", "--noheader", "--parsable2", "--jobs", job_id,
            "--format=JobIDRaw,State%64,ExitCode",
        ])
    except CampaignError as error:
        raise ConfigPreflightError(f"Cannot confirm MSA job {job_id} completed: {error}") from error
    for line in output.splitlines():
        fields = line.strip().split("|")
        if len(fields) >= 3 and fields[0] == job_id:
            return {"state": fields[1].split()[0].rstrip("+"), "exit_code": fields[2]}
    return {"state": "UNKNOWN", "exit_code": None}


def prepare_target_msa(
    target: TargetConfig, *, config: MsaConfig, cluster: ClusterConfig,
    output: Path, dry_run: bool = False,
) -> dict:
    """Run only an uncached search; an existing validated alignment is never replaced."""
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
    receipt = entry / "preparation.json"
    sidecar = output.with_suffix(output.suffix + ".json")
    result = {"status": "planned", "output": str(output), "cache_key": key,
              "provenance": None, "job_id": None, "log": None,
              "sequences": None, "unique_sequences": None}

    if output.exists():
        info = _alignment_info(output, sequence)
        if sidecar.exists():
            previous = json.loads(sidecar.read_text())
            if previous.get("cache_key") != key:
                raise ConfigPreflightError("Existing MSA used different search assets/settings; choose a new --output path")
            if previous.get("alignment") != digest_of(output).model_dump(mode="json"):
                raise ConfigPreflightError(f"Existing MSA changed since publication: {output}")
            result.update(provenance=previous.get("provenance"), job_id=previous.get("job_id"))
        else:
            result.update(cache_key=None)  # imported alignment: do not invent search provenance
        return {**result, **info, "status": "reused", "reuse": "existing alignment"}
    if sidecar.exists():
        raise ConfigPreflightError(f"MSA receipt exists without its alignment: {sidecar}; choose a new --output path")

    def publish_cached(cached: dict, *, created: bool = False) -> dict:
        if read_single_fasta(target.sequence_fasta) != sequence:
            raise ConfigPreflightError("Target FASTA changed during MSA preparation; not publishing")
        if output.exists():
            _alignment_info(output, sequence)
            previous = json.loads(sidecar.read_text()) if sidecar.exists() else {}
            if (previous.get("cache_key") != key
                    or previous.get("alignment") != digest_of(output).model_dump(mode="json")):
                raise ConfigPreflightError(f"Another process created {output}; refusing to replace it")
        else:
            _publish_alignment(entry / "target.a3m", output)
            write_json_atomic(sidecar, {"cache_key": key, "provenance": str(receipt),
                                       "job_id": cached["job_id"],
                                       "alignment": digest_of(output).model_dump(mode="json")})
        return {**result, "status": "completed" if created else "reused",
                "reuse": None if created else "shared cache",
                "provenance": str(receipt), "job_id": cached["job_id"], "log": cached["log"],
                "sequences": cached["sequences"], "unique_sequences": cached["unique_sequences"]}

    # Completed entries are immutable: a cache hit does not need write permission
    # on another user's lock file or the shared cache itself.
    if receipt.is_file():
        cached = _cached(entry, key, sequence)
        if dry_run:
            return {**result, "reuse": "shared cache", "provenance": str(receipt),
                    "sequences": cached["sequences"], "unique_sequences": cached["unique_sequences"]}
        return publish_cached(cached)
    if dry_run:
        return {**result, "reuse": None}
    if not os.access(config.cache, os.W_OK):
        raise ConfigPreflightError(f"MSA cache must be writable for publication/locking: {config.cache}")
    namespace.mkdir(exist_ok=True)
    with os.fdopen(os.open(namespace / f"{key}.lock", os.O_RDONLY | os.O_CREAT, 0o666)) as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        created = False
        if not entry.exists():
            runtime = next((value for name in ("singularity", "apptainer")
                            if (value := shutil.which(name))), None) if config.runtime == "auto" else shutil.which(config.runtime)
            if runtime is None or shutil.which("sbatch") is None or shutil.which("sacct") is None:
                raise ConfigPreflightError("MSA generation requires sbatch, sacct and the selected Singularity/Apptainer runtime")
            attempt = Path(tempfile.mkdtemp(prefix=f".{key[:12]}-", dir=namespace))
            fasta = attempt / "target.fasta"
            fasta.write_text(f">target\n{sequence}\n")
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
            submit = ["sbatch", "--wait", "--parsable", "--export=ALL", "--job-name=bindocracy-msa",
                      f"--account={cluster.account}", f"--partition={cluster.default_partition}",
                      "--gres=gpu:1", f"--cpus-per-task={config.resources.cpus}",
                      f"--mem={config.resources.memory_gb}G", f"--time={config.resources.walltime}",
                      f"--output={log}", f"--error={log}", f"--chdir={attempt}", str(script)]
            provenance = {"schema_version": 1, "status": "submitted", "cache_key": key,
                          "request": request, "config": config.model_dump(mode="json"),
                          "command": argv, "submission": submit, "source": "ProtForge workflow/rules/msa.smk:run_colabfold_search",
                          "identity_method": "container/database paths, sizes and mtimes; not full content hashes",
                          "input": digest_of(fasta).model_dump(mode="json"), "log": str(log)}
            record = attempt / "preparation.json"
            write_json_atomic(record, provenance)
            completed = subprocess.run(submit, capture_output=True, text=True, check=False)
            provenance.update(returncode=completed.returncode, stdout=completed.stdout.strip(),
                              stderr=completed.stderr.strip(), job_id=completed.stdout.strip())
            provenance["status"] = "failed"
            write_json_atomic(record, provenance)
            if completed.returncode:
                raise ConfigPreflightError(f"MSA search failed (exit {completed.returncode}); see {log}: {completed.stderr.strip()}")
            provenance["scheduler"] = _job_result(provenance["job_id"])
            write_json_atomic(record, provenance)
            if provenance["scheduler"] != {"state": "COMPLETED", "exit_code": "0:0"}:
                state = provenance["scheduler"]
                raise ConfigPreflightError(
                    f"MSA job {provenance['job_id']}: Slurm {state['state']} "
                    f"(exit {state['exit_code']}); no alignment published; see {log}"
                )
            # MMseqs intermediate databases also end in .a3m, but are not final
            # FASTA alignments and must never be accepted as search results.
            outputs = [path for path in work.glob("*.a3m")
                       if not path.with_suffix(".a3m.dbtype").exists()
                       and not path.with_suffix(".a3m.index").exists()]
            if len(outputs) != 1:
                raise ConfigPreflightError(f"MSA search must produce exactly one A3M; found {len(outputs)}; see {log}")
            info = _alignment_info(outputs[0], sequence)
            if read_single_fasta(target.sequence_fasta) != sequence or _request(sequence, config)[0] != key:
                raise ConfigPreflightError(f"Target or MSA search assets changed during generation; not publishing; see {log}")
            alignment = attempt / "target.a3m"
            shutil.move(outputs[0], alignment)
            shutil.rmtree(work)
            provenance.update(status="completed", **info)
            # The entry will move; record the published identity, not temporary paths.
            provenance["alignment"] = digest_of(alignment, uri=str(entry / "target.a3m")).model_dump(mode="json")
            provenance["log"] = str(entry / "search.log")
            provenance["input"] = digest_of(fasta, uri=str(entry / "target.fasta")).model_dump(mode="json")
            write_json_atomic(record, provenance)
            # Inherit the supplied cache's access policy, not mkdtemp's private
            # staging mode. Individual files still respect the user's umask.
            attempt.chmod(config.cache.stat().st_mode & 0o777)
            publish_directory(attempt, entry)
            created = True
        return publish_cached(_cached(entry, key, sequence), created=created)
