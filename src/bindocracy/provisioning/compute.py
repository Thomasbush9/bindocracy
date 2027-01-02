"""Blocking, explicitly approved source builds in a private CPU Slurm allocation."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from http.client import HTTPException
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import Field, ValidationError, field_validator, model_validator

from bindocracy import __version__
from bindocracy.config.models import slurm_walltime_seconds
from bindocracy.onboarding.project import CONFIG_NAME, load_project
from bindocracy.onboarding.templates import runtime_fields

from . import events
from .install import _check_asset, provision
from .schema import Recipe, RecipeModel


class _Request(RecipeModel):
    schema_version: Literal[1] = 1
    request_id: str = Field(pattern=r"^build-[A-Za-z0-9_-]+$")
    bindocracy_version: str = Field(min_length=1)
    recipe: Recipe
    project_path: str
    local_assets: dict[str, str]
    text_settings: dict[str, str]
    root: str | None
    accept_license: bool
    allow_build: Literal[True]
    builder: Literal["singularity", "apptainer"]
    fakeroot: bool
    replace: bool = False
    build_cpus: int = Field(gt=0)
    build_memory_gb: int = Field(gt=0)
    build_walltime: str

    @field_validator("project_path", "root")
    @classmethod
    def absolute_path(cls, value: str | None) -> str | None:
        if value is not None and (not value or "\0" in value or not Path(value).is_absolute()
                                  or str(Path(value).resolve()) != value):
            raise ValueError("Snapshot paths must be canonical absolute paths")
        return value

    @field_validator("local_assets")
    @classmethod
    def absolute_assets(cls, values: dict[str, str]) -> dict[str, str]:
        for value in values.values():
            cls.absolute_path(value)
        return values

    @field_validator("allow_build", mode="before")
    @classmethod
    def explicit_build_approval(cls, value: bool) -> bool:
        if value is not True:
            raise ValueError("Explicit source-build approval must be true")
        return value

    @field_validator("build_walltime")
    @classmethod
    def positive_walltime(cls, value: str) -> str:
        if slurm_walltime_seconds(value) <= 0:
            raise ValueError("Build walltime must be positive")
        return value

    @model_validator(mode="after")
    def approved_build(self) -> _Request:
        if not any(asset.type == "build" for asset in self.recipe.assets):
            raise ValueError("Compute installation requires a source-build recipe")
        if self.recipe.license.acceptance_required and not self.accept_license:
            raise ValueError("License acceptance required; review the terms and pass --accept-license")
        required = {asset.id for asset in self.recipe.assets if asset.type == "local"}
        if set(self.local_assets) != required:
            raise ValueError("Supply exactly the recipe's declared local asset IDs")
        fields = {field.path: field for field in runtime_fields(self.recipe.tool)}
        if any(key not in fields or fields[key].kind != "text" for key in self.text_settings):
            raise ValueError("--set accepts only declared plugin runtime text settings")
        return self


class _Result(RecipeModel):
    schema_version: Literal[1] = 1
    request_id: str
    request_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    bindocracy_version: str
    slurm_job_id: str | None
    status: Literal["succeeded", "failed"]
    value: dict | None = None
    error: str | None = None

    @model_validator(mode="after")
    def complete(self) -> _Result:
        if self.status == "succeeded":
            if self.value is None or self.error is not None or not self.slurm_job_id:
                raise ValueError("Incomplete successful compute result")
        elif self.value is not None or not self.error:
            raise ValueError("Incomplete failed compute result")
        return self


def _publish(path: Path, data: bytes) -> None:
    """Publish complete private bytes atomically, without replacing any path."""
    descriptor, name = tempfile.mkstemp(prefix=".publish-", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _private_bytes(path: Path, *, max_bytes: int | None = None) -> bytes:
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as stream:
        info = os.fstat(stream.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or info.st_mode & 0o077):
            raise ValueError("Snapshot files must be private regular files owned by the current user")
        data = stream.read() if max_bytes is None else stream.read(max_bytes + 1)
        if max_bytes is not None and len(data) > max_bytes:
            raise ValueError("Snapshot file exceeds the supported size")
        return data


def _snapshot_directory(request_path: Path) -> Path:
    directory = request_path.parent
    if (not request_path.is_absolute() or request_path.name != "request.json"
            or directory.resolve() != directory
            or directory.parent.name != "installations"
            or directory.parent.parent.name != ".bindocracy"
            or not re.fullmatch(r"build-[A-Za-z0-9_-]+", directory.name)):
        raise ValueError("Expected an absolute private installation request path")
    info = directory.stat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("Installation snapshot directory must be private and owned by the current user")
    return directory


def _build_log_tail(directory: Path) -> str:
    path = directory / "build.log"
    try:
        with path.open("rb") as stream:
            stream.seek(max(0, os.fstat(stream.fileno()).st_size - 4096))
            return "\nBuild log tail:\n" + stream.read().decode(errors="replace")
    except OSError:
        return ""


def _paths(directory: Path) -> str:
    return (f"Request: {directory / 'request.json'}; result: {directory / 'result.json'}; "
            f"build log: {directory / 'build.log'}")


def _error_text(error: BaseException) -> str:
    # Pydantic normally echoes input values, including potentially sensitive settings.
    if isinstance(error, ValidationError):
        return "Invalid installation snapshot: " + "; ".join(
            f"{'.'.join(map(str, item['loc']))}: {item['msg']}"
            for item in error.errors(include_input=False, include_context=False)
        )
    return f"{type(error).__name__}: {error}"


def _worker(request_path: Path, request_sha256: str) -> int:
    """Consume one snapshot once. A failed or interrupted request is never replayed."""
    directory = _snapshot_directory(request_path)
    if not re.fullmatch(r"[a-f0-9]{64}", request_sha256):
        raise ValueError("Invalid installation request digest")
    result_path = directory / "result.json"
    if os.path.lexists(result_path):
        raise FileExistsError(f"Installation result already exists; nothing overwritten. {_paths(directory)}")
    descriptor = os.open(directory / "worker.lock", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    os.close(descriptor)
    result = {"schema_version": 1, "request_id": directory.name,
              "request_sha256": request_sha256, "bindocracy_version": __version__,
              "slurm_job_id": os.environ.get("SLURM_JOB_ID") or os.environ.get("SLURM_JOBID")}
    exit_code = 1
    try:
        if not result["slurm_job_id"]:
            raise ValueError("Compute installation worker requires a Slurm allocation; no local fallback")
        events.emit("slurm", job=result["slurm_job_id"], state="running", node=os.uname().nodename)
        data = _private_bytes(request_path)
        if hashlib.sha256(data).hexdigest() != request_sha256:
            raise ValueError("Installation request digest mismatch; approved snapshot changed")
        request = _Request.model_validate_json(data)
        if request.request_id != directory.name:
            raise ValueError("Installation request identity mismatch")
        if request.bindocracy_version != __version__:
            raise ValueError("Installed Bindocracy version mismatch; submit again using the installed version")
        project, config = load_project(Path(request.project_path), validate_installation=False)
        from bindocracy.onboarding.environment import user_config_path

        if (config.resolve() != Path(request.project_path)
                or config.resolve() not in (project.project_dir.resolve() / CONFIG_NAME, user_config_path().resolve())
                or directory.parent.parent.parent != project.project_dir.resolve()):
            raise ValueError("Installation request does not belong to the saved project")
        value = provision(request.recipe, project_path=Path(request.project_path),
                          local_assets={key: Path(value) for key, value in request.local_assets.items()},
                          text_settings=request.text_settings,
                          root=Path(request.root) if request.root is not None else None,
                          accept_license=request.accept_license, allow_build=True,
                          builder=request.builder, fakeroot=request.fakeroot, replace=request.replace)
        result.update(status="succeeded", value=value, error=None)
        exit_code = 0
    except (OSError, ValueError, HTTPException, subprocess.SubprocessError, KeyboardInterrupt) as error:
        result.update(status="failed", value=None, error=_error_text(error))
        exit_code = 130 if isinstance(error, KeyboardInterrupt) else 1
        print(result["error"], file=sys.stderr, flush=True)
    _publish(result_path, (json.dumps(result, indent=2) + "\n").encode())
    print(_paths(directory), file=sys.stderr, flush=True)
    return exit_code


def install_on_compute(recipe: Recipe, *, project_path: Path, local_assets: dict[str, Path],
                       text_settings: dict[str, str], root: Path | None, accept_license: bool,
                       builder: str, fakeroot: bool, build_cpus: int = 8,
                       build_memory_gb: int = 16, build_walltime: str = "02:00:00",
                       replace: bool = False) -> dict:
    """Install a caller-approved source build; never build on the submit host.

    The caller must obtain explicit source-build approval before calling. License
    consent remains separate. The returned provisioning receipt gains ``compute``
    metadata; failures retain the private request/result for inspection.
    """
    if os.environ.get("SLURM_JOB_ID") or os.environ.get("SLURM_JOBID"):
        raise ValueError("Managed compute installation must start outside a Slurm allocation")
    srun = shutil.which("srun")
    if srun is None:
        raise ValueError("srun is unavailable; install from a Slurm submit host. No local build was attempted")
    project, config = load_project(project_path, validate_installation=False)
    config = config.resolve()
    from bindocracy.onboarding.environment import user_config_path

    if config not in (project.project_dir.resolve() / CONFIG_NAME, user_config_path().resolve()):
        raise ValueError("Install using the saved project or user environment configuration")
    project.require_execution()
    controller = project.site.controller
    if controller.gpus:
        raise ValueError("Compute installation requires a CPU-only site.controller")
    request = _Request.model_validate({
        "request_id": "build-pending", "bindocracy_version": __version__,
        "recipe": recipe.model_dump(mode="json"), "project_path": str(config),
        "local_assets": {key: str(value.expanduser().resolve()) for key, value in local_assets.items()},
        "text_settings": text_settings, "root": str(root.expanduser().resolve()) if root is not None else None,
        "accept_license": accept_license, "allow_build": True, "builder": builder, "fakeroot": fakeroot,
        "replace": replace,
        "build_cpus": build_cpus, "build_memory_gb": build_memory_gb, "build_walltime": build_walltime,
    })
    for asset in request.recipe.assets:
        if asset.type == "local":
            _check_asset(Path(request.local_assets[asset.id]), asset.kind)
    if request.root is not None and Path(request.root).exists() and not Path(request.root).is_dir():
        raise ValueError("Installation root must be a directory")
    parent = config.parent
    for part in (".bindocracy", "installations"):
        parent = parent / part
        parent.mkdir(mode=0o700, exist_ok=True)
        if parent.is_symlink() or not parent.is_dir():
            raise ValueError(f"Installation snapshot parent must be a real directory: {parent}")
    directory = Path(tempfile.mkdtemp(prefix="build-", dir=parent))
    request.request_id = directory.name
    request_path = directory / "request.json"
    result_path = directory / "result.json"
    data = (request.model_dump_json(indent=2) + "\n").encode()
    digest = hashlib.sha256(data).hexdigest()
    _publish(request_path, data)
    print(f"CPU source build: {controller.account}/{controller.partition}, {build_cpus} CPUs, "
          f"{build_memory_gb} GiB, {build_walltime}.\n{_paths(directory)}", file=sys.stderr, flush=True)
    # Do not inherit scheduler defaults that can silently request GPUs or a GPU QoS.
    client_settings = {"SLURM_CONF", "SLURM_CONF_SERVER", "SLURM_CONF_CACHE", "SLURM_CLUSTERS",
                       "SLURM_JWT", "SLURM_AUTH_SOCKET"}
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("SBATCH_", "SRUN_"))
           and (not key.startswith("SLURM_") or key in client_settings)}
    command = [str(Path(srun).absolute()), "--job-name=bindocracy-install", "--nodes=1", "--ntasks=1",
               f"--account={controller.account}", f"--partition={controller.partition}",
               f"--cpus-per-task={build_cpus}", f"--mem={build_memory_gb}G", f"--time={build_walltime}",
               *([f"--constraint={controller.constraint}"] if controller.constraint else []),
               f"--output={directory / 'build.log'}", f"--error={directory / 'build.log'}",
               "--export=ALL", str(Path(sys.executable).absolute()),
               "-m", "bindocracy.provisioning.compute", "--request", str(request_path),
               "--request-sha256", digest]
    try:
        with events.follow(directory / "build.log"):  # live remote log and progress for a supervising UI
            completed = subprocess.run(command, cwd=config.parent, env=env, stdin=subprocess.DEVNULL,
                                       stdout=sys.stderr, stderr=sys.stderr, check=False)
    except OSError as error:
        raise ValueError(f"Could not launch compute installation: {error}. {_paths(directory)}") from error
    except KeyboardInterrupt:
        print(f"Compute installation cancelled; inspect retained files. {_paths(directory)}", file=sys.stderr)
        raise
    try:
        result = _Result.model_validate_json(_private_bytes(result_path))
        if (result.request_id != request.request_id or result.request_sha256 != digest
                or result.bindocracy_version != __version__):
            raise ValueError("Compute result identity or Bindocracy version mismatch")
    except (OSError, ValueError) as error:
        raise ValueError(f"Compute installation exited {completed.returncode} without a valid result: "
                         f"{_error_text(error)}. {_paths(directory)}{_build_log_tail(directory)}") from error
    if completed.returncode != 0 or result.status != "succeeded":
        raise ValueError(f"Compute installation failed (exit {completed.returncode}): "
                         f"{result.error or 'worker did not complete successfully'}. "
                         f"{_paths(directory)}{_build_log_tail(directory)}")
    value = result.value
    assert value is not None
    if (value.get("project") != str(config) or value.get("recipe") != recipe.id
            or value.get("version") != recipe.version or value.get("tool") != recipe.tool):
        raise ValueError(f"Compute installation receipt identity mismatch. {_paths(directory)}")
    return {**value, "compute": {"request": str(request_path), "result": str(result_path),
                                "log": str(directory / "build.log"),
                                "bindocracy_version": __version__, "slurm_job_id": result.slurm_job_id,
                                "build_cpus": build_cpus, "build_memory_gb": build_memory_gb,
                                "build_walltime": build_walltime}}


def prepare_install_job(recipe: Recipe, *, project_path: Path, local_assets: dict[str, Path],
                        text_settings: dict[str, str], root: Path | None = None,
                        accept_license: bool = False, allow_build: bool = False,
                        builder: str = "singularity", fakeroot: bool = False,
                        build_cpus: int | None = None, build_memory_gb: int | None = None,
                        build_walltime: str | None = None, replace: bool = False) -> dict:
    """Freeze a bounded CPU installation, without probing or contacting Slurm.

    Unlike the interactive blocking adapter, this also bounds downloads and
    verification. The caller persists this plan and reserves its costs first.
    """
    from .resources import build_resources
    project, config = load_project(project_path, validate_installation=False)
    if recipe.license.acceptance_required and not accept_license:
        raise ValueError("License acceptance required: " + recipe.license.name)
    if any(asset.type == "build" for asset in recipe.assets) and not allow_build:
        raise ValueError("Explicit source build permission required")
    if builder not in {"singularity", "apptainer"}:
        raise ValueError("Unsupported container builder")
    project.require_execution()
    controller = project.site.controller
    if controller.gpus:
        raise ValueError("Installation controller must be CPU-only")
    resources = build_resources(recipe, cpus=build_cpus, memory_gb=build_memory_gb,
                                walltime=build_walltime)
    request_id = "install-" + uuid4().hex
    directory = config.resolve().parent / ".bindocracy" / "installations" / request_id
    plan = {
        "schema_version": 1, "request_id": request_id, "bindocracy_version": __version__,
        "directory": str(directory), "python": str(Path(sys.executable).absolute()),
        "recipe": recipe.model_dump(mode="json"), "project_path": str(config.resolve()),
        "local_assets": {key: str(value.resolve()) for key, value in local_assets.items()},
        "text_settings": text_settings, "root": str(root.resolve()) if root else None,
        "accept_license": accept_license, "allow_build": allow_build,
        "builder": builder, "fakeroot": fakeroot, "replace": replace,
        "resources": resources.model_dump(mode="json"),
        "controller": controller.model_dump(mode="json"),
        "costs": {"gpu_hours": 0.0,
                  "cpu_hours": resources.cpus * slurm_walltime_seconds(resources.walltime) / 3600},
    }
    plan["digest"] = _install_digest(plan)
    return plan


def _install_digest(plan: dict) -> str:
    return hashlib.sha256(json.dumps({k: v for k, v in plan.items() if k != "digest"},
                                    sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _install_plan(plan: dict) -> Path:
    if plan.get("digest") != _install_digest(plan) or plan.get("bindocracy_version") != __version__:
        raise ValueError("Installation plan identity/version changed")
    project, config = load_project(Path(plan["project_path"]), validate_installation=False)
    expected = config.resolve().parent / ".bindocracy" / "installations" / plan["request_id"]
    if (not re.fullmatch(r"install-[a-f0-9]{32}", plan["request_id"])
            or Path(plan["directory"]) != expected
            or config.resolve().parent != project.project_dir.resolve()):
        raise ValueError("Installation plan escapes its project")
    return expected


def advance_install_job(plan: dict, *, scheduler=None) -> dict:
    """Submit once, then reconcile exact scheduler ownership; never replay ambiguity."""
    import fcntl
    import shlex
    from datetime import UTC, datetime

    from bindocracy.campaign.control import _TERMINAL, CampaignError, Slurm, _atomic

    directory = _install_plan(plan)
    for parent in (directory.parent.parent, directory.parent, directory):
        if parent.is_symlink():
            raise ValueError("Installation journal cannot be a symlink")
        parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    scheduler = scheduler or Slurm(timeout=10)
    with (directory / "submission.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        journal_path = directory / "submission.json"
        request = directory / "request.json"
        result_path = directory / "result.json"
        if journal_path.exists():
            journal = json.loads(journal_path.read_text())
            if journal["digest"] != plan["digest"]:
                raise ValueError("Installation journal belongs to another plan")
        else:
            data = (json.dumps(plan, indent=2) + "\n").encode()
            if request.exists():
                if _private_bytes(request) != data:
                    raise ValueError("Unsubmitted installation request differs from its plan")
            else:
                _publish(request, data)
            journal = {"digest": plan["digest"], "tag": "bindocracy:" + plan["request_id"],
                       "created_at": datetime.now(UTC).isoformat(), "job_id": None, "state": "unknown"}
            controller, resources = plan["controller"], plan["resources"]
            script = directory / "install.sh"
            script.write_text("#!/bin/bash\nset -euo pipefail\nexec " + shlex.join([
                plan["python"], "-m", "bindocracy.provisioning.compute",
                "--durable-request", str(request), "--request-sha256", plan["digest"],
            ]) + "\n")
            script.chmod(0o700)
            _atomic(journal_path, journal)  # persist ownership before sbatch
            try:
                journal["job_id"] = scheduler.submit([
                    "--parsable", "--no-requeue", "--nodes=1", "--ntasks=1",
                    "--job-name=bindocracy-install", f"--comment={journal['tag']}",
                    f"--account={controller['account']}", f"--partition={controller['partition']}",
                    f"--cpus-per-task={resources['cpus']}", f"--mem={resources['memory_gb']}G",
                    f"--time={resources['walltime']}", "--export=ALL",
                    *([f"--constraint={controller['constraint']}"] if controller.get("constraint") else []),
                    f"--output={directory / 'build.log'}", f"--error={directory / 'build.log'}", str(script),
                ])
                journal["state"] = "running"
            except (CampaignError, OSError) as error:
                journal["error"] = str(error)
            _atomic(journal_path, journal)
        evidence = {"request": str(request), "digest": plan["digest"], "job_id": journal["job_id"],
                    "log": str(directory / "build.log"), "tag": journal["tag"]}
        if journal["state"] in {"completed", "failed"}:
            return {"state": journal["state"], "result": journal["result"]}
        try:
            matches = [row for row in scheduler.snapshot(journal["created_at"])
                       if row["tag"] == journal["tag"]]
        except (CampaignError, OSError) as error:
            return {"state": "unknown", "result": {**evidence, "error": str(error)}}
        if len(matches) != 1 or (journal["job_id"] and matches[0]["id"] != journal["job_id"]):
            return {"state": "unknown", "result": {**evidence, "error": "Installation ownership is unconfirmed; no resubmission"}}
        row = matches[0]
        journal["job_id"] = row["id"]
        evidence.update(job_id=row["id"], scheduler_state=row["state"])
        if row["state"] not in _TERMINAL:
            journal["state"] = "running"
            _atomic(journal_path, journal)
            return {"state": "running", "result": evidence}
        value = None
        if result_path.exists():
            value = json.loads(_private_bytes(result_path))
            if (value.get("digest") != plan["digest"] or value.get("job_id") != row["id"]):
                raise ValueError("Installation result identity mismatch")
        if row["state"] == "COMPLETED" and value is None:
            return {"state": "unknown", "result": {**evidence, "error": "Scheduler completed without installation receipt"}}
        succeeded = row["state"] == "COMPLETED" and value and value["state"] == "completed"
        journal.update(state="completed" if succeeded else "failed",
                       result={**evidence, "receipt": value,
                               "error": None if succeeded else (value or {}).get("error", "Installation job failed")})
        _atomic(journal_path, journal)
        return {"state": journal["state"], "result": journal["result"]}


def _durable_worker(request_path: Path, digest: str) -> int:
    from bindocracy.campaign.control import _atomic

    from .service import install_recipe
    plan = json.loads(_private_bytes(request_path))
    directory = _install_plan(plan)
    if request_path != directory / "request.json" or digest != plan["digest"]:
        raise ValueError("Installation request identity mismatch")
    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id:
        raise ValueError("Installation worker requires a CPU Slurm allocation")
    descriptor = os.open(directory / "worker.lock", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    os.close(descriptor)
    result = {"digest": digest, "job_id": job_id}
    try:
        value = install_recipe(
            Recipe.model_validate(plan["recipe"]), project_path=Path(plan["project_path"]),
            local_assets={key: Path(value) for key, value in plan["local_assets"].items()},
            text_settings=plan["text_settings"], root=Path(plan["root"]) if plan["root"] else None,
            accept_license=plan["accept_license"], allow_build=plan["allow_build"],
            builder=plan["builder"], fakeroot=plan["fakeroot"], local_build=True,
            replace=plan["replace"],
        )
        result.update(state="completed", value=value)
        exit_code = 0
    except (OSError, ValueError, HTTPException, subprocess.SubprocessError) as error:
        result.update(state="failed", error=_error_text(error))
        exit_code = 1
    _atomic(directory / "result.json", result)
    return exit_code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    requests = parser.add_mutually_exclusive_group(required=True)
    requests.add_argument("--request", type=Path)
    requests.add_argument("--durable-request", type=Path)
    parser.add_argument("--request-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        if args.durable_request is not None:
            return _durable_worker(args.durable_request, args.request_sha256)
        return _worker(args.request, args.request_sha256)
    except (OSError, ValueError) as error:
        print(_error_text(error), file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
