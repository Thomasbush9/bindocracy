"""Opt-in bounded GPU arithmetic, with private Slurm requests and durable receipts."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Annotated, Literal

import typer
from pydantic import Field

from bindocracy import __version__
from bindocracy.cli_output import emit, fail
from bindocracy.onboarding.project import load_project, validate_tool_settings
from bindocracy.onboarding.templates import lookup

from . import events
from .compute import _private_bytes, _publish
from .readiness import SCOPE, Receipt, receipt_path, save_receipt, snapshot
from .schema import RecipeModel

# The interpreters used by shipped images. Only compute frameworks are checked;
# imports alone, CUDA visibility and nvidia-smi are not successful GPU tests.
_PROFILES = {
    "rfd4_proteina": ("python", ("torch",)),
    "boltzgen": ("/opt/boltzgen-venv/bin/python", ("torch",)),
    "bindcraft2": ("/opt/bindcraft/.venv/bin/python", ("jax",)),
    "freebindcraft": ("bindcraft-python", ("jax",)),
    "genie3": ("/opt/conda/envs/genie3/bin/python", ("torch", "jax")),
    "mosaic": ("/opt/mosaic/.venv/bin/python", ("jax",)),
    "scorer": ("/opt/mosaic/.venv/bin/python", ("jax",)),
    "protein_hunter": ("/opt/conda/envs/proteinhunter/bin/python", ("torch",)),
    "proteina_complexa": ("/opt/proteina-complexa-venv/bin/python", ("torch",)),
    "pxdesign": ("/opt/conda/envs/pxdesign/bin/python", ("torch",)),
    "chai1": ("/opt/chai-venv/bin/python", ("torch",)),
    "af3": ("python", ("jax",)),
    "of3_upstream": ("python3", ("torch",)),
}

_PROBE = '''import json, sys
results = []
for framework in sys.argv[1:]:
    if framework == "torch":
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("Torch cannot use CUDA; check the image and host GPU driver")
        x = torch.ones((16, 16), device="cuda")
        y = x @ x
        torch.cuda.synchronize()
        if y.device.type != "cuda" or not bool((y == 16).all().item()):
            raise RuntimeError("Torch GPU arithmetic returned an incorrect result")
        results.append(dict(framework="torch", version=torch.__version__,
                            device=torch.cuda.get_device_name(0), platform="gpu"))
    elif framework == "jax":
        import jax
        import jax.numpy as jnp
        devices = jax.devices("gpu")
        if not devices:
            raise RuntimeError("JAX has no GPU backend; check CUDA plugins and the host driver")
        with jax.default_device(devices[0]):
            x = jnp.ones((16, 16))
            y = (x @ x).block_until_ready()
            if not bool(jnp.all(y == 16)):
                raise RuntimeError("JAX GPU arithmetic returned an incorrect result")
        results.append(dict(framework="jax", version=jax.__version__,
                            device=devices[0].device_kind, platform="gpu"))
print("BINDOCRACY_GPU_RESULT=" + json.dumps(results))
'''


class Plan(RecipeModel):
    tool: str
    project: str
    account: str
    partition: str
    qos: str | None
    gpus: Literal[1] = 1
    cpus: Literal[2] = 2
    memory_gb: Literal[8] = 8
    walltime: Literal["00:05:00"] = "00:05:00"
    client_timeout_seconds: Literal[360] = 360
    frameworks: list[str]
    snapshot: dict
    scope: Literal[SCOPE] = SCOPE


class Request(RecipeModel):
    request_id: str = Field(pattern=r"^gpu-[A-Za-z0-9_-]+$")
    plan: Plan


class Device(RecipeModel):
    framework: Literal["torch", "jax"]
    version: str = Field(min_length=1)
    device: str = Field(min_length=1)
    platform: Literal["gpu"]


class Result(RecipeModel):
    request_id: str
    request_sha256: str
    bindocracy_version: str
    slurm_job_id: str = Field(min_length=1)
    devices: list[Device]


def gpu_test_plan(tool: str, project_path: Path | None = None) -> dict:
    if tool not in _PROFILES:
        raise ValueError(f"No GPU runtime check is provided for {tool}; nothing submitted")
    project, config = load_project(project_path, validate_installation=False)
    if tool not in project.tools:
        raise ValueError(f"{tool} is not installed; use bindocracy tools install {tool} or tools link {tool} first")
    issues = validate_tool_settings(tool, project.tools[tool])
    if issues:
        raise ValueError("Fix this tool's installation first:\n" + "\n".join(issues))
    project.require_execution()
    if project.cluster.executor != "slurm":
        raise ValueError("GPU runtime tests currently require a Slurm project")
    if project.site.max_total_gpus < 1:
        raise ValueError("Project GPU ceiling is zero; allow one GPU before requesting a test")
    return Plan(tool=tool, project=str(config), account=project.cluster.account,
                partition=project.cluster.default_partition, qos=project.site.worker_qos,
                frameworks=list(_PROFILES[tool][1]), snapshot=snapshot(tool, project, config)).model_dump()


def plan_digest(plan: dict) -> str:
    """Bind a TUI approval to the exact reviewed plan without user copy/paste."""
    return hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()


def describe_plan(plan: dict) -> str:
    return (f"GPU runtime test: {plan['tool']} ({', '.join(plan['frameworks'])})\n"
            f"Slurm: {plan['account']}/{plan['partition']}; QoS: {plan['qos'] or 'cluster default'}\n"
            "1 GPU, 2 CPUs, 8 GiB, 5 minutes; client waits at most 6 minutes including queueing.\n"
            + SCOPE + "\nNo downloads, generation or campaign database writes.")


def _worker(path: Path, digest: str) -> int:
    directory = path.parent
    info = directory.stat()
    if (path.name != "request.json" or directory.resolve() != directory
            or not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077):
        raise ValueError("Expected a private absolute GPU test request directory")
    payload = _private_bytes(path)
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError("GPU test request digest mismatch")
    request = Request.model_validate_json(payload)
    if directory.name != request.request_id:
        raise ValueError("GPU test request identity mismatch")
    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id:
        raise ValueError("GPU checks must run inside the approved Slurm allocation")
    plan = request.plan
    if plan.model_dump() != gpu_test_plan(plan.tool, Path(plan.project)):
        raise ValueError("Project, assets or Bindocracy version changed after approval; preview again")
    with (directory / "worker.lock").open("x"):
        pass
    project, _ = load_project(Path(plan.project), validate_installation=False)
    settings = project.tools[plan.tool]
    runtime = shutil.which("singularity") or shutil.which("apptainer")
    if runtime is None:
        raise ValueError("Neither singularity nor apptainer is available on this compute node")
    interpreter, frameworks = _PROFILES[plan.tool]
    # No host Python paths, user container overrides, online weights or GPU
    # preallocation. Preserve only the allocation's actual GPU visibility.
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith(("SINGULARITYENV_", "APPTAINERENV_"))
                   and key not in {"SINGULARITY_BIND", "SINGULARITY_BINDPATH", "APPTAINER_BIND", "APPTAINER_BINDPATH"}}
    variables = {"PYTHONNOUSERSITE": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                 "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
    if "jax" in frameworks:
        variables["JAX_PLATFORMS"] = "cuda"
    devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    if devices is not None:
        variables["CUDA_VISIBLE_DEVICES"] = devices
    if plan.tool == "genie3" and lookup(settings, "runtime.jax_plugin_overlay"):
        from bindocracy.tools.genie3.launch import CONTAINER_PATH_TAIL
        variables.update({"PYTHONPATH": str(lookup(settings, "runtime.jax_plugin_overlay")),
                          "LD_LIBRARY_PATH": str(lookup(settings, "runtime.cudnn_overlay")),
                          "XLA_FLAGS": f"--xla_gpu_cuda_data_dir={lookup(settings, 'runtime.cuda_nvcc_overlay')}",
                          "PATH": f"{lookup(settings, 'runtime.cuda_nvcc_overlay')}/bin:{CONTAINER_PATH_TAIL}"})
    # Temporary node-local scratch is removed even on an ordinary probe failure.
    with tempfile.TemporaryDirectory(prefix="bindocracy-gpu-") as scratch:
        variables.update({"TMPDIR": scratch, "JAX_COMPILATION_CACHE_DIR": scratch})
        environment.update({"SINGULARITYENV_" + key: value for key, value in variables.items()})
        command = [runtime, "exec", "--cleanenv", "--nv", "--bind", f"{scratch}:{scratch}",
                   str(lookup(settings, "runtime.container")), interpreter, "-c", _PROBE, *frameworks]
        completed = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                   env=environment, timeout=240, check=False)
    print(completed.stdout, end="", flush=True)
    print(completed.stderr, end="", file=sys.stderr, flush=True)
    if completed.returncode:
        raise ValueError(f"Container GPU arithmetic failed (exit {completed.returncode}); see the GPU test log")
    rows = [line.removeprefix("BINDOCRACY_GPU_RESULT=") for line in completed.stdout.splitlines()
            if line.startswith("BINDOCRACY_GPU_RESULT=")]
    if len(rows) != 1:
        raise ValueError("Container did not return exactly one GPU arithmetic result")
    result = Result(request_id=request.request_id, request_sha256=digest, bindocracy_version=__version__,
                    slurm_job_id=job_id, devices=[Device.model_validate(item) for item in json.loads(rows[0])])
    if [device.framework for device in result.devices] != list(frameworks):
        raise ValueError("GPU result does not cover all required frameworks")
    _publish(directory / "result.json", result.model_dump_json().encode())
    return 0


def _log_tail(path: Path) -> str:
    with path.open("rb") as stream:
        stream.seek(max(0, os.fstat(stream.fileno()).st_size - 4096))
        return stream.read().decode(errors="replace")


def _interrupt(signum: int, frame: object) -> None:
    raise KeyboardInterrupt("GPU runtime test cancelled")


def run_gpu_test(plan_data: dict) -> dict:
    plan = Plan.model_validate(plan_data)
    if os.environ.get("SLURM_JOB_ID") or os.environ.get("SLURM_JOBID"):
        raise ValueError("Run tools test outside a Slurm allocation; no nested allocation submitted")
    srun = shutil.which("srun")
    if srun is None:
        raise ValueError("srun is unavailable; no local GPU test fallback")
    if plan.model_dump() != gpu_test_plan(plan.tool, Path(plan.project)):
        raise ValueError("Installation or resources changed after preview; preview again")
    latest = receipt_path(Path(plan.project), plan.tool)
    latest.parent.mkdir(parents=True, exist_ok=True)
    if latest.parent.resolve() != latest.parent:
        raise ValueError("GPU test directory must not contain symlinks")
    with (latest.parent / "test.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"A GPU test is already running for {plan.tool}") from error
        directory = Path(tempfile.mkdtemp(prefix="gpu-", dir=latest.parent))
        request = Request(request_id=directory.name, plan=plan)
        request_path = directory / "request.json"
        payload = request.model_dump_json().encode()
        _publish(request_path, payload)
        digest = hashlib.sha256(payload).hexdigest()
        log = directory / "test.log"
        receipt = Receipt(tool=plan.tool, status="running", snapshot=plan.snapshot,
                          message="GPU test requested; not yet verified. An interrupted test must be repeated.",
                          request=str(request_path), log=str(log))
        save_receipt(latest, receipt)
        command = [srun, f"--job-name=bindocracy-test-{plan.tool}", "--nodes=1", "--ntasks=1",
                   f"--account={plan.account}", f"--partition={plan.partition}", "--gpus=1",
                   "--cpus-per-task=2", "--mem=8G", "--time=00:05:00",
                   *([f"--qos={plan.qos}"] if plan.qos else []),
                   "--export=ALL", str(Path(sys.executable).absolute()), "-m",
                   "bindocracy.provisioning.gpu_test", "--request", str(request_path),
                   "--request-sha256", digest]
        environment = {key: value for key, value in os.environ.items()
                       if not key.startswith(("SBATCH_", "SRUN_", "SLURM_"))
                       or key in {"SLURM_CONF", "SLURM_CONF_SERVER", "SLURM_CLUSTERS"}}
        print(describe_plan(plan.model_dump()) + f"\nLog: {log}", file=sys.stderr, flush=True)
        old_handler = signal.signal(signal.SIGTERM, _interrupt)
        process = None
        try:
            with log.open("wb") as output, events.follow(log):
                process = subprocess.Popen(command, cwd=Path(plan.project).parent, env=environment,
                                           stdin=subprocess.DEVNULL, stdout=output, stderr=output)
                code = process.wait(timeout=plan.client_timeout_seconds)
            if code:
                raise ValueError(f"GPU test failed (exit {code}).\n{_log_tail(log)}")
            result = Result.model_validate_json(_private_bytes(directory / "result.json"))
            if (result.request_id != request.request_id or result.request_sha256 != digest
                    or result.bindocracy_version != __version__
                    or [device.framework for device in result.devices] != plan.frameworks):
                raise ValueError("GPU result identity, version or framework mismatch")
            if plan.model_dump() != gpu_test_plan(plan.tool, Path(plan.project)):
                raise ValueError("Installation or project changed during the GPU test; repeat it")
            receipt.status = "passed"
            receipt.message = "GPU runtime tested successfully."
            receipt.slurm_job_id = result.slurm_job_id
            receipt.devices = [device.model_dump() for device in result.devices]
        except (OSError, ValueError, subprocess.SubprocessError, KeyboardInterrupt) as error:
            receipt.status = "cancelled" if isinstance(error, KeyboardInterrupt) else "failed"
            receipt.message = f"{type(error).__name__}: {error}"
            raise ValueError(f"{receipt.message}\nLog: {log}\nReadiness receipt: {latest}") from error
        finally:
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            signal.signal(signal.SIGTERM, old_handler)
            save_receipt(latest, receipt)
    return {**receipt.model_dump(), "receipt": str(latest), "model_inference_qualified": False}


def tools_test(
    tool: Annotated[str, typer.Argument(help="Registered tool ID from tools catalog.")],
    project: Annotated[Path | None, typer.Option(help="Project directory or bindocracy.yaml.")] = None,
    approve: Annotated[bool, typer.Option("--approve", help="Explicitly submit the displayed bounded GPU test.")] = False,
    expected_plan: Annotated[str | None, typer.Option(hidden=True)] = None,
) -> None:
    """Preview an optional GPU runtime check; --approve submits one small Slurm job."""
    try:
        plan = gpu_test_plan(tool, project)
        if expected_plan is not None and plan_digest(plan) != expected_plan:
            raise ValueError("Installation or resources changed after review; preview and approve again")
        if not approve:
            emit({"submitted": False, "plan": plan}, text=describe_plan(plan)
                 + "\nNothing submitted. Add --approve to run this test.")
            return
        result = run_gpu_test(plan)
        emit(result, text=f"{tool}: GPU runtime OK. Slurm job {result['slurm_job_id']}.\n"
             + SCOPE + f"\nLog: {result['log']}\nReceipt: {result['receipt']}")
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        fail(error)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--request-sha256", required=True)
    args = parser.parse_args()
    try:
        return _worker(args.request, args.request_sha256)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
