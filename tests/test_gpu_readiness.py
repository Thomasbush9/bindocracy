"""GPU checks use a synthetic scheduler boundary here, never a real container/GPU."""
import asyncio
import hashlib
import io
import json
import subprocess
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest
from typer.testing import CliRunner

from bindocracy import __version__
from bindocracy.cli import app
from bindocracy.onboarding.project import load_project
from bindocracy.provisioning import gpu_test, readiness
from bindocracy.provisioning.catalog import catalog_report


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.delenv("SLURM_JOBID", raising=False)
    root = tmp_path / "new project"
    runner = CliRunner()
    response = runner.invoke(app, ["setup", "--project-dir", str(root), "--account", "lab",
                                  "--gpu-partition", "gpu", "--cpu-partition", "cpu", "--non-interactive"])
    assert response.exit_code == 0, response.output
    image = tmp_path / "chai.sif"
    image.write_bytes(bytes(32) + b"SIF_MAGIC\0fixture only")
    response = runner.invoke(app, ["tools", "link", "chai1-0.6.1", "--project", str(root),
                                  "--asset", f"image={image}"])
    assert response.exit_code == 0, response.output
    return root / "bindocracy.yaml"


def tool_row(project):
    return next(row for row in catalog_report(project)["tools"] if row["id"] == "chai1")


@pytest.fixture
def scheduler(monkeypatch):
    calls = []
    options = {"exit": 0, "platform": "gpu", "mutate": None, "timeout": False}
    monkeypatch.setattr(gpu_test.shutil, "which", lambda name: "/fake/" + name)

    class Process:
        returncode = None

        def __init__(self, command, **kwargs):
            self.command = command
            self.output = kwargs["stdout"]
            calls.append((command, kwargs))
            self.ran = False
            self.terminated = False

        def wait(self, timeout=None):
            if options["timeout"] and not self.terminated:
                raise subprocess.TimeoutExpired(self.command, timeout)
            if self.ran or self.terminated:
                return self.returncode
            self.ran = True
            path = Path(self.command[self.command.index("--request") + 1])
            digest = self.command[self.command.index("--request-sha256") + 1]
            with monkeypatch.context() as child:
                child.setenv("SLURM_JOB_ID", "9876")
                child.setenv("CUDA_VISIBLE_DEVICES", "2")
                if options.get("different_node"):
                    original_stat = Path.stat

                    class NodeStat:
                        def __init__(self, value):
                            self.value = value

                        def __getattr__(self, name):
                            value = getattr(self.value, name)
                            return value + 123 if name in {"st_dev", "st_ino"} else value

                    child.setattr(Path, "stat", lambda path, *a, **k: NodeStat(original_stat(path, *a, **k)))

                def run(command, **kwargs):
                    assert command[1:4] == ["exec", "--cleanenv", "--nv"]
                    assert command[-1] == "torch"
                    assert kwargs["env"]["SINGULARITYENV_CUDA_VISIBLE_DEVICES"] == "2"
                    assert kwargs["env"]["SINGULARITYENV_HF_HUB_OFFLINE"] == "1"
                    devices = [{"framework": "torch", "version": "fixture", "platform": options["platform"],
                                "device": "synthetic device, not qualified hardware"}]
                    return subprocess.CompletedProcess(command, options["exit"],
                        "BINDOCRACY_GPU_RESULT=" + json.dumps(devices) + "\n",
                        "fixture: CUDA driver incompatible" if options["exit"] else "")

                child.setattr(gpu_test.subprocess, "run", run)
                with io.StringIO() as log, redirect_stdout(log), redirect_stderr(log):
                    try:
                        self.returncode = gpu_test._worker(path, digest)
                    except ValueError as error:
                        print(error)
                        self.returncode = 2
                    finally:
                        self.output.write(log.getvalue().encode())
                        self.output.flush()
            if options["mutate"]:
                options["mutate"](path.parent / "result.json")
            return self.returncode

        def poll(self):
            return self.returncode

        def terminate(self):
            self.terminated = True
            self.returncode = -15

        def kill(self):
            self.returncode = -9

    monkeypatch.setattr(gpu_test.subprocess, "Popen", Process)
    return calls, options


def test_preview_is_read_only_and_does_not_submit(project, monkeypatch):
    monkeypatch.setattr(gpu_test.subprocess, "Popen", lambda *a, **k: pytest.fail("preview submitted"))
    before = project.read_bytes()
    response = CliRunner().invoke(app, ["--json", "tools", "test", "chai1", "--project", str(project)])
    assert response.exit_code == 0, response.output
    payload = json.loads(response.stdout)["result"]
    assert not payload["submitted"] and payload["plan"]["gpus"] == 1
    assert payload["plan"]["account"] == "lab" and payload["plan"]["partition"] == "gpu"
    assert "model inference" in payload["plan"]["scope"]
    assert not readiness.receipt_path(project, "chai1").parent.exists()
    assert project.read_bytes() == before
    assert tool_row(project)["status"] == "files valid"


def test_changed_tui_approval_is_rejected_before_submission(project, monkeypatch):
    plan = gpu_test.gpu_test_plan("chai1", project)
    plan["partition"] = "different"
    monkeypatch.setattr(gpu_test.subprocess, "Popen", lambda *a, **k: pytest.fail("must not submit"))
    result = CliRunner().invoke(app, ["tools", "test", "chai1", "--project", str(project), "--approve",
                                     "--expected-plan", gpu_test.plan_digest(plan)])
    assert result.exit_code == 2
    assert "changed after review" in result.output
    assert not readiness.receipt_path(project, "chai1").parent.exists()


def test_passed_runtime_receipt_does_not_qualify_models_or_recipes(project, scheduler, monkeypatch):
    calls, _ = scheduler
    monkeypatch.setenv("SRUN_PARTITION", "wrong")
    monkeypatch.setenv("SLURM_QOS", "cpu_qos")
    monkeypatch.setenv("SLURM_CONF", "/site/slurm.conf")
    response = CliRunner().invoke(app, ["--json", "tools", "test", "chai1", "--project", str(project), "--approve"])
    assert response.exit_code == 0, response.output
    result = json.loads(response.stdout)["result"]
    assert result["status"] == "passed" and not result["model_inference_qualified"]
    command, arguments = calls[0]
    for flag in ("--gpus=1", "--mem=8G", "--cpus-per-task=2", "--time=00:05:00", "--partition=gpu", "--account=lab"):
        assert flag in command
    assert "SRUN_PARTITION" not in arguments["env"] and "SLURM_QOS" not in arguments["env"]
    assert arguments["env"]["SLURM_CONF"] == "/site/slurm.conf"
    receipt = Path(result["receipt"])
    assert receipt.stat().st_mode & 0o077 == 0
    report = catalog_report(project)
    row = next(row for row in report["tools"] if row["id"] == "chai1")
    assert row["status"] == "GPU runtime OK" and row["runtime_qualified"]
    assert not row["model_inference_qualified"]
    assert all(not row["runtime_qualified"] for row in report["recipes"])
    assert row["readiness"]["details"]["slurm_job_id"] == "9876"


def test_shared_files_qualify_across_different_node_mount_identifiers(project, scheduler):
    scheduler[1]["different_node"] = True
    result = gpu_test.run_gpu_test(gpu_test.gpu_test_plan("chai1", project))
    assert result["status"] == "passed"
    assert tool_row(project)["runtime_qualified"]


@pytest.mark.parametrize("change", ["image", "cluster", "version", "registration", "receipt", "missing-image"])
def test_changes_invalidate_past_success(project, scheduler, monkeypatch, change):
    gpu_test.run_gpu_test(gpu_test.gpu_test_plan("chai1", project))
    current, _ = load_project(project)
    if change == "image":
        Path(current.tools["chai1"]["runtime"]["container"]).write_bytes(bytes(32) + b"SIF_MAGIC\0changed")
    elif change == "missing-image":
        Path(current.tools["chai1"]["runtime"]["container"]).unlink()
    elif change == "version":
        monkeypatch.setattr(readiness, "__version__", "changed")
    elif change in {"cluster", "registration"}:
        import yaml
        data = yaml.safe_load(project.read_text())
        if change == "cluster":
            data["cluster"]["default_partition"] = "different"
        else:
            data["tools"]["chai1"]["runtime"]["scratch"] = "/tmp/different-work-root"
        project.write_text(yaml.safe_dump(data))
    else:
        readiness.receipt_path(project, "chai1").write_text("malformed")
    row = tool_row(project)
    assert not row["runtime_qualified"]
    assert row["status"] == ("invalid" if change == "missing-image" else "GPU test stale")


@pytest.mark.parametrize("failure", ["driver", "cpu", "identity", "version", "missing-result", "timeout", "cancel"])
def test_failed_retest_replaces_success_and_never_reports_green(project, scheduler, monkeypatch, failure):
    calls, options = scheduler
    gpu_test.run_gpu_test(gpu_test.gpu_test_plan("chai1", project))
    if failure == "driver":
        options["exit"] = 1
    elif failure == "cpu":
        options["platform"] = "cpu"
    elif failure == "timeout":
        options["timeout"] = True
    elif failure == "cancel":
        monkeypatch.setattr(gpu_test.subprocess, "Popen", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()))
    else:
        def mutate(path):
            if failure == "missing-result":
                path.unlink()
                return
            data = json.loads(path.read_text())
            data["request_id" if failure == "identity" else "bindocracy_version"] = "different"
            path.write_text(json.dumps(data))
        options["mutate"] = mutate
    with pytest.raises(ValueError, match="Log:"):
        gpu_test.run_gpu_test(gpu_test.gpu_test_plan("chai1", project))
    row = tool_row(project)
    assert not row["runtime_qualified"]
    assert row["status"] == ("GPU cancelled" if failure == "cancel" else "GPU failed")
    assert len(calls) == (1 if failure == "cancel" else 2)


@pytest.mark.parametrize("failure", ["missing-srun", "unregistered", "unsupported", "nested", "changed-preview"])
def test_preflight_refusals_never_submit(project, monkeypatch, failure):
    monkeypatch.setattr(gpu_test.subprocess, "Popen", lambda *a, **k: pytest.fail("must not submit"))
    plan = gpu_test.gpu_test_plan("chai1", project)
    if failure == "missing-srun":
        monkeypatch.setattr(gpu_test.shutil, "which", lambda name: None)
    elif failure == "nested":
        monkeypatch.setenv("SLURM_JOB_ID", "parent")
    else:
        monkeypatch.setattr(gpu_test.shutil, "which", lambda name: "/fake/srun")
    with pytest.raises(ValueError):
        if failure in {"unregistered", "unsupported"}:
            gpu_test.gpu_test_plan("boltzgen" if failure == "unregistered" else "function", project)
        else:
            if failure == "changed-preview":
                plan["partition"] = "different"
            gpu_test.run_gpu_test(plan)
    assert not readiness.receipt_path(project, "chai1").parent.exists()


def test_worker_refuses_changed_request_and_replay(project, scheduler, monkeypatch):
    result = gpu_test.run_gpu_test(gpu_test.gpu_test_plan("chai1", project))
    request = Path(result["request"])
    digest = hashlib.sha256(request.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="digest mismatch"):
        gpu_test._worker(request, "0" * 64)
    monkeypatch.setenv("SLURM_JOB_ID", "9876")
    with pytest.raises(FileExistsError):
        gpu_test._worker(request, digest)
    data = json.loads(request.read_text())
    data["plan"]["snapshot"]["bindocracy_version"] = "not-" + __version__
    request.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="changed after approval"):
        gpu_test._worker(request, hashlib.sha256(request.read_bytes()).hexdigest())


def test_tui_failed_retest_removes_previous_green_status(project, scheduler, monkeypatch):
    from test_setup_tui import press_button
    from textual.widgets import Checkbox, Static

    from bindocracy.provisioning import tui

    gpu_test.run_gpu_test(gpu_test.gpu_test_plan("chai1", project))
    scheduler[1]["exit"] = 1

    async def run_command(instance, command):
        return gpu_test.run_gpu_test(instance.gpu_plan)

    monkeypatch.setattr(tui.SetupApp, "_run_command", run_command)

    async def exercise():
        instance = tui.SetupApp(config=project)
        async with instance.run_test(size=(80, 24)) as pilot:
            await instance.select_tool("chai1")
            await press_button(instance, pilot, "gpu-test")
            instance.query_one("#gpu-approve", Checkbox).value = True
            await press_button(instance, pilot, "gpu-run")
            await instance.operation
            row = next(row for row in instance.report["tools"] if row["id"] == "chai1")
            assert row["status"] == "GPU failed" and not row["runtime_qualified"]
            assert "CUDA driver incompatible" in str(instance.query_one("#gpu-feedback", Static).render())
            assert not instance.query_one("#gpu-approve", Checkbox).value

    asyncio.run(exercise())


@pytest.mark.parametrize("size", [(80, 24), (120, 40)])
def test_tui_gpu_review_requires_approval_and_has_visible_controls(project, size, monkeypatch):
    from test_setup_tui import press_button
    from textual.widgets import Checkbox, Static

    from bindocracy.provisioning import tui

    async def exercise():
        instance = tui.SetupApp(config=project)
        async with instance.run_test(size=size) as pilot:
            await instance.select_tool("chai1")
            await pilot.pause()
            assert instance.query_one("#gpu-test").region.right <= size[0]
            await press_button(instance, pilot, "gpu-test")
            assert instance.step == "gpu"
            text = str(instance.query_one("#gpu-preview", Static).render())
            assert "lab/gpu" in text and "1 GPU, 2 CPUs, 8 GiB" in text
            assert "model inference" in text
            assert not instance.query_one("#gpu-approve", Checkbox).value
            await press_button(instance, pilot, "gpu-run")
            assert instance.operation is None
            assert "Approval required" in instance.status_text
            assert not readiness.receipt_path(project, "chai1").parent.exists()
            await press_button(instance, pilot, "back")
            assert instance.step == "browse"
            await instance.select_tool("boltzgen")
            await press_button(instance, pilot, "gpu-test")
            assert "not registered" in str(instance.query_one("#gpu-preview", Static).render())
            assert instance.query_one("#gpu-run").disabled

    asyncio.run(exercise())
