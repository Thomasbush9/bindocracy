"""Private snapshots and the fake srun boundary; no real scheduler or builds."""
import hashlib
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from bindocracy import __version__
from bindocracy.provisioning import compute, install
from bindocracy.provisioning.schema import Recipe


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.delenv("SLURM_JOBID", raising=False)
    monkeypatch.setattr(compute.shutil, "which", lambda name: "/fake/bin/srun")
    directory = tmp_path / "project with spaces"
    directory.mkdir()
    config = directory / "bindocracy.yaml"
    config.write_text(yaml.safe_dump({
        "schema_version": 1, "project_dir": str(directory), "images_dir": str(tmp_path / "images"),
        "cluster": {"executor": "slurm", "account": "workers", "default_partition": "gpu"},
        "site": {"controller": {"account": "controllers", "partition": "cpu", "cpus": 1,
                                "memory_gb": 2, "walltime": "00:10:00", "gpus": 0,
                                "constraint": "intel"},
                 "max_workers": 1, "max_total_gpus": 1, "worker_qos": "gpu_qos"},
        "resources": {"gpus": 1, "cpus": 4, "memory_gb": 32, "walltime": "00:30:00"},
        "tools": {},
    }))
    return config


@pytest.fixture
def recipe():
    return Recipe.model_validate({
        "schema_version": 1, "id": "compute-fixture", "version": "test-1", "tool": "boltzgen",
        "description": "CPU build boundary fixture",
        "license": {"name": "Fixture terms", "url": "https://example.invalid/terms",
                    "acceptance_required": True},
        "assets": [{"id": "image", "type": "build", "path": "image.sif",
                    "repository": "https://example.invalid/source.git", "revision": "a" * 40,
                    "definition": "container.def"}],
        "bindings": {"runtime.container": "image"},
    })


def invoke(recipe, project, **kwargs):
    args = {"project_path": project, "local_assets": {}, "text_settings": {}, "root": None,
            "accept_license": True, "builder": "apptainer", "fakeroot": True}
    args.update(kwargs)
    return compute.install_on_compute(recipe, **args)


def request_arguments(command):
    return (Path(command[command.index("--request") + 1]),
            command[command.index("--request-sha256") + 1])


def snapshot(project):
    paths = list((project.parent / ".bindocracy" / "installations").glob("*/request.json"))
    assert len(paths) == 1
    return paths[0]


def worker(monkeypatch, command):
    with monkeypatch.context() as child:
        child.setenv("SLURM_JOB_ID", "12345")
        return compute.main(command[command.index("--request"):])


@pytest.fixture
def provisioning(monkeypatch):
    calls = []

    def provision(recipe, **kwargs):
        assert os.environ.get("SLURM_JOB_ID") == "12345"
        calls.append((recipe, kwargs))
        return {"project": str(kwargs["project_path"]), "recipe": recipe.id,
                "version": recipe.version, "tool": recipe.tool, "mode": "install",
                "assets": {"image": str(kwargs["root"] or "/fixture") + "/image.sif"}}

    monkeypatch.setattr(compute, "provision", provision)
    return calls


@pytest.mark.parametrize("overrides,resources", [
    ({}, ["--cpus-per-task=8", "--mem=16G", "--time=02:00:00"]),
    ({"build_cpus": 12, "build_memory_gb": 32, "build_walltime": "04:30:00"},
     ["--cpus-per-task=12", "--mem=32G", "--time=04:30:00"]),
])
@pytest.mark.parametrize("user_environment", [False, True])
def test_cpu_allocation_uses_saved_controller_and_current_python(
    project, recipe, monkeypatch, provisioning, capsys, overrides, resources, user_environment,
):
    if user_environment:
        destination = project.parent / "config.yaml"
        project.rename(destination)
        project = destination
        monkeypatch.setenv("BINDOCRACY_CONFIG", str(project))
    monkeypatch.setenv("SLURM_QOS", "gpu_qos")
    monkeypatch.setenv("SLURM_GPUS_PER_TASK", "4")
    monkeypatch.setenv("SRUN_PARTITION", "gpu")
    monkeypatch.setenv("SBATCH_GRES", "gpu:4")
    monkeypatch.setenv("SLURM_CONF", "/site/slurm.conf")
    observed = []

    def run(command, **kwargs):
        observed.append(command)
        assert command[0] == "/fake/bin/srun"
        assert "--account=controllers" in command and "--partition=cpu" in command
        assert "--constraint=intel" in command
        assert all(value in command for value in ["--ntasks=1", "--nodes=1", *resources])
        assert not any(value.startswith(("--qos", "--gpus", "--gres")) for value in command)
        index = command.index("-m")
        assert command[index - 1] == str(Path(sys.executable).absolute())
        assert command[index + 1] == "bindocracy.provisioning.compute"
        assert kwargs["cwd"] == project.parent
        assert kwargs["stdin"] == subprocess.DEVNULL
        assert kwargs["stdout"] is sys.stderr and kwargs["stderr"] is sys.stderr
        assert not kwargs["check"] and "shell" not in kwargs
        assert not ({"SLURM_QOS", "SLURM_GPUS_PER_TASK", "SRUN_PARTITION", "SBATCH_GRES"} & kwargs["env"].keys())
        assert kwargs["env"]["SLURM_CONF"] == "/site/slurm.conf"
        return subprocess.CompletedProcess(command, worker(monkeypatch, command))

    monkeypatch.setattr(compute.subprocess, "run", run)
    before = project.read_bytes()
    result = invoke(recipe, project, **overrides)
    assert len(observed) == 1 and len(provisioning) == 1
    request_path = Path(result["compute"]["request"])
    assert request_path == snapshot(project)
    assert stat.S_IMODE(request_path.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(request_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(Path(result["compute"]["result"]).stat().st_mode) == 0o600
    request = json.loads(request_path.read_bytes())
    assert request["recipe"] == recipe.model_dump(mode="json")
    assert request["bindocracy_version"] == result["compute"]["bindocracy_version"] == __version__
    assert request["allow_build"] is True
    assert result["compute"]["slurm_job_id"] == "12345"
    assert provisioning[0][1]["allow_build"] is True
    assert "local_build" not in provisioning[0][1]
    assert project.read_bytes() == before
    output = capsys.readouterr()
    assert not output.out and str(request_path) in output.err
    assert result["compute"]["result"] in output.err


@pytest.mark.parametrize("replace", [False, True])
def test_worker_forwards_canonical_assets_settings_and_build_options(
    project, recipe, tmp_path, monkeypatch, provisioning, replace,
):
    data = recipe.model_dump(mode="json")
    data["tool"] = "rfd4_proteina"
    data["assets"].append({"id": "checkpoints", "type": "local", "kind": "directory"})
    data["bindings"]["runtime.checkpoint_dir"] = "checkpoints"
    recipe = Recipe.model_validate(data)
    checkpoints = tmp_path / "checkpoints with spaces"
    checkpoints.mkdir()
    root = tmp_path / "managed images"
    monkeypatch.chdir(tmp_path)

    def run(command, **kwargs):
        return subprocess.CompletedProcess(command, worker(monkeypatch, command))

    monkeypatch.setattr(compute.subprocess, "run", run)
    settings = {"runtime.checkpoint_revision": "reviewed release; not a shell command"}
    invoke(recipe, project, root=Path("managed images"),
           local_assets={"checkpoints": Path("checkpoints with spaces")}, text_settings=settings, replace=replace)
    observed_recipe, args = provisioning[0]
    assert observed_recipe == recipe
    assert args == {"project_path": project, "root": root, "local_assets": {"checkpoints": checkpoints},
                    "text_settings": settings, "accept_license": True, "allow_build": True,
                    "builder": "apptainer", "fakeroot": True, "replace": replace}


@pytest.mark.parametrize("changes", [
    {"accept_license": False}, {"builder": "sudo apptainer"}, {"fakeroot": "yes"},
    {"build_cpus": 0}, {"build_cpus": True}, {"build_memory_gb": -1},
    {"build_walltime": "00:00:00"}, {"build_walltime": "02:00:00; echo injected"},
    {"text_settings": {"runtime.container": "/unapproved/image.sif"}},
    {"local_assets": {"unknown": Path("/tmp")}},
])
def test_invalid_approval_resources_or_arguments_never_submit(project, recipe, monkeypatch, changes):
    monkeypatch.setattr(compute.subprocess, "run", lambda *args, **kwargs: pytest.fail("must not submit"))
    with pytest.raises(ValueError):
        invoke(recipe, project, **changes)
    assert not (project.parent / ".bindocracy" / "installations").exists()


def test_missing_srun_never_falls_back_to_local_build(project, recipe, monkeypatch, provisioning):
    monkeypatch.setattr(compute.shutil, "which", lambda name: None)
    monkeypatch.setattr(compute.subprocess, "run", lambda *args, **kwargs: pytest.fail("must not submit"))
    with pytest.raises(ValueError, match="srun is unavailable.*No local build"):
        invoke(recipe, project)
    assert not provisioning and not (project.parent / ".bindocracy").exists()


def test_parent_refuses_nested_allocation(project, recipe, monkeypatch, provisioning):
    monkeypatch.setenv("SLURM_JOB_ID", "existing-allocation")
    monkeypatch.setattr(compute.subprocess, "run", lambda *args, **kwargs: pytest.fail("must not submit"))
    with pytest.raises(ValueError, match="outside a Slurm allocation"):
        invoke(recipe, project)
    assert not provisioning


@pytest.mark.parametrize("failure", ["missing", "nonzero", "launch", "cancel"])
def test_submission_failure_retains_request_without_local_provisioning(
    project, recipe, monkeypatch, provisioning, failure,
):
    def run(command, **kwargs):
        if failure == "launch":
            raise OSError("scheduler unavailable")
        if failure == "cancel":
            raise KeyboardInterrupt()
        return subprocess.CompletedProcess(command, 7 if failure == "nonzero" else 0)

    monkeypatch.setattr(compute.subprocess, "run", run)
    before = project.read_bytes()
    with pytest.raises(KeyboardInterrupt if failure == "cancel" else ValueError):
        invoke(recipe, project)
    request = snapshot(project)
    assert not request.with_name("result.json").exists()
    assert not provisioning and project.read_bytes() == before


def test_missing_worker_result_includes_actual_build_log(project, recipe, monkeypatch):
    def run(command, **kwargs):
        request, _ = request_arguments(command)
        request.with_name("build.log").write_text("slurmstepd: error: Detected oom_kill event\n")
        return subprocess.CompletedProcess(command, 137)

    monkeypatch.setattr(compute.subprocess, "run", run)
    with pytest.raises(ValueError, match="Detected oom_kill event"):
        invoke(recipe, project)


@pytest.mark.parametrize("failure", [ValueError("build failed"), subprocess.CalledProcessError(9, ["apptainer", "build"]), KeyboardInterrupt()])
def test_worker_failure_is_structured_and_never_registers(project, recipe, monkeypatch, failure):
    def build(*args, **kwargs):
        assert os.environ.get("SLURM_JOB_ID") == "12345"
        raise failure

    monkeypatch.setattr(install, "build", build)
    monkeypatch.setattr(install, "_register", lambda *args, **kwargs: pytest.fail("must not register"))
    monkeypatch.setattr(compute.subprocess, "run", lambda command, **kwargs:
                        subprocess.CompletedProcess(command, worker(monkeypatch, command)))
    before = project.read_bytes()
    with pytest.raises(ValueError, match="Compute installation failed"):
        invoke(recipe, project)
    result = json.loads(snapshot(project).with_name("result.json").read_text())
    assert result["status"] == "failed" and result["value"] is None
    assert type(failure).__name__ in result["error"]
    assert project.read_bytes() == before


@pytest.mark.parametrize("mutation,match", [
    ("version", "version mismatch"), ("identity", "identity mismatch"),
    ("digest", "digest mismatch"), ("relative", "canonical absolute"),
    ("unknown", "Extra inputs"), ("approval", "Explicit source-build approval"),
    ("numeric-approval", "Explicit source-build approval"), ("outside", "Slurm allocation"),
])
def test_worker_rejects_changed_or_invalid_snapshot_before_provisioning(
    project, recipe, monkeypatch, provisioning, mutation, match,
):
    def run(command, **kwargs):
        request_path, _ = request_arguments(command)
        data = json.loads(request_path.read_text())
        if mutation == "version":
            data["bindocracy_version"] = "not-the-installed-version"
        elif mutation == "identity":
            data["request_id"] = "build-other"
        elif mutation == "relative":
            data["project_path"] = "bindocracy.yaml"
        elif mutation == "unknown":
            data["local_build"] = True
        elif mutation in {"approval", "numeric-approval"}:
            data["allow_build"] = False if mutation == "approval" else 1
        else:
            data["recipe"]["description"] = "changed after approval"
        request_path.write_text(json.dumps(data))
        if mutation != "digest":
            command = list(command)
            command[-1] = hashlib.sha256(request_path.read_bytes()).hexdigest()
        if mutation == "outside":
            returncode = compute.main(command[command.index("--request"):])
        else:
            returncode = worker(monkeypatch, command)
        result = json.loads(request_path.with_name("result.json").read_text())
        assert result["status"] == "failed" and match in result["error"]
        return subprocess.CompletedProcess(command, returncode)

    monkeypatch.setattr(compute.subprocess, "run", run)
    with pytest.raises(ValueError):
        invoke(recipe, project)
    assert not provisioning


@pytest.mark.parametrize("mutation", ["request_id", "request_sha256", "bindocracy_version", "receipt", "nonzero", "malformed"])
def test_parent_rejects_mismatched_or_unsuccessful_worker_result(
    project, recipe, monkeypatch, provisioning, mutation,
):
    def run(command, **kwargs):
        assert worker(monkeypatch, command) == 0
        request_path, _ = request_arguments(command)
        result_path = request_path.with_name("result.json")
        result = json.loads(result_path.read_text())
        if mutation == "request_sha256":
            result[mutation] = "0" * 64
        elif mutation in {"request_id", "bindocracy_version"}:
            result[mutation] = "different"
        elif mutation == "receipt":
            result["value"]["project"] = "/other/project/bindocracy.yaml"
        if mutation == "malformed":
            result_path.write_text("incomplete {")
        else:
            result_path.write_text(json.dumps(result))
        return subprocess.CompletedProcess(command, 8 if mutation == "nonzero" else 0)

    monkeypatch.setattr(compute.subprocess, "run", run)
    with pytest.raises(ValueError, match="mismatch|valid result|failed"):
        invoke(recipe, project)
    assert len(provisioning) == 1


def test_request_replay_never_rebuilds_or_overwrites_result(project, recipe, monkeypatch, provisioning):
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, worker(monkeypatch, command))

    monkeypatch.setattr(compute.subprocess, "run", run)
    result = invoke(recipe, project)
    result_path = Path(result["compute"]["result"])
    before = result_path.read_bytes()
    assert worker(monkeypatch, commands[0]) == 1
    assert result_path.read_bytes() == before and len(provisioning) == 1
    result_path.unlink()
    assert worker(monkeypatch, commands[0]) == 1
    assert not result_path.exists() and len(provisioning) == 1


@pytest.mark.parametrize("occupied", ["file", "symlink"])
def test_worker_never_overwrites_preexisting_result(project, recipe, tmp_path, monkeypatch, provisioning, occupied):
    protected = tmp_path / "user-data"
    protected.write_text("preserve me")

    def run(command, **kwargs):
        request_path, _ = request_arguments(command)
        result_path = request_path.with_name("result.json")
        if occupied == "symlink":
            result_path.symlink_to(protected)
        else:
            result_path.write_text("preserve me")
        assert worker(monkeypatch, command) == 1
        assert result_path.read_text() == "preserve me"
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr(compute.subprocess, "run", run)
    with pytest.raises(ValueError):
        invoke(recipe, project)
    assert protected.read_text() == "preserve me" and not provisioning


def test_snapshot_parent_symlink_is_not_followed(project, recipe, tmp_path, monkeypatch, provisioning):
    outside = tmp_path / "outside"
    outside.mkdir()
    (project.parent / ".bindocracy").symlink_to(outside, target_is_directory=True)
    monkeypatch.setattr(compute.subprocess, "run", lambda *args, **kwargs: pytest.fail("must not submit"))
    with pytest.raises(ValueError, match="real directory"):
        invoke(recipe, project)
    assert not list(outside.iterdir()) and not provisioning


def test_atomic_publication_refuses_existing_destination(tmp_path):
    path = tmp_path / "result.json"
    path.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        compute._publish(path, b"replacement")
    assert path.read_bytes() == b"original"
    assert not list(tmp_path.glob(".publish-*"))
