"""Independent tiny child processes and fixture files; no model downloads or Slurm."""
from __future__ import annotations

import asyncio
import fcntl
import os
import signal
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import yaml
from test_provisioning import SIF
from test_provisioning import project as project  # noqa: PLC0414
from test_setup_tui import load_recipe, local_recipe, press_button, set_input
from test_weights import bundle
from textual.widgets import Checkbox, Collapsible, Input, Select, SelectionList, Static

from bindocracy.onboarding.project import load_project
from bindocracy.provisioning import install, tui, weights
from bindocracy.provisioning.batch import Batch, JobSpec


@pytest.fixture(autouse=True)
def isolated_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("BINDOCRACY_CONFIG", str(tmp_path / "user/config.yaml"))
    monkeypatch.setenv("BINDOCRACY_CACHE", str(tmp_path / "cache"))


def controlled_spec(tmp_path, name, *, fail=False):
    code = (
        "import json,signal,sys; "
        "signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGUSR1}); "
        f"print('ready:{name}', file=sys.stderr, flush=True); "
        "signal.sigwait({signal.SIGUSR1}); "
        + ("print(json.dumps({'ok':False,'error':{'message':'fixture failure'}}), "
           "file=sys.stderr, flush=True); sys.exit(7)" if fail else
           f"print(json.dumps({{'ok':True,'result':{{'name':{name!r}}}}}), flush=True)")
    )
    return JobSpec(name, name, (sys.executable, "-c", code), tmp_path / "config.yaml", "fixture")


def test_limit_changes_duplicates_and_mixed_results_are_independent(tmp_path):
    async def exercise():
        ready = {name: asyncio.Event() for name in ("bad", "second", "third", "fourth")}

        def changed(job):
            if any(f"ready:{job.spec.key}" in line for line in job.logs):
                ready[job.spec.key].set()

        queue = Batch(changed=changed)
        jobs = [queue.add(controlled_spec(tmp_path, name, fail=name == "bad")) for name in ready]
        with pytest.raises(ValueError, match="Already queued"):
            queue.add(jobs[0].spec)
        with pytest.raises(ValueError, match="between 1 and 32"):
            queue.start(0)
        assert all(job.process is None for job in jobs)
        try:
            queue.start(2)
            await asyncio.wait_for(asyncio.gather(ready["bad"].wait(), ready["second"].wait()), 5)
            assert [job.state for job in jobs] == ["running", "running", "queued", "queued"]
            queue.start(1)
            os.kill(jobs[0].process.pid, signal.SIGUSR1)
            await asyncio.wait_for(jobs[0].task, 5)
            assert jobs[0].state == "failed" and "fixture failure" in jobs[0].error
            assert jobs[2].process is None  # Lowering never cancels an existing job.
            queue.start(2)
            await asyncio.wait_for(ready["third"].wait(), 5)
            os.kill(jobs[2].process.pid, signal.SIGUSR1)
            await asyncio.wait_for(ready["fourth"].wait(), 5)
            for index in (1, 3):
                os.kill(jobs[index].process.pid, signal.SIGUSR1)
            await asyncio.wait_for(queue.wait(), 5)
            assert [job.state for job in jobs] == ["failed", "succeeded", "succeeded", "succeeded"]
            assert [job.result["name"] for job in jobs[1:]] == ["second", "third", "fourth"]
            assert all(f"ready:{job.spec.key}" in "".join(job.logs) for job in jobs)
        finally:
            await queue.close()

    asyncio.run(exercise())


def test_cancel_all_stops_descendants_and_never_launches_pending_work(tmp_path):
    marker = tmp_path / "owned-cleanup"
    child = (
        "import signal,sys; from pathlib import Path; "
        f"signal.signal(signal.SIGTERM, lambda *_: (Path({str(marker)!r}).write_text('cleaned'), sys.exit(0))); "
        "print('child ready', flush=True); signal.pause()"
    )
    parent = (
        "import subprocess,signal,sys; "
        f"p=subprocess.Popen([sys.executable, '-c', {child!r}], stdout=subprocess.PIPE, text=True); "
        "signal.signal(signal.SIGTERM, lambda *_: (p.wait(), sys.exit(143))); "
        "p.stdout.readline(); print('ready', file=sys.stderr, flush=True); signal.pause()"
    )

    async def exercise():
        ready = asyncio.Event()
        queue = Batch(changed=lambda job: ready.set() if job.logs else None)
        active = queue.add(JobSpec("owned", "owned", (sys.executable, "-c", parent), tmp_path, "fixture"))
        waiting = queue.add(controlled_spec(tmp_path, "waiting"))
        try:
            queue.start(1)
            await asyncio.wait_for(ready.wait(), 5)
            await asyncio.wait_for(queue.cancel_all(), 5)
            assert active.state == waiting.state == "cancelled"
            assert active.result is None and waiting.process is None
            assert marker.read_text() == "cleaned"
            with pytest.raises(ProcessLookupError):
                os.killpg(active.process.pid, 0)
        finally:
            await queue.close()

    asyncio.run(exercise())


def test_cancellation_during_spawn_cannot_report_success(tmp_path, monkeypatch):
    real_spawn = asyncio.create_subprocess_exec

    async def exercise():
        entered, release = asyncio.Event(), asyncio.Event()

        async def delayed_spawn(*args, **kwargs):
            entered.set()
            await release.wait()
            return await real_spawn(*args, **kwargs)

        monkeypatch.setattr(asyncio, "create_subprocess_exec", delayed_spawn)
        queue = Batch()
        job = queue.add(controlled_spec(tmp_path, "cancel-spawn"))
        try:
            queue.start(1)
            await asyncio.wait_for(entered.wait(), 5)
            cancellation = asyncio.create_task(queue.cancel(job))
            await asyncio.sleep(0)  # Dispatch cancellation before completing spawn.
            assert job.cancel_requested
            release.set()
            await asyncio.wait_for(cancellation, 5)
            assert job.state == "cancelled" and job.result is None
            assert job.process.returncode is not None
        finally:
            release.set()
            await queue.close()

    asyncio.run(exercise())


def test_cancel_after_command_before_validation_never_records_success(tmp_path):
    async def exercise():
        entered, release = asyncio.Event(), asyncio.Event()

        async def validate(job, result):
            entered.set()
            await release.wait()

        queue = Batch(validate=validate)
        job = queue.add(JobSpec("late", "late", (
            sys.executable, "-c", "print('{\"ok\":true,\"result\":{}}')"), tmp_path, "fixture"))
        try:
            queue.start(1)
            await asyncio.wait_for(entered.wait(), 5)
            cancellation = asyncio.create_task(queue.cancel(job))
            await asyncio.sleep(0)
            release.set()
            await asyncio.wait_for(cancellation, 5)
            assert job.state == "cancelled" and job.result is None
        finally:
            release.set()
            await queue.close()

    asyncio.run(exercise())


def test_disjoint_weights_overlap_and_shared_assets_are_reused(tmp_path, monkeypatch):
    root = tmp_path / "weights"
    rendezvous = threading.Barrier(2)
    calls = []
    mutex = threading.Lock()

    def download(asset, destination):
        if asset.path.endswith(("first.ckpt", "second.ckpt")):
            rendezvous.wait(timeout=5)  # A whole-library lock would prevent the second download.
        with mutex:
            calls.append(asset.path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"model-data")
        return asset.sha256

    monkeypatch.setattr(weights, "download", download)
    models = [bundle(paths=(f"boltz/{name}.ckpt", "boltz/shared.pkl")) for name in ("first", "second")]
    with ThreadPoolExecutor(2) as executor:
        futures = [executor.submit(weights.acquire_weights, model, root, accept_license=True) for model in models]
        results = [future.result(timeout=10) for future in futures]
    assert sorted(calls) == ["boltz/first.ckpt", "boltz/second.ckpt", "boltz/shared.pkl"]
    assert sum(result["downloaded"] for result in results) == 3
    assert sum(result["reused"] for result in results) == 1
    assert all(Path(result["receipt"]).is_file() for result in results)
    assert all(weights.weight_status(model, root) == "downloaded" for model in models)


def test_concurrent_registration_waits_and_merges_latest_project(project, tmp_path, monkeypatch):
    image = tmp_path / "model.sif"
    image.write_bytes(SIF)
    real_flock = fcntl.flock
    entered = threading.Barrier(3)

    def flock(fd, operation):
        if threading.current_thread() is not threading.main_thread():
            entered.wait(timeout=5)
        return real_flock(fd, operation)

    with ThreadPoolExecutor(2) as executor:
        with install._lock(project.parent, ".tools-install.lock"):
            monkeypatch.setattr(install.fcntl, "flock", flock)
            futures = [executor.submit(install._register, project, tool, {"runtime": {
                "container": str(image),
                **({"scratch": str(tmp_path / "scratch")} if tool == "chai1" else {}),
            }}) for tool in ("boltzgen", "chai1")]
            entered.wait(timeout=5)
            with pytest.raises(TimeoutError):
                futures[0].result(timeout=0.1)
        for future in futures:
            future.result(timeout=10)
    data = yaml.safe_load(project.read_text())
    assert set(data["tools"]) == {"boltzgen", "chai1"}
    assert all(data["tools"][tool]["runtime"]["container"] == str(image) for tool in data["tools"])
    assert data["cluster"]["account"] == "workers"


def test_real_cli_batch_registers_two_tools_and_preserves_success_after_failure(project, tmp_path):
    image = tmp_path / "model.sif"
    image.write_bytes(SIF)
    source = yaml.safe_load(local_recipe(tmp_path).read_text())

    async def exercise():
        queue = Batch()
        for tool in ("boltzgen", "chai1"):
            path = tmp_path / f"{tool}.yaml"
            path.write_text(yaml.safe_dump({**source, "id": f"unit-{tool}", "tool": tool}))
            command = (sys.executable, "-m", "bindocracy.cli", "--json", "tools", "install",
                       str(path), "--project", str(project), "--asset", f"image={image}")
            queue.add(JobSpec(tool, tool, command, project, tool))
        queue.add(JobSpec("bad", "bad recipe", (
            sys.executable, "-m", "bindocracy.cli", "--json", "tools", "install",
            str(tmp_path / "missing.yaml"), "--project", str(project)), project, "boltzgen"))
        try:
            queue.start(3)
            await asyncio.wait_for(queue.wait(), 15)
            assert [job.state for job in queue.jobs] == ["succeeded", "succeeded", "failed"]
            assert set(load_project(project)[0].tools) == {"boltzgen", "chai1"}
            assert all(Path(job.result["receipt"]).is_file() for job in queue.jobs[:2])
        finally:
            await queue.close()

    asyncio.run(exercise())


@pytest.mark.parametrize("size", [(80, 24), (120, 40)])
def test_tui_bulk_weight_review_preserves_individual_licenses_and_commands(project, tmp_path, size):
    async def exercise():
        app = tui.SetupApp(config=project)
        async with app.run_test(size=size) as pilot:
            await press_button(app, pilot, "weights")
            bulk = app.query_one("#weight-bulk", Collapsible)
            viewport = app.query_one("#weights-form").content_region
            assert bulk.region.y >= viewport.y
            assert bulk.region.y + bulk.region.height <= viewport.y + viewport.height
            await pilot.click("#weight-bulk CollapsibleTitle")
            assert not bulk.collapsed
            selection = app.query_one("#weight-selection", SelectionList)
            selection.select("boltz1").select("boltz2")
            await press_button(app, pilot, "weights-review-selected")
            assert app.query_one("#weight-model", Select).value == "boltz1"
            await press_button(app, pilot, "queue-weight")
            assert not app.batch.jobs and "license acceptance" in app.status_text
            set_input(app, "weight-directory", tmp_path / "models")
            app.query_one("#weight-license", Checkbox).value = True
            await press_button(app, pilot, "queue-weight")
            assert app.query_one("#weight-model", Select).value == "boltz2"
            assert not app.query_one("#weight-license", Checkbox).value
            set_input(app, "weight-directory", tmp_path / "models")
            app.query_one("#weight-license", Checkbox).value = True
            await press_button(app, pilot, "queue-weight")
            assert [job.spec.weight_id for job in app.batch.jobs] == ["boltz1", "boltz2"]
            assert all(job.process is None and "--accept-license" in job.spec.command for job in app.batch.jobs)
            await press_button(app, pilot, "show-queue")
            await app.workers.wait_for_complete()
            summary = str(app.query_one("#batch-summary", Static).render())
            assert "unknown" in summary.lower() and str(tmp_path / "models") in summary
            set_input(app, "batch-concurrency", "3")
            await press_button(app, pilot, "batch-browse")
            assert app.step == "browse" and not app.busy
            await press_button(app, pilot, "show-queue")
            await press_button(app, pilot, "batch-cancel-all")
            assert all(job.state == "cancelled" and job.process is None for job in app.batch.jobs)

    asyncio.run(exercise())


def test_tui_queue_reviews_source_build_and_stays_usable_during_job(project, tmp_path, monkeypatch):
    path = local_recipe(tmp_path, build=True)
    real_spawn = asyncio.create_subprocess_exec

    async def exercise():
        ready = asyncio.Event()
        child = None

        async def spawn(*args, **kwargs):
            nonlocal child
            assert "--allow-build" in args and "--local-build" not in args
            controlled = controlled_spec(tmp_path, "build")
            child = await real_spawn(*controlled.command, **kwargs)
            ready.set()
            return child

        monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
        app = tui.SetupApp(config=project)
        async with app.run_test(size=(80, 24)) as pilot:
            await load_recipe(app, pilot, path, install=True)
            await press_button(app, pilot, "preview-inputs")
            await press_button(app, pilot, "queue-tool")
            assert not app.batch.jobs and "Build approval required" in app.status_text
            app.query_one("#allow-build", Checkbox).value = True
            await press_button(app, pilot, "queue-tool")
            assert app.step == "browse" and app.batch.jobs[0].state == "queued"
            assert app.batch.jobs[0].spec.controller["partition"] == "cpu"
            await press_button(app, pilot, "show-queue")
            await press_button(app, pilot, "batch-start")
            await asyncio.wait_for(ready.wait(), 5)
            await press_button(app, pilot, "batch-browse")
            assert not app.busy and not app.query_one("#search", Input).disabled
            set_input(app, "search", "rfd4")
            await pilot.pause()
            assert app.selected_tool == "rfd4_proteina"
            await app.action_quit()
        assert child.returncode is not None
        assert app.batch.jobs[0].state == "cancelled" and not app.completed

    asyncio.run(exercise())


def test_tui_changed_recipe_is_refused_before_spawn(project, tmp_path):
    path = local_recipe(tmp_path)
    (tmp_path / "model.sif").write_bytes(SIF)

    async def exercise():
        app = tui.SetupApp(config=project)
        async with app.run_test(size=(80, 24)) as pilot:
            await load_recipe(app, pilot, path)
            set_input(app, "directory", tmp_path)
            await press_button(app, pilot, "preview-inputs")
            await press_button(app, pilot, "queue-tool")
            content = yaml.safe_load(path.read_text())
            content["description"] = "changed after approval"
            path.write_text(yaml.safe_dump(content))
            app.batch.start(1)
            await asyncio.wait_for(app.batch.wait(), 5)
            job = app.batch.jobs[0]
            assert job.state == "failed" and "Recipe changed" in job.error
            assert job.process is None and not load_project(project)[0].tools

    asyncio.run(exercise())
