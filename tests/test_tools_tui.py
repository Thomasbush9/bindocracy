"""The terminal tool manager, driven headless. Fixture SIFs are never runtime qualification."""
from __future__ import annotations

import asyncio
import json
import sys
import time

import pytest
import yaml
from test_gpu_readiness import (
    project as gpu_project,  # noqa: F401 -- pytest fixture under another name
)
from test_provisioning import SIF
from test_provisioning import project as project  # noqa: PLC0414 -- expose pytest fixture
from textual.widgets import DataTable, Input, Static

from bindocracy.onboarding.project import load_project
from bindocracy.provisioning import events, tui
from bindocracy.provisioning.batch import Batch, JobSpec
from bindocracy.provisioning.plan import ToolRequest, plan_command, plan_tool

SIZES = [(80, 24), (120, 40)]


@pytest.fixture(autouse=True)
def isolated_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("BINDOCRACY_CONFIG", str(tmp_path / "user/config.yaml"))
    monkeypatch.delenv("BINDOCRACY_CACHE", raising=False)


def rfd4_assets(tmp_path):
    root = tmp_path / "shared assets"
    root.mkdir()
    (root / "rfd4_proteina.sif").write_bytes(SIF)
    weights = root / "weights"
    weights.mkdir()
    (weights / "config.json").write_text("{}")
    (weights / "model.safetensors").write_bytes(b"unit fixture, not trained weights")
    return root


def local_recipe(tmp_path, *, build=False, license_required=False):
    asset = {"id": "image", "type": "local", "kind": "sif", "locations": ["model.sif"]}
    if build:
        asset = {"id": "image", "type": "build", "kind": "sif", "path": "model.sif",
                 "repository": "https://example.invalid/model", "revision": "a" * 40,
                 "definition": "container.def", "definition_contents": "Bootstrap: scratch\n"}
    path = tmp_path / "reviewed recipe.yaml"
    path.write_text(yaml.safe_dump({
        "schema_version": 1, "id": "unit-ui", "version": "1", "tool": "boltzgen",
        "description": "Unit fixture; no model execution",
        "license": {"name": "Unit terms", "url": "https://example.invalid/terms",
                    "acceptance_required": license_required},
        "assets": [asset], "bindings": {"runtime.container": "image"},
    }))
    return path


async def until(pilot, condition, timeout=20.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out waiting for the interface"
        await pilot.pause(0.05)


async def opened(app, pilot, kind):
    """Wait until a dialog of this kind is open and fully composed."""
    await until(pilot, lambda: isinstance(app.screen, kind) and bool(app.screen.query("Static")))
    await pilot.pause()
    return app.screen


async def loaded(app, pilot):
    await until(pilot, lambda: app.rows)


async def settled(app, pilot):
    await until(pilot, lambda: all(job.state not in {"queued", "running"} for job in app.batch.jobs))
    await app.workers.wait_for_complete()
    await pilot.pause()


async def select(app, pilot, identifier):
    table = app.query_one("#table", DataTable)
    table.move_cursor(row=[row.key.value for row in table.ordered_rows].index(identifier))
    await pilot.pause()
    assert app.current == identifier


def text_of(widget) -> str:
    return str(widget.render())


def fake_cli(monkeypatch, result: dict, seen: list):
    """Replace the child process with one that only prints a CLI success envelope."""
    real = asyncio.create_subprocess_exec

    async def spawn(*args, **kwargs):
        seen.append(args)
        code = f"import json; print(json.dumps({{'ok': True, 'result': {result!r}}}))"
        return await real(sys.executable, "-c", code, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)


@pytest.mark.parametrize("size", SIZES)
def test_home_shows_every_tool_with_status_and_search(project, size):
    async def exercise():
        app = tui.SetupApp(config=project)
        async with app.run_test(size=size) as pilot:
            await loaded(app, pilot)
            identifiers = {row["id"] for row in app.rows}
            assert {"rfd4_proteina", "scorer", "msa", "weights:boltz2"} <= identifiers
            assert all(row["state"] == "not_installed" for row in app.rows)
            assert "not installed" in text_of(app.query_one("#detail", Static))
            assert "No jobs" in text_of(app.query_one("#jobs", Static))
            app.query_one("#search", Input).value = "rfd4"
            await pilot.pause()
            assert [row.key.value for row in app.query_one("#table", DataTable).ordered_rows] == ["rfd4_proteina"]
            assert "i install" in text_of(app.query_one("#detail", Static))

    asyncio.run(exercise())


@pytest.mark.parametrize("size", SIZES)
def test_link_checks_as_you_type_and_registers_through_the_cli(project, tmp_path, size):
    shared = rfd4_assets(tmp_path)

    async def exercise():
        app = tui.SetupApp(config=project)
        async with app.run_test(size=size) as pilot:
            await loaded(app, pilot)
            await select(app, pilot, "rfd4_proteina")
            await pilot.press("l")
            dialog = await opened(app, pilot, tui.Link)
            dialog.query_one("#link-directory", Input).value = str(tmp_path / "nowhere")
            checks = dialog.query_one("#link-checks", Static)
            await until(pilot, lambda: "does not exist" in text_of(checks))  # not the prefilled directory's plan
            assert not dialog.plan["ok"]
            dialog.query_one("#link-directory", Input).value = str(shared)
            await until(pilot, lambda: "does not exist" not in text_of(checks))
            assert not dialog.plan["ok"]  # the checkpoint revision cannot be inferred
            assert "Checkpoint revision" in text_of(dialog.query_one("#link-checks", Static))
            dialog.query_one("#link-directory", Input).focus()
            await pilot.press("enter")
            assert app.screen is dialog and not app.batch.jobs
            dialog.query_one("#link-setting-0", Input).value = "unit-revision"
            await until(pilot, lambda: dialog.plan is not None and dialog.plan["ok"])
            assert not dialog.plan["approvals"]
            await pilot.press("enter")
            await settled(app, pilot)
            assert [job.state for job in app.batch.jobs] == ["succeeded"], app.batch.jobs[0].error
            assert app.row("rfd4_proteina")["state"] == "installed"
            assert "GPU untested" in text_of(app.query_one("#detail", Static))
            assert [result["tool"] for result in app.completed] == ["rfd4_proteina"]
        settings = load_project(project)[0].tools["rfd4_proteina"]
        assert settings["runtime"]["container"] == str((shared / "rfd4_proteina.sif").resolve())

    asyncio.run(exercise())


def test_license_must_be_approved_before_anything_starts(project, tmp_path):
    path = local_recipe(tmp_path, license_required=True)
    (tmp_path / "model.sif").write_bytes(SIF)

    async def exercise():
        app = tui.SetupApp(config=project)
        async with app.run_test(size=(80, 24)) as pilot:
            await loaded(app, pilot)
            await pilot.press("o")
            await opened(app, pilot, tui.Ask)
            app.screen.query_one(Input).value = str(path)
            await pilot.press("enter")
            dialog = await opened(app, pilot, tui.Link)
            dialog.query_one("#link-directory", Input).value = str(tmp_path)
            await until(pilot, lambda: dialog.plan is not None and dialog.plan["ok"])
            await pilot.press("enter")
            await opened(app, pilot, tui.Confirm)
            assert "Unit terms" in text_of(app.screen.query_one("#review", Static))
            await pilot.press("enter")
            assert isinstance(app.screen, tui.Confirm) and not app.batch.jobs
            await pilot.press("a", "enter")
            await settled(app, pilot)
            job = app.batch.jobs[0]
            assert job.state == "succeeded", job.error
            assert "--accept-license" in job.spec.command
        assert "boltzgen" in load_project(project)[0].tools

    asyncio.run(exercise())


def test_existing_registration_is_only_replaced_after_its_own_approval(project, tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    for directory in (old, new):
        directory.mkdir()
        (directory / "model.sif").write_bytes(SIF)
    path = local_recipe(tmp_path)
    first = plan_tool(ToolRequest(recipe=str(path), project=project, directory=old))
    assert first["ok"] and not first["approvals"] and not first["registered"]

    async def exercise():
        app = tui.SetupApp(config=project)
        async with app.run_test(size=(120, 40)) as pilot:
            await loaded(app, pilot)
            app.recipes[str(path)] = tui.load_recipe_choice(str(path))
            app.start_plan(first, set())
            await settled(app, pilot)
            assert app.batch.jobs[0].state == "succeeded", app.batch.jobs[0].error
            second = plan_tool(ToolRequest(recipe=str(path), project=project, directory=new))
            assert [item["id"] for item in second["approvals"]] == ["replace"]
            assert second["changes"][0]["field"] == "runtime.container"
            with pytest.raises(ValueError, match="Approval required"):
                plan_command(second, set())
            app.review_plan(second)
            await opened(app, pilot, tui.Confirm)
            assert "Replace the current boltzgen registration" in text_of(app.screen.query_one("#review", Static))
            await pilot.press("a", "enter")
            await settled(app, pilot)
            assert app.batch.jobs[1].state == "succeeded", app.batch.jobs[1].error
        container = load_project(project)[0].tools["boltzgen"]["runtime"]["container"]
        assert container == str((new / "model.sif").resolve())

    asyncio.run(exercise())


def test_source_build_needs_approval_stays_usable_and_quit_stops_it(project, tmp_path, monkeypatch):
    path = local_recipe(tmp_path, build=True)
    real = asyncio.create_subprocess_exec

    async def exercise():
        started = asyncio.Event()
        children = []

        async def spawn(*args, **kwargs):
            assert "--allow-build" in args and "--local-build" not in args
            children.append(await real(sys.executable, "-c", "import time; time.sleep(600)", **kwargs))
            started.set()
            return children[0]

        monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
        app = tui.SetupApp(config=project)
        async with app.run_test(size=(80, 24)) as pilot:
            await loaded(app, pilot)
            await pilot.press("o")
            await opened(app, pilot, tui.Ask)
            app.screen.query_one(Input).value = str(path)
            await pilot.press("enter")
            await opened(app, pilot, tui.Confirm)
            review = text_of(app.screen.query_one("#review", Static))
            assert "Slurm controllers/cpu" in review and "executes upstream code" in review
            await pilot.press("enter")
            assert not app.batch.jobs
            await pilot.press("a", "enter")
            await asyncio.wait_for(started.wait(), 10)
            assert app.batch.jobs[0].spec.plan["build"]["controller"]["partition"] == "cpu"
            app.query_one("#search", Input).value = "rfd4"  # still browsable while it runs
            await pilot.pause()
            assert app.current == "rfd4_proteina"
            await app.leave()
        assert children[0].returncode is not None
        assert app.batch.jobs[0].state == "cancelled" and not app.completed

    asyncio.run(exercise())


def test_recipe_changed_after_review_is_refused_before_any_process(project, tmp_path, monkeypatch):
    path = local_recipe(tmp_path)
    (tmp_path / "model.sif").write_bytes(SIF)
    plan = plan_tool(ToolRequest(recipe=str(path), project=project, directory=tmp_path))
    content = yaml.safe_load(path.read_text())
    content["description"] = "changed after approval"
    path.write_text(yaml.safe_dump(content))
    monkeypatch.setattr(asyncio, "create_subprocess_exec", lambda *a, **k: pytest.fail("must not start"))

    async def exercise():
        app = tui.SetupApp(config=project)
        async with app.run_test(size=(80, 24)) as pilot:
            await loaded(app, pilot)
            app.start_plan(plan, set())
            await settled(app, pilot)
            job = app.batch.jobs[0]
            assert job.state == "failed" and "Recipe changed" in job.error and job.process is None
        assert not load_project(project)[0].tools

    asyncio.run(exercise())


def test_success_envelope_without_registration_is_not_success(project, tmp_path, monkeypatch):
    path = local_recipe(tmp_path)
    (tmp_path / "model.sif").write_bytes(SIF)
    plan = plan_tool(ToolRequest(recipe=str(path), project=project, directory=tmp_path))
    fake_cli(monkeypatch, {"tool": "boltzgen"}, [])

    async def exercise():
        app = tui.SetupApp(config=project)
        async with app.run_test(size=(80, 24)) as pilot:
            await loaded(app, pilot)
            app.start_plan(plan, set())
            await settled(app, pilot)
            job = app.batch.jobs[0]
            assert job.state == "failed" and "does not match a registered tool" in job.error
            assert not app.completed and app.row("boltzgen")["state"] == "not_installed"
            await pilot.press("j")
            await pilot.pause(0.6)
            assert "does not match" in text_of(app.screen.query_one("#jobs-detail", Static))

    asyncio.run(exercise())


@pytest.mark.parametrize("size", SIZES)
def test_gpu_test_is_reviewed_approved_and_bound_to_the_plan(gpu_project, size, monkeypatch):  # noqa: F811
    seen = []
    fake_cli(monkeypatch, {"slurm_job_id": "1"}, seen)

    async def exercise():
        app = tui.SetupApp(config=gpu_project)
        async with app.run_test(size=size) as pilot:
            await loaded(app, pilot)
            await select(app, pilot, "boltzgen")
            await pilot.press("t")
            await pilot.pause()
            assert not isinstance(app.screen, tui.Confirm)  # not installed: nothing to test
            await select(app, pilot, "chai1")
            await pilot.press("t")
            await opened(app, pilot, tui.Confirm)
            review = text_of(app.screen.query_one("#review", Static))
            assert "lab/gpu" in review and "1 GPU, 2 CPUs, 8 GiB" in review and "model inference" in review
            await pilot.press("enter")
            assert not seen and not app.batch.jobs
            await pilot.press("a", "enter")
            await settled(app, pilot)
            digest = tui.plan_digest(tui.gpu_test_plan("chai1", gpu_project))
            assert seen[0][-1] == digest and "--approve" in seen[0]

    asyncio.run(exercise())


def test_weights_download_reviews_size_destination_and_license(project, tmp_path, monkeypatch):
    seen = []
    target = tmp_path / "models"
    fake_cli(monkeypatch, {"model": "boltz1", "directory": str(target.resolve()), "registered": False}, seen)

    async def exercise():
        app = tui.SetupApp(config=project)
        async with app.run_test(size=(120, 40)) as pilot:
            await loaded(app, pilot)
            await select(app, pilot, "weights:boltz1")
            await pilot.press("enter")
            await opened(app, pilot, tui.Form)
            app.screen.query_one("#form-0", Input).value = str(target)
            app.screen.query_one("#form-0", Input).focus()
            await pilot.press("enter")
            await opened(app, pilot, tui.Confirm)
            review = text_of(app.screen.query_one("#review", Static))
            assert str(target.resolve()) in review and "free" in review
            needs_license = tui.weight_bundles()["boltz1"].license.acceptance_required
            await pilot.press("enter")
            assert bool(app.batch.jobs) is not needs_license
            if needs_license:
                await pilot.press("a", "enter")
            await settled(app, pilot)
            command = seen[0]
            assert command[4:6] == ("weights-install", "boltz1") and str(target.resolve()) in command
            assert ("--accept-license" in command) is needs_license
            assert app.batch.jobs[0].state == "succeeded", app.batch.jobs[0].error

    asyncio.run(exercise())


def test_msa_setup_requires_every_path_and_runs_the_public_command(project, tmp_path, monkeypatch):
    seen = []
    fake_cli(monkeypatch, {"msa": None}, seen)

    async def exercise():
        app = tui.SetupApp(config=project)
        async with app.run_test(size=(120, 40)) as pilot:
            await loaded(app, pilot)
            await pilot.press("m")
            await opened(app, pilot, tui.Form)
            form = app.screen
            form.query_one("#form-0", Input).focus()
            await pilot.press("enter")
            await pilot.pause()
            assert not app.batch.jobs and not seen  # container, database and cache are required
            await pilot.press("m")
            await opened(app, pilot, tui.Form)
            for index, value in enumerate(("image.sif", "database", "cache")):
                app.screen.query_one(f"#form-{index}", Input).value = str(tmp_path / value)
            app.screen.query_one("#form-0", Input).focus()
            await pilot.press("enter")
            await settled(app, pilot)
            command = seen[0]
            assert command[4] == "msa-setup" and str(tmp_path / "database") in command
            # The fixture child saved nothing, so its success envelope must not count.
            assert app.batch.jobs[0].state == "failed" and "saved MSA settings" in app.batch.jobs[0].error
        assert load_project(project)[0].msa is None

    asyncio.run(exercise())


def test_user_settings_save_without_a_scheduler_and_respect_cache_override(tmp_path, monkeypatch):
    from bindocracy.onboarding.environment import initialize, user_config_path

    initialize(cache=tmp_path / "cache")

    async def exercise(fixed):
        app = tui.SetupApp(config=user_config_path())
        async with app.run_test(size=(80, 24)) as pilot:
            await loaded(app, pilot)
            await pilot.press(",")
            await opened(app, pilot, tui.Form)
            cache = app.screen.query_one("#form-0", Input)
            assert cache.disabled is fixed
            if not fixed:
                cache.value = str(tmp_path / "moved")
            app.screen.query_one("#form-1", Input).focus()
            expected = tmp_path / ("forced" if fixed else "moved")
            await pilot.press("enter")
            await until(pilot, lambda: app.project.images_dir == expected)
            assert app.project.cluster is None and app.project.site is None
            return app.project.images_dir

    assert asyncio.run(exercise(False)) == tmp_path / "moved"
    monkeypatch.setenv("BINDOCRACY_CACHE", str(tmp_path / "forced"))
    assert asyncio.run(exercise(True)) == tmp_path / "forced"


def test_new_project_starts_in_settings_and_cancel_saves_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    async def exercise():
        app = tui.SetupApp(project_dir=tmp_path / "fresh")
        async with app.run_test(size=(80, 24)) as pilot:
            await opened(app, pilot, tui.Form)
            await pilot.press("escape")
            await pilot.pause()
        return app.return_value

    assert asyncio.run(exercise()) is None
    assert not (tmp_path / "fresh").exists()


def test_progress_events_drive_the_job_bar_and_stay_out_of_the_log(tmp_path):
    assert events.parse("ordinary log line\n") is None
    assert events.parse(events.PREFIX + '{"event": "progress", "done": 1}')["done"] == 1
    code = ("import json, sys\n"
            f"print({events.PREFIX!r} + json.dumps({{'event': 'progress', 'step': 'download x', "
            "'done': 5, 'total': 10}), file=sys.stderr, flush=True)\n"
            "print('plain log', file=sys.stderr, flush=True)\n"
            "print(json.dumps({'ok': True, 'result': {}}))\n")

    async def exercise():
        queue = Batch()
        job = queue.add(JobSpec("k", "label", (sys.executable, "-c", code), tmp_path / "c.yaml", "fixture"))
        queue.start(1)
        await asyncio.wait_for(queue.wait(), 10)
        assert job.state == "succeeded", job.error
        assert (job.step, job.done, job.total) == ("download x", 5, 10)
        assert "".join(job.logs) == "plain log\n"
        line = str(tui.SetupApp.job_line(None, job, 80))
        assert "done" in line

    asyncio.run(exercise())


def test_dry_run_prints_the_same_plan_without_changing_anything(project, tmp_path):
    from typer.testing import CliRunner

    from bindocracy.cli import app

    shared = rfd4_assets(tmp_path)
    before = project.read_bytes()
    result = CliRunner().invoke(app, ["--json", "tools", "link", "rfd4-local", "--project", str(project),
                                      "--directory", str(shared), "--dry-run"])
    assert result.exit_code == 0, result.output
    plan = json.loads(result.stdout)["result"]
    assert not plan["ok"] and plan["settings"][0]["issue"]
    assert [row["issue"] for row in plan["assets"]] == [None, None]
    assert project.read_bytes() == before


def test_install_and_link_accept_a_plain_tool_id(project, tmp_path):
    from typer.testing import CliRunner

    from bindocracy.cli import app
    from bindocracy.provisioning.cli import resolve_recipe

    assert resolve_recipe("boltzgen", link=False)[0] == "boltzgen-source"
    assert resolve_recipe("boltzgen-source", link=False)[0] == "boltzgen-source"
    with pytest.raises(ValueError, match="several recipes"):
        resolve_recipe("rfd4_proteina", link=False)
    with pytest.raises(ValueError, match="Recipe must name"):
        resolve_recipe("no-such-tool", link=True)
    shared = rfd4_assets(tmp_path)
    result = CliRunner().invoke(app, ["--json", "tools", "link", "rfd4_proteina", "--project", str(project),
                                      "--directory", str(shared), "--dry-run"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["result"]["recipe"] == "rfd4-local"
    for alias in ("weights", "msa"):
        assert CliRunner().invoke(app, ["tools", alias, "--help"]).exit_code == 0


def test_review_edits_build_resources_and_where_the_build_runs(project, tmp_path, monkeypatch):
    path = local_recipe(tmp_path, build=True)
    seen = []
    fake_cli(monkeypatch, {}, seen)

    async def exercise():
        app = tui.SetupApp(config=project)
        async with app.run_test(size=(120, 40)) as pilot:
            await loaded(app, pilot)
            await pilot.press("o")
            await opened(app, pilot, tui.Ask)
            app.screen.query_one(Input).value = str(path)
            await pilot.press("enter")
            await opened(app, pilot, tui.Confirm)
            await pilot.press("e")
            form = await opened(app, pilot, tui.Form)
            labels = [label for _, label, _, _ in form.fields]
            assert labels[1:] == ["Build CPUs", "Build RAM (GiB)", "Build walltime (HH:MM:SS)",
                                  "Container builder: singularity or apptainer", "Build with --fakeroot: yes or no"]
            form.query_one("#form-0", Input).value = str(tmp_path / "library")
            form.query_one("#form-1", Input).value = "3"
            form.query_one("#form-3", Input).value = "00:30:00"
            form.query_one("#form-5", Input).value = "yes"
            await pilot.press("enter")
            await until(pilot, lambda: isinstance(app.screen, tui.Confirm)
                        and "3 CPU" in text_of(app.screen.query_one("#review", Static)))
            review = text_of(app.screen.query_one("#review", Static))
            assert "00:30:00" in review and "--fakeroot" in review and str(tmp_path / "library") in review
            await pilot.press("o")  # same options, built here instead of on Slurm
            await until(pilot, lambda: isinstance(app.screen, tui.Confirm)
                        and "this machine" in text_of(app.screen.query_one("#review", Static)))
            assert "3 CPU" in text_of(app.screen.query_one("#review", Static))
            await pilot.press("a", "b", "c", "enter")
            await until(pilot, lambda: bool(seen))
            command = seen[0]
            for flag, value in (("--build-cpus", "3"), ("--build-walltime", "00:30:00"),
                                ("--root", str(tmp_path / "library"))):
                assert command[command.index(flag) + 1] == value
            assert "--fakeroot" in command and "--local-build" in command
            await settled(app, pilot)

    asyncio.run(exercise())


def test_selected_tools_and_weights_start_together_after_one_review(project, monkeypatch):
    seen = []
    fake_cli(monkeypatch, {}, seen)

    async def exercise():
        app = tui.SetupApp(config=project)
        async with app.run_test(size=(120, 40)) as pilot:
            await loaded(app, pilot)
            await select(app, pilot, "msa")
            await pilot.press("space")
            assert not app.marked  # nothing to download or build
            for identifier in ("boltzgen", "weights:boltz1", "weights:boltz2"):
                await select(app, pilot, identifier)
                await pilot.press("space")
            assert app.marked == {"boltzgen", "weights:boltz1", "weights:boltz2"}
            assert "3 selected" in text_of(app.query_one("#top", Static))
            await pilot.press("i")
            dialog = await opened(app, pilot, tui.Confirm)
            review = text_of(dialog.query_one("#review", Static))
            assert "boltzgen · boltzgen-source" in review and "boltz1" in review and "boltz2" in review
            await pilot.press("enter")
            assert not app.batch.jobs  # every listed approval first
            await pilot.press(*tui.APPROVAL_KEYS[:len(dialog.approvals)], "enter")
            await until(pilot, lambda: len(seen) == 3)
            assert sorted(command[4:6] for command in seen) == [
                ("tools", "install"), ("weights-install", "boltz1"), ("weights-install", "boltz2")]
            assert not app.marked and app.concurrency >= 3
            await settled(app, pilot)

    asyncio.run(exercise())


def test_theme_picker_previews_then_keeps_or_restores(project):
    names = list(tui.THEMES)

    async def exercise():
        app = tui.SetupApp(config=project)
        async with app.run_test(size=(80, 24)) as pilot:
            await loaded(app, pilot)
            assert app.palette == "forest"
            await pilot.press("T")
            await opened(app, pilot, tui.ThemePicker)
            await pilot.press("down")
            await until(pilot, lambda: app.palette == names[1])  # previewed behind the dialog
            assert app.theme == f"bindocracy-{names[1]}" and tui.GREEN == tui.THEMES[names[1]][4]
            await pilot.press("escape")
            await until(pilot, lambda: not isinstance(app.screen, tui.ThemePicker))
            assert app.palette == "forest" and tui.saved_theme() == "forest"
            await pilot.press("T")
            await opened(app, pilot, tui.ThemePicker)
            await pilot.press("down", "down")
            await until(pilot, lambda: app.palette == names[2])
            await pilot.press("enter")
            await until(pilot, lambda: not isinstance(app.screen, tui.ThemePicker))
            assert app.palette == names[2]
        assert tui.saved_theme() == names[2]
        assert tui.SetupApp(config=project).palette == names[2]

    try:
        asyncio.run(exercise())
    finally:
        tui.use_palette("forest")


def test_slurm_queue_state_and_remote_log_reach_the_job(tmp_path, monkeypatch, capsys):
    code = ("import json, sys\n"
            "print('srun: job 4242 queued and waiting for resources', file=sys.stderr, flush=True)\n"
            "print(json.dumps({'ok': True, 'result': {}}))\n")

    async def exercise():
        queue = Batch()
        job = queue.add(JobSpec("k", "build", (sys.executable, "-c", code), tmp_path / "c.yaml", "fixture"))
        queue.start(1)
        await asyncio.wait_for(queue.wait(), 10)
        assert (job.slurm_id, job.slurm_state) == ("4242", "queued")
        job.state = "running"
        assert "in queue" in str(tui.SetupApp.job_line(None, job, 100))
        return job

    job = asyncio.run(exercise())
    job.slurm_state = "running on node7"
    assert "slurm 4242 running on node7" in str(tui.SetupApp.job_line(None, job, 100))

    log = tmp_path / "build.log"
    with events.follow(log):  # disabled: nothing is copied
        log.write_text("hidden\n")
    assert capsys.readouterr().err == ""
    monkeypatch.setenv("BINDOCRACY_EVENTS", "1")
    with events.follow(log):
        log.write_text("hidden\nbuilding layer 1\n" + events.PREFIX + '{"event": "step", "step": "build x"}\n')
    copied = capsys.readouterr().err
    assert "building layer 1\n" in copied and events.parse(copied.splitlines()[-1])["step"] == "build x"
