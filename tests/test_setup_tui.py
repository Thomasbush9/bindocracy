"""Headless real UI workflows; unit SIFs are never runtime qualification."""
import asyncio
import json
import os
import signal
import sys

import pytest
import yaml
from test_provisioning import SIF
from test_provisioning import project as project  # noqa: PLC0414 -- expose pytest fixture
from textual.widgets import Checkbox, DataTable, Input, Select, Static

from bindocracy.onboarding.project import load_project
from bindocracy.provisioning import tui


def set_input(app, identifier, value):
    app.query_one(f"#{identifier}", Input).value = str(value)


async def press_button(app, pilot, identifier):
    button = app.query_one(f"#{identifier}")
    button.scroll_visible(animate=False)
    button.focus()
    await pilot.pause()
    await pilot.press("enter")
    # A button intentionally ignores another keypress during its active feedback.
    await pilot.pause(button.active_effect_duration)


async def finish_operation(app):
    assert app.operation is not None
    await asyncio.wait_for(asyncio.shield(app.operation), timeout=20)


async def select_rfd4(app, pilot):
    await app.select_tool("rfd4_proteina")
    await pilot.pause()
    app.query_one("#recipe", Select).value = "rfd4-local"
    await pilot.pause()
    assert app.recipe_key == "rfd4-local"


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


async def load_recipe(app, pilot, path):
    set_input(app, "recipe-path", path)
    await press_button(app, pilot, "load-recipe")
    assert app.recipe_key == str(path)


def test_initial_partial_project_setup_and_cancel_before_save(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    partial = tmp_path / "partial.yaml"
    partial.write_text("resources:\n  cpus: 3\n")
    destination = tmp_path / "new project"

    async def exercise():
        cancelled = tui.SetupApp(config=partial, project_dir=destination)
        async with cancelled.run_test(size=(120, 44)) as pilot:
            await pilot.pause()
            await pilot.press("escape")
        assert not destination.exists()
        app = tui.SetupApp(config=partial, project_dir=destination)
        async with app.run_test(size=(120, 44)) as pilot:
            await pilot.pause()
            set_input(app, "account", "workers")
            set_input(app, "partition", "gpu")
            set_input(app, "controller-partition", "cpu")
            await press_button(app, pilot, "save-project")
            assert app.project_path == destination / "bindocracy.yaml"
            saved, _ = load_project(app.project_path)
            assert saved.cluster.account == "workers"
            assert saved.site.controller.account == "workers"
            assert saved.site.controller.partition == "cpu"
            assert saved.images_dir == destination / "images"
            assert saved.images_dir.is_dir()
            assert saved.resources.cpus == 3
            assert saved.tools == {} and app.completed == []
            assert app.query_one("#manager").display
            await press_button(app, pilot, "done")
        assert app.return_value[1] == destination / "bindocracy.yaml"

    asyncio.run(exercise())


def test_search_has_one_row_per_tool_and_changes_details(project):
    before = project.read_bytes()

    async def exercise():
        app = tui.SetupApp(config=project)
        async with app.run_test(size=(130, 46)) as pilot:
            await pilot.pause()
            table = app.query_one("#tool-table", DataTable)
            assert table.row_count == len(app.report["tools"])
            assert len({row.key.value for row in table.ordered_rows}) == table.row_count
            await pilot.press("ctrl+f")
            await pilot.press(*"rfd4")
            await pilot.pause()
            assert table.row_count == 1
            assert app.selected_tool == "rfd4_proteina"
            details = str(app.query_one("#details", Static).render())
            assert "rfd4_proteina" in details and "qualification" in details
            assert "unknown" in details
            set_input(app, "search", "chai")
            await pilot.pause()
            assert table.row_count == 1
            assert app.selected_tool == "chai1"
            assert app.recipe.tool == "chai1"
            set_input(app, "search", "nothing-matches-this")
            await pilot.pause()
            assert table.row_count == 0
            assert app.completed == []

    asyncio.run(exercise())
    assert project.read_bytes() == before


def test_only_sif_requires_weights_and_revision_and_offers_download_recipe(project, tmp_path):
    root = tmp_path / "image only"
    root.mkdir()
    (root / "rfd4_proteina.sif").write_bytes(SIF)
    before = project.read_bytes()

    async def exercise():
        app = tui.SetupApp(config=project)
        async with app.run_test(size=(130, 46)) as pilot:
            await select_rfd4(app, pilot)
            set_input(app, "directory", root)
            assert "weights" in app.asset_fields
            assert "runtime.checkpoint_revision" in app.text_fields
            await press_button(app, pilot, "preview-inputs")
            assert "weights" in app.status_text
            assert "weights-download" in app.status_text
            await press_button(app, pilot, "use-existing")
            await finish_operation(app)
            assert "weights" in app.status_text and "failed" in app.status_text
            assert app.last_command is None and app.completed == []
            app.query_one("#recipe", Select).value = "rfd4-weights"
            await pilot.pause()
            assert app.recipe_key == "rfd4-weights"
            app.query_one("#mode", Select).value = "install"
            await press_button(app, pilot, "preview-inputs")
            assert app.query_one(f"#{app.asset_fields['image']}", Input).value == str(root / "rfd4_proteina.sif")
            assert app.query_one(f"#{app.text_fields['runtime.checkpoint_revision']}", Input).value == app.recipe.settings["runtime.checkpoint_revision"]
            # A preview of an eligible download is never permission to download.
            assert app.completed == [] and app.last_command is None

    asyncio.run(exercise())
    assert project.read_bytes() == before


def test_ambiguous_images_require_explicit_choice_then_real_cli_registers(project, tmp_path):
    root = rfd4_assets(tmp_path)
    (root / "rfd4-proteina-cu13.sif").write_bytes(SIF)
    revision = "b" * 40

    async def exercise():
        app = tui.SetupApp(config=project)
        async with app.run_test(size=(130, 46)) as pilot:
            await select_rfd4(app, pilot)
            set_input(app, "directory", root)
            await press_button(app, pilot, "preview-inputs")
            assert "ambiguous" in app.status_text.lower()
            assert app.query_one(f"#{app.asset_fields['image']}", Input).value == ""
            set_input(app, app.asset_fields["image"], root / "rfd4_proteina.sif")
            # Required provenance remains editable, and omission is a real core refusal.
            await press_button(app, pilot, "use-existing")
            await finish_operation(app)
            assert "checkpoint_revision" in app.status_text
            assert not app.completed and load_project(project)[0].tools == {}
            set_input(app, app.text_fields["runtime.checkpoint_revision"], revision)
            await press_button(app, pilot, "use-existing")
            await finish_operation(app)
            assert len(app.completed) == 1, app.status_text
            assert app.last_command[:5] == [sys.executable, "-m", "bindocracy.cli", "--json", "tools-link"]
            assert app.completed[0]["runtime_qualified"] is False
            saved, _ = load_project(project)
            runtime = saved.tools["rfd4_proteina"]["runtime"]
            assert runtime["container"] == str(root / "rfd4_proteina.sif")
            assert runtime["checkpoint_dir"] == str(root / "weights")
            assert runtime["checkpoint_revision"] == revision
            assert (root / "rfd4_proteina.sif").read_bytes() == SIF
            receipt = project.parent / ".bindocracy" / "tool-installations" / "rfd4_proteina.json"
            assert json.loads(receipt.read_text())["registration"]["runtime_qualified"] is False
            assert "GPU/runtime qualification remains unverified" in app.status_text

    asyncio.run(exercise())


@pytest.mark.parametrize("source", ["previous-project", "managed-receipt"])
def test_previous_project_preview_inherits_only_matching_revision(project, tmp_path, source):
    root = rfd4_assets(tmp_path)
    prior = tmp_path / "previous"
    prior.mkdir()
    data = yaml.safe_load(project.read_text())
    data["project_dir"] = str(prior)
    data["tools"] = {"rfd4_proteina": {"runtime": {
        "container": str(root / "rfd4_proteina.sif"), "checkpoint_dir": str(root / "weights"),
        "checkpoint_revision": "c" * 40,
    }}}
    if source == "previous-project":
        (prior / "bindocracy.yaml").write_text(yaml.safe_dump(data))
    else:
        recipe = tui._recipe("rfd4-local").model_dump(mode="json")
        recipe["settings"] = {"runtime.checkpoint_revision": "c" * 40}
        content = prior / "rfd4-unit" / "content"
        content.mkdir(parents=True)
        (content / "installation.json").write_text(json.dumps({
            "recipe": recipe,
            "local_assets": {"image": str(root / "rfd4_proteina.sif"), "weights": str(root / "weights")},
        }))

    async def exercise():
        app = tui.SetupApp(config=project)
        async with app.run_test(size=(130, 46)) as pilot:
            await select_rfd4(app, pilot)
            set_input(app, "directory", prior)
            await press_button(app, pilot, "preview-inputs")
            assert app.query_one(f"#{app.asset_fields['weights']}", Input).value == str(root / "weights")
            assert app.query_one(f"#{app.text_fields['runtime.checkpoint_revision']}", Input).value == "c" * 40
            replacement = tmp_path / "other.sif"
            replacement.write_bytes(SIF)
            set_input(app, app.asset_fields["image"], replacement)
            await pilot.pause()
            assert app.query_one(f"#{app.text_fields['runtime.checkpoint_revision']}", Input).value == ""
            assert app.completed == [] and app.last_command is None

    asyncio.run(exercise())


def test_license_gate_then_real_install_of_local_assets(project, tmp_path):
    path = local_recipe(tmp_path, license_required=True)
    image = tmp_path / "model.sif"
    image.write_bytes(SIF)

    async def exercise():
        app = tui.SetupApp(config=project)
        async with app.run_test(size=(130, 46)) as pilot:
            await load_recipe(app, pilot, path)
            set_input(app, app.asset_fields["image"], image)
            set_input(app, "root", tmp_path / "managed")
            await press_button(app, pilot, "install")
            assert "License approval required" in app.status_text
            assert app.operation is None and app.last_command is None
            app.query_one("#accept-license", Checkbox).value = True
            await press_button(app, pilot, "install")
            await finish_operation(app)
            assert len(app.completed) == 1, app.status_text
            assert app.last_command[4] == "tools-install"
            assert "--local-build" not in app.last_command
            assert load_project(project)[0].tools["boltzgen"]["runtime"]["container"] == str(image)

    asyncio.run(exercise())


def test_build_approval_and_real_backend_failure_allow_retry(project, tmp_path):
    path = local_recipe(tmp_path, build=True)
    before = project.read_bytes()

    async def exercise():
        app = tui.SetupApp(config=project)
        async with app.run_test(size=(130, 46)) as pilot:
            await load_recipe(app, pilot, path)
            await press_button(app, pilot, "install")
            assert "Build approval required" in app.status_text
            assert app.operation is None and app.last_command is None
            app.query_one("#allow-build", Checkbox).value = True
            app.query_one("#local-build", Checkbox).value = True
            app.query_one("#fakeroot", Checkbox).value = True
            # Core rejects the invalid builder before cloning or building anything.
            set_input(app, "builder", "not-a-container-builder")
            await press_button(app, pilot, "install")
            await finish_operation(app)
            assert "Builder must be" in app.status_text
            assert "Operation failed" in app.status_text
            assert not app.busy and app.completed == []
            assert "--allow-build" in app.last_command and "--local-build" in app.last_command
            assert "--fakeroot" in app.last_command
            assert "Builder must be" in "".join(app.stderr)
            first = app.operation
            await press_button(app, pilot, "install")
            await finish_operation(app)
            assert app.operation is not first and not app.completed

    asyncio.run(exercise())
    assert project.read_bytes() == before


def test_success_envelope_without_registration_is_not_success(project, tmp_path, monkeypatch):
    path = local_recipe(tmp_path)
    image = tmp_path / "model.sif"
    image.write_bytes(SIF)
    real_spawn = asyncio.create_subprocess_exec

    async def spawn(*args, **kwargs):
        return await real_spawn(
            sys.executable, "-c",
            "import json; print(json.dumps({'ok': True, 'result': {'tool': 'boltzgen'}}))",
            **kwargs,
        )

    monkeypatch.setattr(tui.asyncio, "create_subprocess_exec", spawn)

    async def exercise():
        app = tui.SetupApp(config=project)
        async with app.run_test(size=(130, 46)) as pilot:
            await load_recipe(app, pilot, path)
            set_input(app, app.asset_fields["image"], image)
            await press_button(app, pilot, "use-existing")
            await finish_operation(app)
            assert "does not match a registered tool" in app.status_text
            assert app.completed == [] and load_project(project)[0].tools == {}
            assert not app.busy

    asyncio.run(exercise())


def test_cancel_active_owned_process_group_keeps_ui_responsive(project, tmp_path, monkeypatch):
    path = local_recipe(tmp_path, build=True)
    real_spawn = asyncio.create_subprocess_exec
    started = None
    child = None
    before = project.read_bytes()

    async def exercise():
        nonlocal started, child
        started = asyncio.Event()

        async def spawn(*args, **kwargs):
            nonlocal child
            assert args[:5] == (sys.executable, "-m", "bindocracy.cli", "--json", "tools-install")
            assert "--allow-build" in args and "--local-build" not in args
            assert kwargs["start_new_session"] is True
            # Stand-in for a running CLI/build: no real jobs, models or network.
            child = await real_spawn(sys.executable, "-c",
                "import sys,time; sys.stderr.write('waiting for managed allocation\\n'); sys.stderr.flush(); time.sleep(60)",
                **kwargs)
            started.set()
            return child

        monkeypatch.setattr(tui.asyncio, "create_subprocess_exec", spawn)
        app = tui.SetupApp(config=project)
        async with app.run_test(size=(130, 46)) as pilot:
            await load_recipe(app, pilot, path)
            app.query_one("#allow-build", Checkbox).value = True
            await press_button(app, pilot, "install")
            await asyncio.wait_for(started.wait(), timeout=5)
            await pilot.press("escape")
            await finish_operation(app)
            assert child.returncode == -signal.SIGTERM
            assert app.completed == [] and not app.busy
            assert "Cancelled" in app.status_text
            with pytest.raises(ProcessLookupError):
                os.killpg(child.pid, 0)
            # Cancelling did not leave the manager trapped or claim success.
            await pilot.press("ctrl+f")
            await pilot.press(*"rfd4")
            await pilot.pause()
            assert app.selected_tool == "rfd4_proteina"

    asyncio.run(exercise())
    assert project.read_bytes() == before
