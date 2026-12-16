"""Guided terminal workflows; fixture SIFs are never runtime qualification."""
import asyncio
import json
import os
import signal
import sys
from pathlib import Path

import pytest
import yaml
from test_provisioning import SIF
from test_provisioning import project as project  # noqa: PLC0414 -- expose pytest fixture
from textual.widgets import Checkbox, Collapsible, DataTable, Input, Select, Static

from bindocracy.onboarding.project import load_project
from bindocracy.provisioning import tui


def set_input(app, identifier, value):
    app.query_one(f"#{identifier}", Input).value = str(value)


async def press_button(app, pilot, identifier):
    button = app.query_one(f"#{identifier}")
    assert button.display
    button.scroll_visible(animate=False)
    button.focus()
    await pilot.pause()
    await pilot.press("enter")
    await pilot.pause(button.active_effect_duration)


async def finish_operation(app):
    assert app.operation is not None
    await asyncio.wait_for(asyncio.shield(app.operation), timeout=20)


async def select_rfd4(app, pilot):
    await pilot.press("ctrl+f")
    set_input(app, "search", "rfd4")
    await pilot.pause()
    assert app.selected_tool == "rfd4_proteina"
    await press_button(app, pilot, "choose-tool")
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


async def load_recipe(app, pilot, path, *, install=False):
    await press_button(app, pilot, "choose-tool")
    if install:
        app.query_one("#mode", Select).value = "install"
        await pilot.pause()
    app.query_one("#advanced", Collapsible).collapsed = False
    set_input(app, "recipe-path", path)
    await press_button(app, pilot, "load-recipe")
    assert app.recipe_key == str(path)
    app.query_one("#advanced", Collapsible).collapsed = True


def test_direct_sif_uses_bundled_companions_without_showing_path_prompts(project, tmp_path):
    image = tmp_path / "my-freebindcraft.sif"
    image.write_bytes(SIF)

    async def exercise():
        app = tui.SetupApp(config=project)
        async with app.run_test(size=(80, 24)) as pilot:
            set_input(app, "search", "freebindcraft")
            await pilot.pause()
            await press_button(app, pilot, "choose-tool")
            set_input(app, "directory", image)
            await press_button(app, pilot, "preview-inputs")
            assert app.step == "review", app.status_text
            for key in ("driver", "filters", "advanced"):
                identifier = app.asset_fields[key]
                assert not app.query_one(f"#{identifier}-row").display
                assert Path(app.query_one(f"#{identifier}", Input).value).is_file()
            assert "Bundled by Bindocracy" in str(app.query_one("#checklist", Static).render())

    asyncio.run(exercise())


def test_initial_partial_project_setup_and_cancel_before_save(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    partial = tmp_path / "partial.yaml"
    partial.write_text(yaml.safe_dump({"images_dir": "shared", "resources": {"cpus": 3}}))
    (tmp_path / "shared").mkdir()
    destination = tmp_path / "new project"

    async def exercise():
        cancelled = tui.SetupApp(config=partial, project_dir=destination)
        async with cancelled.run_test(size=(80, 24)) as pilot:
            await pilot.press("escape")
        assert not (destination / "bindocracy.yaml").exists()
        app = tui.SetupApp(config=partial, project_dir=destination)
        async with app.run_test(size=(80, 24)) as pilot:
            set_input(app, "account", "workers")
            set_input(app, "partition", "gpu")
            set_input(app, "controller-partition", "test")
            await press_button(app, pilot, "save-project")
            assert app.step == "browse", app.status_text
            saved, _ = load_project(destination)
            assert saved.cluster.account == "workers"
            assert saved.site.controller.partition == "test"
            assert saved.resources.cpus == 3
            assert saved.images_dir == tmp_path / "shared"
            await press_button(app, pilot, "done")

    asyncio.run(exercise())


@pytest.mark.parametrize("size", [(80, 24), (120, 40)])
def test_search_navigation_and_single_primary_action(project, size):
    before = project.read_bytes()

    async def exercise():
        app = tui.SetupApp(config=project)
        async with app.run_test(size=size) as pilot:
            assert app.step == "browse"
            assert not app.query_one("#tool-form").display
            assert app.query_one("#technical", Collapsible).collapsed
            await select_rfd4(app, pilot)
            assert not app.query_one("#inventory").display
            assert not app.query_one("#review").display
            assert not app.query_one("#destination-section").display
            assert not app.query_one("#build-settings").display
            assert app.query_one("#preview-inputs").region.right <= size[0]
            assert app.query_one("#preview-inputs").region.bottom <= size[1]
            assert "checkpoint" in str(app.query_one("#checklist", Static).render()).lower()
            await pilot.press("escape")
            assert app.step == "browse"
            set_input(app, "search", "chai")
            await pilot.pause()
            assert app.query_one("#tool-table", DataTable).row_count == 1
            set_input(app, "search", "no-such-tool")
            await pilot.pause()
            assert app.query_one("#choose-tool").disabled
            assert app.selected_tool is None

    asyncio.run(exercise())
    assert project.read_bytes() == before


@pytest.mark.parametrize("size", [(80, 24), (120, 40)])
def test_shared_directory_links_boltzgen_without_custom_recipe(project, tmp_path, size):
    root = tmp_path / "shared images"
    root.mkdir()
    for name in ("boltzgen", "rfd", "mosaic"):
        (root / f"{name}.sif").write_bytes(SIF)

    async def exercise():
        app = tui.SetupApp(config=project)
        async with app.run_test(size=size) as pilot:
            set_input(app, "search", "boltzgen")
            await pilot.pause()
            await press_button(app, pilot, "choose-tool")
            set_input(app, "directory", root)
            await press_button(app, pilot, "preview-inputs")
            assert app.step == "review", app.status_text
            await press_button(app, pilot, "use-existing")
            await finish_operation(app)
            assert app.step == "success", app.status_text
            saved, _ = load_project(project)
            assert saved.tools["boltzgen"]["runtime"]["container"] == str(root / "boltzgen.sif")
            await press_button(app, pilot, "another")
            await press_button(app, pilot, "choose-tool")
            app.query_one("#mode", Select).value = "install"
            await pilot.pause()
            assert app.recipe is None
            assert "No automatic installer" in str(app.query_one("#requirements-help", Static).render())
            assert not app.query_one("#preview-inputs").display

    asyncio.run(exercise())


@pytest.mark.parametrize("preset", [None, "extended"])
def test_pxdesign_image_only_setup_preserves_existing_launch_science(project, tmp_path, preset):
    root = tmp_path / "pxdesign installation"
    root.mkdir()
    image = root / "pxdesign.sif"
    image.write_bytes(SIF)
    if preset is not None:
        data = yaml.safe_load(project.read_text())
        data["tools"]["pxdesign"] = {"sampling": {"preset": preset}}
        project.write_text(yaml.safe_dump(data))

    async def exercise():
        app = tui.SetupApp(config=project)
        async with app.run_test(size=(80, 24)) as pilot:
            set_input(app, "search", "pxdesign")
            await pilot.pause()
            await press_button(app, pilot, "choose-tool")
            set_input(app, "directory", root)
            await press_button(app, pilot, "preview-inputs")
            assert app.step == "review", app.status_text
            assert "sampling.preset" not in app.text_fields
            await press_button(app, pilot, "use-existing")
            await finish_operation(app)
            assert app.step == "success", app.status_text
            registered = load_project(project)[0].tools["pxdesign"]
            assert registered["runtime"]["container"] == str(image)
            assert registered.get("sampling", {}).get("preset") == preset
            assert "--replace-registration" not in app.last_command
            assert image.read_bytes() == SIF

    asyncio.run(exercise())


@pytest.mark.parametrize("size", [(80, 24), (120, 40)])
def test_prior_registration_requires_explicit_replacement_and_fresh_review(project, tmp_path, size):
    old = rfd4_assets(tmp_path)
    new = tmp_path / "new installation"
    new.mkdir()
    (new / "rfd4_proteina.sif").write_bytes(SIF)
    weights = new / "weights"
    weights.mkdir()
    (weights / "config.json").write_text("{}")
    (weights / "model.safetensors").write_bytes(b"new fixture")
    data = yaml.safe_load(project.read_text())
    old_runtime = {"container": str(old / "rfd4_proteina.sif"),
                   "checkpoint_dir": str(old / "weights"), "checkpoint_revision": "a" * 40}
    data["tools"]["rfd4_proteina"] = {"runtime": old_runtime, "sampling": {"seed_base": 42}}
    project.write_text(yaml.safe_dump(data))
    before = project.read_bytes()
    new_runtime = {"container": str(new / "rfd4_proteina.sif"),
                   "checkpoint_dir": str(weights), "checkpoint_revision": "b" * 40}
    prior = {**data, "project_dir": str(new),
             "tools": {"rfd4_proteina": {"runtime": new_runtime}}}
    (new / "bindocracy.yaml").write_text(yaml.safe_dump(prior))
    old_files = {path: path.read_bytes() for path in old.rglob("*") if path.is_file()}
    campaign = project.parent / "existing campaign.yaml"
    campaign.write_text(yaml.safe_dump({"tools": data["tools"]}))
    campaign_before = campaign.read_bytes()

    async def exercise():
        app = tui.SetupApp(config=project)
        async with app.run_test(size=size) as pilot:
            await select_rfd4(app, pilot)
            replacement = app.query_one("#replace-registration", Checkbox)
            assert app.query_one("#replacement-section").display
            assert not replacement.value
            assert app.query_one(f"#{app.asset_fields['image']}", Input).value == old_runtime["container"]
            set_input(app, "directory", new)
            await pilot.pause()
            assert app.query_one(f"#{app.asset_fields['image']}", Input).value == ""
            assert app.query_one(f"#{app.text_fields['runtime.checkpoint_revision']}", Input).value == ""
            await press_button(app, pilot, "preview-inputs")
            assert app.step == "configure"
            assert "Refusing to overwrite" in app.status_text
            assert project.read_bytes() == before
            replacement.value = True
            await press_button(app, pilot, "preview-inputs")
            assert app.step == "review", app.status_text
            summary = str(app.query_one("#preview", Static).render())
            for field in ("container", "checkpoint_dir", "checkpoint_revision"):
                assert f"runtime.{field} (changed)" in summary
                assert f"Old: {old_runtime[field]}" in summary
                assert f"Proposed: {new_runtime[field]}" in summary
            assert "Old assets and campaigns stay unchanged" in summary
            assert app.query_one("#use-existing").region.right <= size[0]
            assert app.query_one("#use-existing").region.bottom <= size[1]
            replacement.value = False
            await pilot.pause()
            assert app.step == "configure" and not app.checked
            app.action_link()
            assert app.operation is None
            await press_button(app, pilot, "preview-inputs")
            assert app.step == "configure"
            replacement.value = True
            await press_button(app, pilot, "preview-inputs")
            await press_button(app, pilot, "use-existing")
            await finish_operation(app)
            assert app.step == "success", app.status_text
            assert "--replace-registration" in app.last_command
            saved = load_project(project)[0].tools["rfd4_proteina"]
            assert saved["runtime"] == new_runtime
            assert saved["sampling"]["seed_base"] == 42

    asyncio.run(exercise())
    assert {path: path.read_bytes() for path in old_files} == old_files
    assert campaign.read_bytes() == campaign_before


def test_only_image_reveals_missing_requirements_without_registration(project, tmp_path):
    root = tmp_path / "image only"
    root.mkdir()
    (root / "rfd4_proteina.sif").write_bytes(SIF)

    async def exercise():
        app = tui.SetupApp(config=project)
        async with app.run_test(size=(80, 24)) as pilot:
            await select_rfd4(app, pilot)
            set_input(app, "directory", root)
            await press_button(app, pilot, "preview-inputs")
            assert app.step == "configure"
            assert app.query_one(f"#{app.asset_fields['weights']}-row").display
            assert not app.query_one(f"#{app.asset_fields['image']}-row").display
            assert app.query_one(f"#{app.asset_fields['image']}", Input).value == str(root / "rfd4_proteina.sif")
            assert app.query_one(f"#{app.text_fields['runtime.checkpoint_revision']}-row").display
            assert "not found" in str(app.query_one(f"#{app.asset_fields['weights']}-error", Static).render())
            app.action_link()  # keyboard/programmatic action cannot bypass review
            assert app.operation is None
            app.query_one("#mode", Select).value = "install"
            await pilot.pause()
            app.query_one("#recipe", Select).value = "rfd4-weights"
            await pilot.pause()
            await press_button(app, pilot, "preview-inputs")
            assert app.step == "review", app.status_text
            assert "Will download" in str(app.query_one("#checklist", Static).render())
            assert "a06e2509" in str(app.query_one("#preview", Static).render())
            assert app.completed == [] and app.last_command is None
            assert load_project(project)[0].tools == {}

    asyncio.run(exercise())


def test_registered_download_review_uses_new_layout_and_pinned_provenance(project, tmp_path):
    old = rfd4_assets(tmp_path)
    data = yaml.safe_load(project.read_text())
    data["tools"]["rfd4_proteina"] = {"runtime": {
        "container": str(old / "rfd4_proteina.sif"), "checkpoint_dir": str(old / "weights"),
        "checkpoint_revision": "old-model-revision",
    }}
    project.write_text(yaml.safe_dump(data))
    before = project.read_bytes()

    async def exercise():
        app = tui.SetupApp(config=project)
        async with app.run_test(size=(80, 24)) as pilot:
            await select_rfd4(app, pilot)
            set_input(app, "directory", old)
            app.query_one("#mode", Select).value = "install"
            await pilot.pause()
            app.query_one("#recipe", Select).value = "rfd4-weights"
            await pilot.pause()
            expected_root = Path(data["images_dir"]) / "tools"
            assert app.query_one("#root", Input).value == str(expected_root)
            await press_button(app, pilot, "preview-inputs")
            assert app.step == "configure"
            assert "Refusing to overwrite" in app.status_text
            app.query_one("#replace-registration", Checkbox).value = True
            await press_button(app, pilot, "preview-inputs")
            assert app.step == "review", app.status_text
            summary = str(app.query_one("#preview", Static).render())
            content = expected_root / "rfd4_proteina" / f"{app.recipe.id}-{app.recipe.version}" / "content"
            assert f"Install into: {content}" in summary
            assert f"Old: {old / 'weights'}" in summary
            assert f"Proposed: {content / 'weights'}" in summary
            assert "Old: old-model-revision" in summary
            assert f"Proposed: {app.recipe.settings['runtime.checkpoint_revision']}" in summary
            assert not content.exists()
            assert app.last_command is None and app.completed == []

    asyncio.run(exercise())
    assert project.read_bytes() == before


def test_ambiguous_image_and_missing_revision_correct_then_register(project, tmp_path):
    root = rfd4_assets(tmp_path)
    (root / "rfd4_proteina.sif").rename(root / "first.sif")
    (root / "second.sif").write_bytes(SIF)

    async def exercise():
        app = tui.SetupApp(config=project)
        async with app.run_test(size=(80, 24)) as pilot:
            await select_rfd4(app, pilot)
            set_input(app, "directory", root)
            await press_button(app, pilot, "preview-inputs")
            image_field = app.asset_fields["image"]
            assert app.query_one(f"#{image_field}", Input).value == ""
            assert "ambiguous" in str(app.query_one(f"#{image_field}-error", Static).render())
            set_input(app, image_field, root / "first.sif")
            await press_button(app, pilot, "preview-inputs")
            assert app.step == "configure"
            revision_field = app.text_fields["runtime.checkpoint_revision"]
            set_input(app, revision_field, "${revision}")
            await press_button(app, pilot, "preview-inputs")
            assert app.step == "configure"
            assert app.query_one(f"#{revision_field}").has_class("invalid")
            set_input(app, revision_field, "b" * 40)
            await press_button(app, pilot, "preview-inputs")
            assert app.step == "review", app.status_text
            assert not app.query_one("#configure").display
            assert not app.query_one("#install").display
            await press_button(app, pilot, "use-existing")
            await finish_operation(app)
            assert app.step == "success", app.status_text
            runtime = load_project(project)[0].tools["rfd4_proteina"]["runtime"]
            assert runtime["container"] == str(root / "first.sif")
            assert runtime["checkpoint_dir"] == str(root / "weights")
            assert runtime["checkpoint_revision"] == "b" * 40
            receipt = Path(app.completed[-1]["receipt"])
            assert receipt.parent == Path(app.completed[-1]["installation"])
            assert json.loads(receipt.read_text())["runtime_qualified"] is False
            assert (root / "first.sif").read_bytes() == SIF
            await press_button(app, pilot, "another")
            assert app.step == "browse"

    asyncio.run(exercise())


@pytest.mark.parametrize("source", ["previous-project", "managed-receipt"])
def test_matching_provenance_is_inherited_and_review_invalidated(project, tmp_path, source):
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
        async with app.run_test(size=(80, 24)) as pilot:
            await select_rfd4(app, pilot)
            set_input(app, "directory", prior)
            await press_button(app, pilot, "preview-inputs")
            assert app.step == "review", app.status_text
            assert app.query_one(f"#{app.asset_fields['weights']}", Input).value == str(root / "weights")
            assert app.query_one(f"#{app.text_fields['runtime.checkpoint_revision']}", Input).value == "c" * 40
            replacement = tmp_path / "other.sif"
            replacement.write_bytes(SIF)
            set_input(app, app.asset_fields["image"], replacement)
            await pilot.pause()
            assert app.step == "configure"
            assert app.query_one(f"#{app.text_fields['runtime.checkpoint_revision']}", Input).value == ""
            app.action_link()
            assert app.completed == [] and app.last_command is None
            await press_button(app, pilot, "preview-inputs")
            assert app.step == "configure"

    asyncio.run(exercise())


def test_license_gate_then_real_install_of_local_assets(project, tmp_path):
    path = local_recipe(tmp_path, license_required=True)
    image = tmp_path / "model.sif"
    image.write_bytes(SIF)

    async def exercise():
        app = tui.SetupApp(config=project)
        async with app.run_test(size=(80, 24)) as pilot:
            await load_recipe(app, pilot, path, install=True)
            set_input(app, "directory", tmp_path)
            await press_button(app, pilot, "preview-inputs")
            assert app.step == "review", app.status_text
            assert not app.query_one("#allow-build").display
            await press_button(app, pilot, "install")
            assert "License approval required" in app.status_text
            assert app.operation is None
            app.query_one("#accept-license", Checkbox).value = True
            await press_button(app, pilot, "install")
            await finish_operation(app)
            assert app.step == "success", app.status_text
            assert load_project(project)[0].tools["boltzgen"]["runtime"]["container"] == str(image)
            assert "tools-install" in app.last_command
            assert "--accept-license" in app.last_command
            assert "--local-build" not in app.last_command

    asyncio.run(exercise())


def test_invalid_sif_is_inline_and_can_be_replaced(project, tmp_path):
    path = local_recipe(tmp_path)
    image = tmp_path / "model.sif"
    image.write_text("not a container")

    async def exercise():
        app = tui.SetupApp(config=project)
        async with app.run_test(size=(80, 24)) as pilot:
            await load_recipe(app, pilot, path)
            set_input(app, "directory", tmp_path)
            await press_button(app, pilot, "preview-inputs")
            assert app.step == "configure"
            assert "SIF" in str(app.query_one("#asset-0-error", Static).render())
            assert app.query_one("#asset-0-row").display
            image.write_bytes(SIF)
            await press_button(app, pilot, "preview-inputs")
            assert app.step == "review", app.status_text
            await pilot.press("escape")
            assert app.step == "configure"
            assert load_project(project)[0].tools == {}

    asyncio.run(exercise())


def test_success_envelope_without_registration_is_not_success(project, tmp_path, monkeypatch):
    path = local_recipe(tmp_path)
    (tmp_path / "model.sif").write_bytes(SIF)
    real_spawn = asyncio.create_subprocess_exec

    async def spawn(*args, **kwargs):
        return await real_spawn(sys.executable, "-c",
            "import json; print(json.dumps({'ok': True, 'result': {'tool': 'boltzgen'}}))", **kwargs)

    monkeypatch.setattr(tui.asyncio, "create_subprocess_exec", spawn)

    async def exercise():
        app = tui.SetupApp(config=project)
        async with app.run_test(size=(80, 24)) as pilot:
            await load_recipe(app, pilot, path)
            set_input(app, "directory", tmp_path)
            await press_button(app, pilot, "preview-inputs")
            await press_button(app, pilot, "use-existing")
            await finish_operation(app)
            assert "does not match a registered tool" in app.status_text
            assert app.step == "configure" and not app.busy
            assert app.completed == [] and load_project(project)[0].tools == {}

    asyncio.run(exercise())


def test_build_approval_cancel_process_and_return_to_search(project, tmp_path, monkeypatch):
    path = local_recipe(tmp_path, build=True)
    real_spawn = asyncio.create_subprocess_exec
    before = project.read_bytes()

    async def exercise():
        started = asyncio.Event()
        child = None

        async def spawn(*args, **kwargs):
            nonlocal child
            assert args[:5] == (sys.executable, "-m", "bindocracy.cli", "--json", "tools-install")
            assert "--allow-build" in args and "--local-build" not in args
            assert kwargs["start_new_session"] is True
            child = await real_spawn(sys.executable, "-c",
                "import sys,time; sys.stderr.write('waiting for allocation\\n'); sys.stderr.flush(); time.sleep(60)",
                **kwargs)
            started.set()
            return child

        monkeypatch.setattr(tui.asyncio, "create_subprocess_exec", spawn)
        app = tui.SetupApp(config=project)
        async with app.run_test(size=(80, 24)) as pilot:
            await load_recipe(app, pilot, path, install=True)
            await press_button(app, pilot, "preview-inputs")
            assert app.step == "review", app.status_text
            assert "controllers/cpu" in str(app.query_one("#preview", Static).render())
            await press_button(app, pilot, "install")
            assert "Build approval required" in app.status_text
            assert app.operation is None
            app.query_one("#allow-build", Checkbox).value = True
            await press_button(app, pilot, "install")
            await asyncio.wait_for(started.wait(), timeout=5)
            await pilot.press("escape")
            await finish_operation(app)
            assert child.returncode == -signal.SIGTERM
            assert app.completed == [] and not app.busy
            assert app.step == "configure"
            assert "Cancelled" in app.status_text
            with pytest.raises(ProcessLookupError):
                os.killpg(child.pid, 0)
            await pilot.press("ctrl+f")
            set_input(app, "search", "rfd4")
            await pilot.pause()
            assert app.selected_tool == "rfd4_proteina"

    asyncio.run(exercise())
    assert project.read_bytes() == before
