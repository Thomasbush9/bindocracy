"""Guided terminal workflows; fixture SIFs are never runtime qualification."""
import asyncio
import json
import os
import signal
import sys
from pathlib import Path

import pytest
import yaml
from test_provisioning import SIF, mock_download
from test_provisioning import project as project  # noqa: PLC0414 -- expose pytest fixture
from test_weights import bundle
from textual.widgets import Button, Checkbox, Collapsible, Input, Select, Static, Tabs

from bindocracy.onboarding.project import load_project
from bindocracy.provisioning import tui, weights


@pytest.mark.parametrize("size", [(80, 24), (120, 40)])
def test_user_environment_save_keeps_global_config_without_scheduler(tmp_path, monkeypatch, size):
    from bindocracy.onboarding.environment import initialize

    config = tmp_path / "user" / "config.yaml"
    monkeypatch.setenv("BINDOCRACY_CONFIG", str(config))
    monkeypatch.delenv("BINDOCRACY_CACHE", raising=False)
    image = tmp_path / "existing.sif"
    image.write_bytes(SIF)
    initialize(cache=tmp_path / "cache", overrides={"tools.boltzgen.runtime.container": str(image)})

    async def exercise():
        app = tui.SetupApp(config=config)
        async with app.run_test(size=size) as pilot:
            await pilot.pause()
            assert app.step == "project", app.status_text
            assert app.query_one("#sections", Tabs).active == "general-tab"
            assert not app.query_one("#project-location").display
            await pilot.press("ctrl+f")
            await pilot.pause()
            set_input(app, "search", "rfd4")
            await pilot.pause()
            assert app.step == "browse", app.status_text
            assert app.selected_tool == "rfd4_proteina"
            await pilot.click("#general-tab")
            await pilot.pause()
            set_input(app, "images-dir", tmp_path / "new-cache")
            await press_button(app, pilot, "save-project")
            assert app.project_path == config
            assert app.step == "project", app.status_text
            await pilot.click("#tools-tab")
            await pilot.pause()
            assert app.step == "browse", app.status_text
            assert app.query_one("#root", Input).value == str(tmp_path / "new-cache" / "tools")
            await press_button(app, pilot, "done")

        reopened = tui.SetupApp(config=config)
        async with reopened.run_test(size=size) as pilot:
            assert reopened.query_one("#images-dir", Input).value == str(tmp_path / "new-cache")
            await pilot.press("escape")
        assert reopened.return_value is not None

    asyncio.run(exercise())
    saved, _ = load_project(config)
    assert saved.images_dir == tmp_path / "new-cache"
    assert saved.cluster is None and saved.site is None
    assert saved.tools["boltzgen"]["runtime"]["container"] == str(image)
    assert not (config.parent / "bindocracy.yaml").exists()


def test_general_cache_override_is_visible_and_not_editable(tmp_path, monkeypatch):
    from bindocracy.onboarding.environment import initialize

    config = tmp_path / "user" / "config.yaml"
    monkeypatch.setenv("BINDOCRACY_CONFIG", str(config))
    monkeypatch.delenv("BINDOCRACY_CACHE", raising=False)
    initialize(cache=tmp_path / "original")
    monkeypatch.setenv("BINDOCRACY_CACHE", str(tmp_path / "override"))

    async def exercise():
        app = tui.SetupApp(config=config)
        async with app.run_test(size=(80, 24)) as pilot:
            cache = app.query_one("#images-dir", Input)
            assert cache.disabled
            assert cache.value == str(tmp_path / "override")
            assert "BINDOCRACY_CACHE" in str(app.query_one("#cache-override", Static).render())
            await press_button(app, pilot, "save-project")
        assert load_project(config)[0].images_dir == tmp_path / "override"

    asyncio.run(exercise())


def test_general_scheduler_defaults_persist_and_can_be_disabled(tmp_path, monkeypatch):
    from bindocracy.onboarding.environment import initialize

    config = tmp_path / "user" / "config.yaml"
    monkeypatch.setenv("BINDOCRACY_CONFIG", str(config))
    monkeypatch.delenv("BINDOCRACY_CACHE", raising=False)
    initialize(cache=tmp_path / "cache")

    async def exercise():
        app = tui.SetupApp(config=config)
        async with app.run_test(size=(100, 30)) as pilot:
            app.query_one("#execution-settings", Collapsible).collapsed = False
            set_input(app, "account", "workers")
            set_input(app, "partition", "gpu")
            set_input(app, "controller-partition", "cpu")
            await press_button(app, pilot, "save-project")
            saved, _ = load_project(config)
            assert saved.cluster is not None, app.status_text
            assert saved.cluster.account == "workers"
            assert saved.site.controller.account == "workers"
            assert saved.cluster.default_partition == "gpu"
            assert saved.site.controller.partition == "cpu"
            for identifier in ("account", "partition", "controller-account", "controller-partition"):
                set_input(app, identifier, "")
            await press_button(app, pilot, "save-project")
            saved, _ = load_project(config)
            assert saved.cluster is None and saved.site is None

    asyncio.run(exercise())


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


@pytest.mark.parametrize("size", [(80, 24), (120, 40)])
def test_model_weights_license_and_existing_archive_error_use_public_cli(project, tmp_path, size):
    root = tmp_path / "untracked weights"
    (root / "alphafold/params").mkdir(parents=True)
    (root / "alphafold/params/keep.npz").write_bytes(b"user data")
    before = project.read_bytes()

    async def exercise():
        app = tui.SetupApp(config=project)
        async with app.run_test(size=size) as pilot:
            await press_button(app, pilot, "weights")
            assert app.step == "weights"
            assert not app.query_one("#tool-form").display
            app.query_one("#weight-model", Select).value = "af2"
            await pilot.pause()
            info = str(app.query_one("#weight-info", Static).render())
            assert "multimer" in info and "CC-BY-4.0" in info
            set_input(app, "weight-directory", root)
            await press_button(app, pilot, "weights-download")
            assert app.operation is None
            assert "license acceptance" in app.status_text
            app.query_one("#weight-license", Checkbox).value = True
            await press_button(app, pilot, "weights-download")
            await finish_operation(app)
            assert app.step == "weights"
            assert "Untracked archive directory" in app.status_text
            assert app.last_command[:5] == [sys.executable, "-m", "bindocracy.cli", "--json", "weights-install"]
            assert "no success" not in app.status_text.lower()  # Explicit failure, not cancellation.
            await pilot.press("escape")
            assert app.step == "browse"

    asyncio.run(exercise())
    assert project.read_bytes() == before
    assert (root / "alphafold/params/keep.npz").read_bytes() == b"user data"


@pytest.mark.parametrize("size", [(80, 24), (120, 40)])
def test_weight_status_follows_model_directory_and_existing_downloads(project, tmp_path, monkeypatch, size):
    model = bundle()
    monkeypatch.setattr(tui, "weight_bundles", lambda: {
        "boltz2": model, "af2": bundle(paths=("alphafold/params.npz",))})
    root = load_project(project)[0].images_dir / "weights"
    mock_download(monkeypatch, b"model-data")
    weights.acquire_weights(model, root, accept_license=True)
    before = project.read_bytes()

    async def exercise():
        app = tui.SetupApp(config=project)
        async with app.run_test(size=size) as pilot:
            await press_button(app, pilot, "weights")
            await app.workers.wait_for_complete()
            status = app.query_one("#weight-status", Static)
            button = app.query_one("#weights-download", Button)
            assert "Already downloaded" in str(status.render())
            assert str(button.label) == "Verify / register"
            assert "Quick file check only" in str(status.render())
            app.query_one("#weight-model", Select).value = "af2"
            await pilot.pause()
            await app.workers.wait_for_complete()
            assert "Not downloaded" in str(status.render())
            assert str(button.label) == "Download weights"
            app.query_one("#weight-model", Select).value = "boltz2"
            await pilot.pause()
            set_input(app, "weight-directory", tmp_path / "another library")
            await pilot.pause()
            await app.workers.wait_for_complete()
            assert "Not downloaded" in str(status.render())
            set_input(app, "weight-directory", root)
            await pilot.pause()
            await app.workers.wait_for_complete()
            assert "Already downloaded" in str(status.render())
            (root / "boltz/model.ckpt").unlink()
            await pilot.press("escape")
            await press_button(app, pilot, "weights")
            await app.workers.wait_for_complete()
            assert "Incomplete download" in str(status.render())
            assert str(button.label) == "Complete download"
            set_input(app, "weight-directory", "")
            await pilot.pause()
            await app.workers.wait_for_complete()
            assert "Choose a weights directory" in str(status.render())

    asyncio.run(exercise())
    assert project.read_bytes() == before
    assert not (tmp_path / "another library").exists()


def test_weight_status_refreshes_after_download_without_reopening(project, monkeypatch):
    model = bundle()
    monkeypatch.setattr(tui, "weight_bundles", lambda: {"boltz2": model})
    mock_download(monkeypatch, b"model-data")

    async def exercise():
        app = tui.SetupApp(config=project)
        async with app.run_test(size=(120, 40)) as pilot:
            await press_button(app, pilot, "weights")
            await app.workers.wait_for_complete()
            status = app.query_one("#weight-status", Static)
            assert "Not downloaded" in str(status.render())
            root = Path(app.query_one("#weight-directory", Input).value)

            async def acquire_fixture(command):
                result = weights.acquire_weights(model, root, accept_license=True)
                return {**result, "model": "boltz2", "registered": False}

            monkeypatch.setattr(app, "_run_command", acquire_fixture)
            app.query_one("#weight-license", Checkbox).value = True
            await press_button(app, pilot, "weights-download")
            await finish_operation(app)
            await app.workers.wait_for_complete()
            assert "Weights verified" in app.status_text
            assert "Already downloaded" in str(status.render())
            assert str(app.query_one("#weights-download", Button).label) == "Verify / register"
            assert (root / "boltz/model.ckpt").read_bytes() == b"model-data"

    asyncio.run(exercise())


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
            set_input(app, "search", "chai1")
            await pilot.pause()
            assert app.selected_tool == "chai1"
            set_input(app, "search", "no-such-tool")
            await pilot.pause()
            assert app.query_one("#choose-tool").disabled
            assert app.selected_tool is None

    asyncio.run(exercise())
    assert project.read_bytes() == before


@pytest.mark.parametrize("query", ["SCORER-MOSAIC-BOLTZ2", "Boltz2 scorer", "Protenix"])
def test_scorer_search_exposes_boltz2_install_and_weight_downloads(project, query):
    before = project.read_bytes()

    async def exercise():
        app = tui.SetupApp(config=project)
        async with app.run_test(size=(80, 24)) as pilot:
            set_input(app, "search", query)
            await pilot.pause()
            assert app.selected_tool == "scorer"
            await press_button(app, pilot, "choose-tool")
            app.query_one("#mode", Select).value = "install"
            await pilot.pause()
            assert app.recipe_key == "scorer-mosaic-boltz2"
            guidance = str(app.query_one("#requirements-help", Static).render())
            assert "other Mosaic models are not installed" in guidance
            assert "download Boltz2 weights" in guidance
            checklist = str(app.query_one("#checklist", Static).render())
            assert "Container image (.sif) — Will build" in checklist
            assert "Checkpoint — Will download" in checklist
            await press_button(app, pilot, "preview-inputs")
            assert app.step == "review", app.status_text
            preview = str(app.query_one("#preview", Static).render())
            assert "weights/boltz/boltz2_conf.ckpt" in preview
            assert "weights/boltz/ccd.pkl" in preview
            assert "weights/boltz/mols" in preview
            assert "Slurm controllers/cpu" in preview
            assert app.query_one("#install").display
            assert not app.query_one("#allow-build", Checkbox).value
            assert app.process is None

    asyncio.run(exercise())
    assert project.read_bytes() == before


def test_scorer_link_requests_missing_weights_and_wrapper_before_registration(project, tmp_path):
    root = tmp_path / "scoring assets"
    root.mkdir()
    (root / "mosaic.sif").write_bytes(SIF)
    before = project.read_bytes()

    async def exercise():
        app = tui.SetupApp(config=project)
        async with app.run_test(size=(80, 24)) as pilot:
            set_input(app, "search", "scorer-local")
            await pilot.pause()
            assert app.selected_tool == "scorer"
            await press_button(app, pilot, "choose-tool")
            set_input(app, "directory", root)
            await press_button(app, pilot, "preview-inputs")
            assert app.step == "configure"
            assert not app.query_one("#use-existing").display
            for key in ("weights", "wrapper"):
                assert app.query_one(f"#{app.asset_fields[key]}-row").display
                assert key in app._field_issues
            assert project.read_bytes() == before

            # Static registration fixtures, not usable model assets.
            (root / "weights").mkdir()
            (root / "mosaic-exec.sh").write_text("#!/bin/sh\nexit 1\n")
            await press_button(app, pilot, "preview-inputs")
            assert app.step == "review", app.status_text
            app.query_one("#accept-license", Checkbox).value = True
            await press_button(app, pilot, "use-existing")
            await finish_operation(app)
            assert app.step == "success", app.status_text
            saved, _ = load_project(project)
            runtime = saved.tools["scorer"]["runtime"]
            assert runtime["container"] == str(root / "mosaic.sif")
            assert runtime["weights"] == str(root / "weights")
            assert runtime["exec_wrapper"] == str(root / "mosaic-exec.sh")

    asyncio.run(exercise())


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
            assert app.recipe is not None
            assert any(asset.type == "build" for asset in app.recipe.assets)
            assert app.query_one("#preview-inputs").display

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
            assert app.last_command[4:6] == ["tools", "install"]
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
            assert args[:6] == (sys.executable, "-m", "bindocracy.cli", "--json", "tools", "install")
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
