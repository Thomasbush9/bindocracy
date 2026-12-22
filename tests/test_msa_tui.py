"""MSA setup through the terminal UI and real CLI; no runtime/GPU qualification."""
import asyncio

import pytest
from test_provisioning import project as project  # noqa: PLC0414 -- expose fixture
from test_setup_tui import finish_operation, press_button, set_input
from test_target_msa import msa_environment
from textual.widgets import Checkbox, Collapsible, Input, Select, Static

from bindocracy.onboarding.project import load_project
from bindocracy.provisioning.tui import SetupApp


@pytest.mark.parametrize("size", [(80, 24), (120, 40)])
def test_new_user_msa_setup_persists_resources_and_reopens(project, tmp_path, monkeypatch, size):
    _, config, _, calls, _ = msa_environment(tmp_path, monkeypatch)
    original, _ = load_project(project)

    async def exercise():
        app = SetupApp(config=project)
        async with app.run_test(size=size) as pilot:
            assert app.query_one("#msa").region.right <= size[0]
            await press_button(app, pilot, "msa")
            assert "Not configured" in str(app.query_one("#msa-feedback", Static).render())
            assert app.query_one("#msa-advanced", Collapsible).collapsed
            assert not app.query_one("#weights-form").display
            assert not app.query_one("#tool-form").display
            for name in ("container", "database", "cache"):
                set_input(app, f"msa-{name}", getattr(config, name))
            app.query_one("#msa-advanced", Collapsible).collapsed = False
            set_input(app, "msa-cpus", "3")
            set_input(app, "msa-memory", "24")
            set_input(app, "msa-walltime", "01:23:00")
            app.query_one("#msa-runtime", Select).value = "singularity"
            app.query_one("#msa-use-env", Checkbox).value = False
            assert "workers/gpu" in str(app.query_one("#msa-cluster", Static).render())
            await press_button(app, pilot, "msa-save")
            await finish_operation(app)
            await pilot.pause()
            assert "MSA settings saved" in app.status_text
            assert "target-msa TARGET" in str(app.query_one("#msa-feedback", Static).render())
            saved, _ = load_project(project)
            assert saved.msa.container == config.container
            assert saved.msa.database == config.database
            assert saved.msa.cache == config.cache
            assert saved.msa.resources.cpus == 3
            assert saved.msa.resources.memory_gb == 24
            assert saved.msa.resources.walltime == "01:23:00"
            assert saved.msa.runtime == "singularity" and not saved.msa.use_env
            assert saved.model_dump(exclude={"msa"}) == original.model_dump(exclude={"msa"})
            assert list(config.cache.iterdir()) == [] and calls == []
            await pilot.press("escape")
            assert app.step == "browse"
            await press_button(app, pilot, "msa")
            assert app.query_one("#msa-cpus", Input).value == "3"
            assert not app.query_one("#msa-use-env", Checkbox).value
            before = project.read_bytes()
            set_input(app, "msa-cache", tmp_path / "unsaved")
            await pilot.press("escape")
            await press_button(app, pilot, "msa")
            assert app.query_one("#msa-cache", Input).value == str(config.cache)
            assert project.read_bytes() == before

        reopened = SetupApp(config=project)
        async with reopened.run_test(size=size) as pilot:
            await press_button(reopened, pilot, "msa")
            assert reopened.query_one("#msa-walltime", Input).value == "01:23:00"
            assert reopened.query_one("#msa-cache", Input).value == str(config.cache)
            assert "Saved settings loaded" in str(reopened.query_one("#msa-feedback", Static).render())

    asyncio.run(exercise())


@pytest.mark.parametrize("failure, expected", [
    ("blank", "Required:"),
    ("missing-cache", "existing readable directory"),
    ("incomplete-database", "GPU-prepared"),
    ("bad-resources", "range"),
])
def test_msa_setup_errors_preserve_project_and_allow_correction(project, tmp_path, monkeypatch, failure, expected):
    _, config, _, calls, _ = msa_environment(tmp_path, monkeypatch)
    before = project.read_bytes()

    async def exercise():
        app = SetupApp(config=project)
        async with app.run_test(size=(80, 24)) as pilot:
            await press_button(app, pilot, "msa")
            for name in ("container", "database", "cache"):
                set_input(app, f"msa-{name}", getattr(config, name))
            if failure == "blank":
                set_input(app, "msa-cache", " ")
            elif failure == "missing-cache":
                set_input(app, "msa-cache", tmp_path / "missing")
            elif failure == "incomplete-database":
                (config.database / "colabfold_envdb_202108_db.GPU_READY").unlink()
            else:
                app.query_one("#msa-advanced", Collapsible).collapsed = False
                set_input(app, "msa-cpus", "0")
            await press_button(app, pilot, "msa-save")
            if failure != "blank":
                await finish_operation(app)
            await pilot.pause()
            feedback = str(app.query_one("#msa-feedback", Static).render())
            assert expected in feedback, feedback
            assert '"schema_version"' not in feedback
            assert project.read_bytes() == before
            assert not (tmp_path / "missing").exists()
            assert list(config.cache.iterdir()) == [] and calls == []
            set_input(app, "msa-cache", config.cache)
            set_input(app, "msa-cpus", "8")
            # Users may choose UniRef-only with an existing partial installation.
            app.query_one("#msa-use-env", Checkbox).value = False
            await press_button(app, pilot, "msa-save")
            await finish_operation(app)
            assert "MSA settings saved" in app.status_text
            assert load_project(project)[0].msa.cache == config.cache

    asyncio.run(exercise())


def test_unsaved_new_msa_setup_does_not_create_configuration(project, tmp_path):
    before = project.read_bytes()

    async def exercise():
        app = SetupApp(config=project)
        async with app.run_test(size=(80, 24)) as pilot:
            await press_button(app, pilot, "msa")
            set_input(app, "msa-container", tmp_path / "image.sif")
            await pilot.press("escape")
            await press_button(app, pilot, "msa")
            assert app.query_one("#msa-container", Input).value == ""
            await pilot.press("ctrl+q")

    asyncio.run(exercise())
    assert project.read_bytes() == before
