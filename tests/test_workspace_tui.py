"""Targets and campaigns in the terminal app: real CLI jobs, no scheduler."""
from __future__ import annotations

import asyncio
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import test_launch_execution as fixtures
import test_target_creation as target_fixtures
import yaml
from textual.screen import ModalScreen
from textual.widgets import DataTable, Input, SelectionList, Static

from bindocracy import workspace_tui
from bindocracy.onboarding.project import load_project
from bindocracy.provisioning import tui
from bindocracy.workspace_tui import RunEditor, Sheet, WorkspaceApp

campaign = fixtures.campaign
onboarded = fixtures.onboarded
creation_request = target_fixtures.creation_request
SIZES = [(80, 24), (120, 40)]


@pytest.fixture(autouse=True)
def isolated_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("BINDOCRACY_CONFIG", str(tmp_path / "home/config.yaml"))
    monkeypatch.delenv("BINDOCRACY_THEME", raising=False)
    monkeypatch.chdir(tmp_path)


async def until(pilot, condition, timeout=30.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out waiting for the interface"
        await pilot.pause(0.05)


def names(app):
    table = app.query_one("#table", DataTable)
    return [str(table.get_row(row.key)[1]).strip() for row in table.ordered_rows]


def detail(app):
    return str(app.query_one("#detail", Static).render())


async def opened(app, pilot, section):
    await until(pilot, lambda: app.workspace is not None and app.rows)
    await pilot.press(str(workspace_tui.SECTIONS.index(section) + 1))
    await pilot.pause()


@pytest.mark.parametrize("size", SIZES)
def test_sections_list_targets_and_campaigns_and_keep_tool_keys_apart(onboarded, campaign, size):
    project = load_project(onboarded[0], validate_installation=False)[1]

    async def exercise():
        app = WorkspaceApp(config=project)
        async with app.run_test(size=size) as pilot:
            await until(pilot, lambda: app.workspace is not None and app.rows)
            assert app.section == "tools" and "rfd4_proteina" in {row["id"] for row in app.rows}
            assert app.check_action("install", ()) and not app.check_action("campaign", ())
            await pilot.press("2")
            await pilot.pause()
            assert names(app) == ["target"] and "c new campaign" in detail(app)
            assert "target-screen" in detail(app)  # the campaign already using this target
            assert not app.check_action("install", ()) and app.check_action("campaign", ())
            await pilot.press("i", "space")  # tool keys do nothing here
            await pilot.pause()
            assert not isinstance(app.screen, ModalScreen) and not app.marked
            await pilot.press("3")
            await pilot.pause()
            assert names(app) == ["target-screen"] and "No runs yet" in detail(app)
            assert app.check_action("start", ()) and not app.check_action("add", ())
            await pilot.press("1")
            await pilot.pause()
            assert "rfd4_proteina" in {row.key.value for row in app.query_one("#table", DataTable).ordered_rows}

    asyncio.run(exercise())


def test_new_run_is_a_draft_that_can_be_edited_and_reviewed_before_any_submission(onboarded, campaign):
    project = load_project(onboarded[0], validate_installation=False)[1]

    async def exercise():
        app = WorkspaceApp(config=project, section="campaigns")
        async with app.run_test(size=(120, 40)) as pilot:
            await until(pilot, lambda: app.workspace is not None and names(app) == ["target-screen"])
            await pilot.press("n")
            await until(pilot, lambda: isinstance(app.screen, Sheet))
            sheet = app.screen
            await pilot.press("ctrl+s")  # nothing selected yet
            await pilot.pause()
            assert not app.batch.jobs
            await pilot.press("n")
            await until(pilot, lambda: isinstance(app.screen, Sheet) and app.screen is not sheet)
            app.screen.query_one("#sheet-1", Input).value = "17"
            app.screen.query_one("#sheet-2", SelectionList).select("rfd4_proteina")
            app.screen.query_one("#sheet-3", SelectionList).select("sequence")
            await pilot.press("ctrl+s")
            await until(pilot, lambda: app.batch.jobs and app.batch.jobs[-1].state in {"succeeded", "failed"})
            assert app.batch.jobs[-1].state == "succeeded", app.batch.jobs[-1].error
            await until(pilot, lambda: names(app) == ["target-screen", "screen"])
            assert app.current.endswith("|screen") and "○ draft" in detail(app)
            assert "rfd4_proteina" in detail(app) and "sequence" in detail(app)

            await pilot.press("e")
            await until(pilot, lambda: isinstance(app.screen, RunEditor))
            app.screen.query_one("#configuration-enabled").value = False
            await pilot.press("ctrl+s")
            await until(pilot, lambda: not isinstance(app.screen, RunEditor))
            await until(pilot, lambda: "disabled" in detail(app))
            await pilot.press("s")  # a disabled run cannot be started
            await pilot.pause()
            assert not isinstance(app.screen, ModalScreen)

            await pilot.press("e")
            await until(pilot, lambda: isinstance(app.screen, RunEditor))
            app.screen.query_one("#configuration-enabled").value = True
            await pilot.press("ctrl+s")
            await until(pilot, lambda: "○ draft" in detail(app))
            jobs = len(app.batch.jobs)
            await pilot.press("s")
            await until(pilot, lambda: isinstance(app.screen, tui.Confirm))
            review = str(app.screen.query_one("#review", Static).render())
            assert "run screen" in review and "2 workers" in review and "Submit the controller" in review
            await pilot.press("enter")  # not approved: nothing starts
            await pilot.pause()
            assert isinstance(app.screen, tui.Confirm) and len(app.batch.jobs) == jobs
            await pilot.press("escape")
        assert not (campaign / "runs/screen/execution.json").exists()

    asyncio.run(exercise())
    document = yaml.safe_load((campaign / "runs/screen/run.yaml").read_text())
    assert document["enabled"] and list(document["generators"]) == ["rfd4_proteina"]


def test_target_and_campaign_dialogs_run_the_public_commands(onboarded, tmp_path):
    project = load_project(onboarded[0], validate_installation=False)[1]

    async def exercise():
        app = WorkspaceApp(config=project, section="targets")
        async with app.run_test(size=(120, 40)) as pilot:
            await until(pilot, lambda: app.workspace is not None and names(app) == ["target"])
            await pilot.press("n")  # no scorer weights in this project
            await pilot.pause()
            assert not isinstance(app.screen, ModalScreen)
            await pilot.press("a")
            await until(pilot, lambda: isinstance(app.screen, Sheet))
            app.screen.query_one("#sheet-0", Input).value = "missing"
            app.screen.query_one("#sheet-1", Input).value = str(tmp_path / "nowhere")
            await pilot.press("ctrl+s")
            await until(pilot, lambda: app.batch.jobs and app.batch.jobs[-1].state == "failed")
            assert "does not exist" in app.batch.jobs[-1].error and names(app) == ["target"]

            await pilot.press("enter")  # a ready target: new campaign
            await until(pilot, lambda: isinstance(app.screen, Sheet))
            assert Path(app.screen.query_one("#sheet-0", Input).value) == tmp_path / "target-campaign"
            await pilot.press("enter")
            await until(pilot, lambda: app.batch.jobs[-1].state in {"succeeded", "failed"})
            assert app.batch.jobs[-1].state == "succeeded", app.batch.jobs[-1].error
            assert app.section == "campaigns"
            await until(pilot, lambda: names(app) == ["target-campaign"])
            assert "target target" in detail(app)
        assert (tmp_path / "target-campaign/campaign.yaml").is_file()

    asyncio.run(exercise())


def test_run_states_have_one_vocabulary():
    assert workspace_tui.run_state("EDITABLE")[1] == "draft"
    assert workspace_tui.run_state("DONE") == ("✓", "done", "green")
    assert workspace_tui.run_state("WAITING")[1] == "queued"
    assert workspace_tui.run_state("PREPARATION_FAILED") == ("✗", "preparation failed", "red")


def test_new_target_is_reviewed_then_runs_create_target_with_the_entered_science(
        onboarded, creation_request, monkeypatch, tmp_path):
    project = load_project(onboarded[0], validate_installation=False)[1]
    config, _ = creation_request
    monkeypatch.setattr("bindocracy.onboarding.model_inventory.scorer_models", lambda runtime: [
        {"name": "boltz2", "variants": [], "accepts_target_msa": True},
        {"name": "protenix", "variants": ["mini", "base"], "accepts_target_msa": True}])
    queued = []

    async def exercise():
        app = WorkspaceApp(config=project, section="targets")
        async with app.run_test(size=(120, 40)) as pilot:
            await until(pilot, lambda: app.workspace is not None and names(app) == ["target"])
            app.project = app.project.model_copy(update={
                "tools": {**app.project.tools, "scorer": {"runtime": config.runtime.model_dump(mode="json")}},
                "msa": config.msa, "cluster": config.cluster})
            monkeypatch.setattr(app, "queue", lambda spec: queued.append(spec) or True)
            await pilot.press("n")
            await until(pilot, lambda: isinstance(app.screen, Sheet))
            sheet = app.screen
            assert [str(option[0]) for option in sheet.fields[3]["options"]] == [
                "protenix:mini", "protenix:base", "boltz2"]
            sheet.query_one("#sheet-0", Input).value = "monomer"
            sheet.query_one("#sheet-1").text = ">my protein\nacde\nfghi\n"
            await pilot.press("ctrl+s")  # a diffusion model without sampling steps: back to the form
            await until(pilot, lambda: isinstance(app.screen, Sheet) and app.screen is not sheet)
            assert app.screen.query_one("#sheet-0", Input).value == "monomer" and not queued
            app.screen.query_one("#sheet-3").value = "boltz2"
            app.screen.query_one("#sheet-5", Input).value = "25"
            await pilot.press("ctrl+s")
            await until(pilot, lambda: isinstance(app.screen, tui.Confirm))
            review = str(app.screen.query_one("#review", Static).render())
            assert "monomer · 8 aa with boltz2" in review and "Submit the MSA search" in review
            await pilot.press("enter")
            await pilot.pause()
            assert not queued and not (tmp_path / "monomer.creation.yaml").exists()
            await pilot.press("a", "enter")
            await until(pilot, lambda: queued)

    asyncio.run(exercise())
    command = queued[0].command
    written = tmp_path / "monomer.creation.yaml"
    assert command[-7:] == ("create-target", "monomer", "--config", str(written), "--project", str(project), "--wait")
    document = yaml.safe_load(written.read_text())
    assert document["predictor"] == {"name": "boltz2", "recycling_steps": 3, "seed": 42, "num_samples": 1,
                                     "use_target_msa": True, "sampling_steps": 25}
    assert document["sequence"].split() == [">my", "protein", "acde", "fghi"]
    assert document["output"] == str(tmp_path / "monomer") and not {"runtime", "msa", "cluster"} & document.keys()


def test_first_run_welcome_tracks_setup_and_leads_to_settings(onboarded, campaign):
    project = load_project(onboarded[0], validate_installation=False)[1]

    async def exercise():
        app = WorkspaceApp(config=project, welcome=True)
        async with app.run_test(size=(80, 24)) as pilot:
            await until(pilot, lambda: isinstance(app.screen, workspace_tui.Welcome))
            steps = {label: (done, state) for done, label, state in app.screen.steps}
            assert steps["Slurm"][0] and steps["Target"] == (True, "target")
            assert steps["Campaign"] == (False, "1 campaigns, 0 runs") and not steps["Tools"][0]
            await pilot.press("escape")
            await pilot.pause()
            assert not isinstance(app.screen, ModalScreen)
            await pilot.press("question_mark")
            await until(pilot, lambda: isinstance(app.screen, workspace_tui.Welcome))
            await pilot.press("enter")
            await until(pilot, lambda: isinstance(app.screen, tui.Form))
            assert "Settings" in app.screen.heading

    asyncio.run(exercise())


def test_bare_command_opens_the_app_only_for_a_person_at_a_terminal(monkeypatch):
    from typer.testing import CliRunner

    from bindocracy import cli
    from bindocracy.onboarding import environment_cli

    opened = []
    monkeypatch.setattr(environment_cli, "open_app", opened.append)
    result = CliRunner().invoke(cli.app, [])
    assert result.exit_code == 0 and "Usage" in result.output and not opened  # piped: help, as before
    refused = CliRunner().invoke(cli.app, ["--json"])
    assert refused.exit_code == 2 and "Missing command" in refused.output and not opened
    monkeypatch.setattr(cli, "can_prompt", lambda: True)
    monkeypatch.setattr(cli, "sys", SimpleNamespace(stdout=SimpleNamespace(isatty=lambda: True)))
    result = CliRunner().invoke(cli.app, [])
    assert result.exit_code == 0 and opened == ["tools"] and "Usage" not in result.output
