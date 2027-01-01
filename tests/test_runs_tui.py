"""Terminal run authoring stays editable and never dispatches work."""
import asyncio

import pytest
import test_launch_execution as fixtures
import yaml
from test_onboarding_cli import invoke
from test_run_inventory import configure_runtime, install_runtime
from textual.widgets import Input, SelectionList, Static
from typer.testing import CliRunner

from bindocracy.cli import app as cli_app
from bindocracy.launches import runs_cli, runs_tui
from bindocracy.launches.runs import installed_tools, new_run
from bindocracy.launches.runs_tui import NewRunApp

campaign = fixtures.campaign
onboarded = fixtures.onboarded


def feedback(app):
    return str(app.query_one("#feedback", Static).render())


@pytest.mark.parametrize("missing", ["generators", "scorers", "both"])
def test_empty_selections_stay_editable_without_files(campaign, missing):
    async def exercise():
        app = NewRunApp(campaign, "empty", binder_length=12)
        async with app.run_test(size=(80, 24)) as pilot:
            if missing == "scorers":
                app.query_one("#generators", SelectionList).select("rfd4_proteina")
            if missing == "generators":
                app.query_one("#scorers", SelectionList).select("sequence")
            await pilot.press("ctrl+s")
            assert "Select at least one generator and one scorer" in feedback(app)
            assert not list((campaign / "runs").iterdir())
            assert app.query_one("#binder-length", Input).value == "12"
            await pilot.press("escape")
        assert app.return_value is None

    asyncio.run(exercise())


@pytest.mark.parametrize("cancel", ["escape", "button"])
def test_cancel_discards_selected_tools_without_files(campaign, cancel):
    before = {path: path.read_bytes() for path in campaign.rglob("*") if path.is_file()}

    async def exercise():
        app = NewRunApp(campaign, "cancelled", generators=["rfd4_proteina"],
                        scorers=["sequence"], binder_length=12)
        async with app.run_test(size=(80, 24)) as pilot:
            app.query_one("#binder-length", Input).value = "30"
            if cancel == "button":
                await pilot.click("#cancel")
            else:
                await pilot.press(cancel)
        assert app.return_value is None

    asyncio.run(exercise())
    assert {path: path.read_bytes() for path in campaign.rglob("*") if path.is_file()} == before


@pytest.mark.parametrize("length", ["", "0", "-1", "1.5"])
def test_invalid_binder_length_keeps_form_editable(campaign, length):
    async def exercise():
        app = NewRunApp(campaign, "length", generators=["rfd4_proteina"], scorers=["sequence"])
        async with app.run_test(size=(80, 24)) as pilot:
            app.query_one("#binder-length", Input).value = length
            await pilot.press("ctrl+s")
            assert "Binder length must be a positive integer" in feedback(app)
            assert app.query_one("#generators", SelectionList).selected == ["rfd4_proteina"]
            assert app.query_one("#scorers", SelectionList).selected == ["sequence"]
            assert not list((campaign / "runs").iterdir())
            await pilot.press("escape")

    asyncio.run(exercise())


@pytest.mark.parametrize("size", [(80, 24), (120, 40)])
def test_service_failure_can_be_corrected_and_multiselection_saves_yaml(campaign, size):
    configure_runtime(campaign, install_runtime(campaign.parent / "scorer assets", "boltz2"))

    async def exercise():
        app = NewRunApp(campaign, "all", binder_length=12)
        async with app.run_test(size=size) as pilot:
            generators = app.query_one("#generators", SelectionList)
            scorers = app.query_one("#scorers", SelectionList)
            generators.select("rfd4_proteina")
            generators.select("boltzgen")
            scorers.select("sequence")
            scorers.select("boltz2-smoke")
            await pilot.press("ctrl+s")
            assert "Run names cannot be" in feedback(app)
            assert not list((campaign / "runs").iterdir())
            assert set(generators.selected) == {"rfd4_proteina", "boltzgen"}
            assert set(scorers.selected) == {"sequence", "boltz2-smoke"}
            app.query_one("#run-name", Input).value = "corrected"
            app.query_one("#binder-length", Input).value = "17"
            await pilot.click("#create")
        assert app.return_value == {
            "name": "corrected", "config": str(campaign / "runs/corrected/run.yaml"),
            "state": "EDITABLE", "submitted": False,
        }
        app.action_create()  # A queued shortcut after saving must not publish a second time.

    asyncio.run(exercise())
    folder = campaign / "runs/corrected"
    document = yaml.safe_load((folder / "run.yaml").read_text())
    assert document["generators"] == {"rfd4_proteina": "rfd4_proteina.yaml", "boltzgen": "boltzgen.yaml"}
    assert document["scorers"] == {"sequence": "sequence.yaml", "boltz2-smoke": "boltz2-smoke.yaml"}
    for tool in document["generators"]:
        settings = yaml.safe_load((folder / f"{tool}.yaml").read_text())
        assert settings["binder_length"] == 17
        assert settings["tool"] == tool and settings["stage"] == "design"
    for scorer in document["scorers"]:
        settings = yaml.safe_load((folder / f"{scorer}.yaml").read_text())
        assert settings["tool"] == ("function" if scorer == "sequence" else "scorer")
        assert settings["stage"] == "score"
    assert not (folder / "execution.json").exists()
    assert not (campaign / "pipelines").exists()


def test_model_names_and_variants_are_visible_but_selection_uses_scorer_names(campaign, monkeypatch):
    choices = installed_tools(campaign)
    choices["scorer_models"] = [{"name": "protenix", "variants": ["mini", "base"], "weights": "/weights"}]
    monkeypatch.setattr(runs_tui, "installed_tools", lambda directory: choices)

    async def exercise():
        app = NewRunApp(campaign, "inventory")
        async with app.run_test(size=(80, 24)) as pilot:
            assert "protenix (mini, base)" in str(app.query_one("#models", Static).render())
            scorers = app.query_one("#scorers", SelectionList)
            scorers.select_all()
            assert set(scorers.selected) == set(choices["scorer_choices"])
            assert "protenix" not in scorers.selected
            await pilot.press("escape")

    asyncio.run(exercise())


@pytest.mark.parametrize("kwargs", [
    {"generators": ["uninstalled"]}, {"scorers": ["uninstalled"]},
    {"generators": ["rfd4_proteina", "rfd4_proteina"]},
])
def test_tui_rejects_unrepresentable_flag_selections(campaign, kwargs):
    with pytest.raises(ValueError, match="Unavailable|Repeated tool selections"):
        NewRunApp(campaign, "invalid", **kwargs)
    assert not list((campaign / "runs").iterdir())


def test_interactive_text_uses_installed_inventory_and_authors_run(campaign, monkeypatch):
    choices = installed_tools(campaign)
    choices["scorer_models"] = [{"name": "protenix", "variants": ["mini"], "weights": "/weights"}]
    monkeypatch.setattr(runs_cli, "installed_tools", lambda directory: choices)
    monkeypatch.setattr(runs_cli, "can_prompt", lambda: True)
    result = CliRunner().invoke(cli_app, ["new-run", "text", "--interactive", "--directory", str(campaign)],
                                input="rfd4_proteina\nsequence\n12\n")
    assert result.exit_code == 0, result.output
    assert "Installed scorer models: protenix (mini)" in result.output
    assert "Choose a campaign scorer or explicit preset: " + ", ".join(choices["scorer_choices"]) in result.output
    assert "boltz2-smoke" not in result.output
    assert (campaign / "runs/text/run.yaml").is_file()


@pytest.mark.parametrize("cancel", [False, True])
def test_cli_tui_emits_only_saved_results_and_seeds_flags(campaign, monkeypatch, cancel):
    monkeypatch.setattr(runs_cli, "can_prompt", lambda: True)

    def editor(directory, name, **kwargs):
        if cancel:
            return None
        return new_run(directory, name, **kwargs)

    monkeypatch.setattr(runs_tui, "run_new_run_tui", editor)
    result = CliRunner().invoke(cli_app, [
        "new-run", "terminal", "--tui", "--directory", str(campaign),
        "--generator", "rfd4_proteina", "--scorer", "sequence", "--binder-length", "19",
    ])
    assert result.exit_code == 0, result.output
    if cancel:
        assert result.output == ""
        assert not list((campaign / "runs").iterdir())
    else:
        assert "Created " in result.output
        saved = yaml.safe_load((campaign / "runs/terminal/rfd4_proteina.yaml").read_text())
        assert saved["binder_length"] == 19
        assert not (campaign / "runs/terminal/execution.json").exists()


@pytest.mark.parametrize("mode", ["yaml", "flags", "missing-length"])
def test_explicit_yaml_and_flags_never_prompt_even_in_terminal(campaign, tmp_path, monkeypatch, mode):
    monkeypatch.setattr(runs_cli, "can_prompt", lambda: True)

    def unexpected_prompt(*args, **kwargs):
        pytest.fail("Explicit run configuration must not prompt")

    monkeypatch.setattr(runs_cli.typer, "prompt", unexpected_prompt)
    if mode == "yaml":
        config = tmp_path / "run.yaml"
        config.write_text(yaml.safe_dump({
            "generators": {"rfd4_proteina": {"tool": "rfd4_proteina", "binder_length": 12}},
            "scorers": {"sequence": "sequence"},
        }))
        options = ["--config", str(config)]
    else:
        options = ["--generator", "rfd4_proteina", "--scorer", "sequence"]
        if mode == "flags":
            options.extend(["--binder-length", "12"])
    result = CliRunner().invoke(cli_app, ["new-run", "explicit", "--directory", str(campaign), *options])
    if mode == "missing-length":
        assert result.exit_code == 2
        assert "explicit positive binder_length" in result.output
        assert not list((campaign / "runs").iterdir())
    else:
        assert result.exit_code == 0, result.output
        assert (campaign / "runs/explicit/run.yaml").is_file()


@pytest.mark.parametrize("options, message", [
    (["--tui", "--interactive"], "Use --interactive or --tui"),
    (["--config", "run.yaml", "--tui"], "Use --config or an interactive editor"),
    (["--config", "run.yaml", "--interactive"], "Use --config or an interactive editor"),
    (["--config", "run.yaml", "--generator", "rfd4_proteina"], "Use --config or tool-selection flags"),
])
def test_conflicting_cli_options_are_explicit_errors(campaign, monkeypatch, options, message):
    monkeypatch.setattr(runs_cli, "can_prompt", lambda: True)
    result = CliRunner().invoke(cli_app, ["new-run", "conflict", "--directory", str(campaign), *options])
    assert result.exit_code == 2
    assert message in result.output
    assert not list((campaign / "runs").iterdir())


@pytest.mark.parametrize("option", ["--interactive", "--tui"])
def test_json_rejects_editors_without_writing(campaign, option):
    result = invoke("new-run", "json", "--directory", campaign, option)
    assert result.exit_code == 2
    assert "requires a terminal and cannot be used with --json" in result.output
    assert not list((campaign / "runs").iterdir())
