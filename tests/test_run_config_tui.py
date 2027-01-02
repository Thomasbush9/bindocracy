"""Real terminal controls author the same YAML consumed by the run service."""
import asyncio
from copy import deepcopy

import pytest
import test_launch_execution as fixtures
import test_run_configuration as configurations
import yaml
from test_onboarding_cli import invoke
from test_run_inventory import configure_runtime, install_runtime
from textual.widgets import Checkbox, Input, Label, Select, Static, TabbedContent, TextArea
from typer.testing import CliRunner

from bindocracy.cli import app as cli_app
from bindocracy.launches import runs_cli
from bindocracy.launches.run_config_tui import EditRunApp, field_id
from bindocracy.launches.run_configuration import (
    new_configuration,
    read_configuration,
    save_configuration,
)
from bindocracy.launches.runs_tui import NewRunApp

campaign = fixtures.campaign
onboarded = fixtures.onboarded
native_campaign = configurations.native_campaign


def field(app, *path):
    return app.screen.query_one(f"#{field_id(path)}", Input)


def feedback(app):
    return str(app.screen.query_one("#configuration-feedback", Static).render())


def snapshot(root):
    return {str(path.relative_to(root)): path.read_bytes() for path in root.rglob("*") if path.is_file()}


async def wait_for_preview(pilot, predicate):
    for _ in range(30):
        await pilot.pause(0.1)
        if predicate():
            return
    pytest.fail("Budget preview did not reach the expected state")


def create_draft(campaign, name="draft"):
    document = new_configuration(campaign, name, generators=["rfd4_proteina", "boltzgen"],
                                 scorers=["sequence"], binder_length=12)
    document["generators"]["custom-long"] = document["generators"].pop("boltzgen")
    document["generators"]["custom-long"]["binder_length"] = 29
    save_configuration(campaign, name, document)
    return read_configuration(campaign, name)


def test_configure_before_create_saves_native_budgets_without_time_conversion(native_campaign):
    campaign = native_campaign

    async def exercise():
        app = NewRunApp(campaign, "native", generators=["bindcraft2", "pxdesign"],
                        scorers=["sequence"], binder_length=18)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.click("#configure")
            await pilot.pause()
            field(app, "resources", "walltime").value = "02:30:00"
            field(app, "resources", "cpus").value = "12"
            field(app, "resources", "memory_gb").value = "96"
            field(app, "resources", "gpus").value = "2"
            field(app, "settings", "sampling", "jobs").value = "3"
            field(app, "settings", "sampling", "designs_per_job").value = "7"
            field(app, "settings", "sampling", "max_trajectories").value = "101"
            assert "accepted-design goal" in str(app.screen.query_one("#budget-note", Static).render())
            app.screen.query_one("#configuration-stage", Select).value = "generators/pxdesign"
            await pilot.pause()
            field(app, "binder_length").value = "25"
            field(app, "settings", "sampling", "jobs").value = "4"
            field(app, "settings", "sampling", "designs_per_job").value = "9"
            field(app, "settings", "sampling", "diffusion_steps").value = "123"
            field(app, "settings", "sampling", "preset").value = "extended"
            field(app, "settings", "sampling", "seed_base").value = "71"
            field(app, "settings", "sampling", "eta_min").value = "1e-05"
            assert "failed designs" in str(app.screen.query_one("#budget-note", Static).render())
            app.screen.query_one("#configuration-stage", Select).value = "generators/bindcraft2"
            await pilot.pause()
            assert field(app, "settings", "sampling", "designs_per_job").value == "7"
            assert field(app, "resources", "walltime").value == "02:30:00"
            assert not (campaign / "runs/native").exists()
            await pilot.press("ctrl+s")
            assert app.return_value is not None, feedback(app)
        assert app.return_value["submitted"] is False

    asyncio.run(exercise())
    saved = read_configuration(campaign, "native")
    bc2, px = (saved["generators"][tool] for tool in ("bindcraft2", "pxdesign"))
    assert bc2["resources"] == {"walltime": "02:30:00", "cpus": 12, "memory_gb": 96, "gpus": 2}
    assert bc2["settings"]["sampling"]["jobs"] == 3
    assert bc2["settings"]["sampling"]["designs_per_job"] == 7
    assert bc2["settings"]["sampling"]["max_trajectories"] == 101
    assert {key: px["settings"]["sampling"][key] for key in
            ("jobs", "designs_per_job", "diffusion_steps", "preset", "seed_base")} == {
        "jobs": 4, "designs_per_job": 9, "diffusion_steps": 123, "preset": "extended", "seed_base": 71,
    }
    assert px["settings"]["sampling"]["eta_min"] == 1e-5
    assert (bc2["binder_length"], px["binder_length"]) == (18, 25)
    assert not (campaign / "pipelines").exists()


def test_yaml_and_fields_sync_with_invalid_yaml_recovery_and_named_lengths(campaign):
    create_draft(campaign)

    async def exercise():
        app = EditRunApp(campaign, "draft")
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            field(app, "resources", "cpus").value = "11"
            await pilot.click("#show-yaml")
            editor = app.screen.query_one("#configuration-yaml", TextArea)
            document = yaml.safe_load(editor.text)
            assert document["generators"]["rfd4_proteina"]["resources"]["cpus"] == 11
            editor.load_text("generators: [")
            await pilot.click("#show-fields")
            assert feedback(app)
            assert editor.text == "generators: ["
            document["generators"]["custom-long"]["binder_length"] = 34
            document["generators"]["rfd4_proteina"]["resources"]["cpus"] = 15
            for launch in document["generators"].values():
                launch["hotspots"] = ["A4"]
            document["orchestration"]["concurrency"] = 1
            document["enabled"] = False
            editor.load_text(yaml.safe_dump(document, sort_keys=False))
            await pilot.pause(0.25)  # Finish the preceding invalid-apply button's active effect.
            await pilot.click("#show-fields")
            await pilot.pause()
            assert field(app, "resources", "cpus").value == "15"
            assert not app.screen.query_one("#configuration-enabled", Checkbox).value
            app.screen.query_one("#configuration-stage", Select).value = "generators/custom-long"
            await pilot.pause()
            assert field(app, "binder_length").value == "34"
            app.screen.query_one("#configuration-stage", Select).value = "scorers/sequence"
            await pilot.pause()
            assert "one task over actual available candidates; no scoring shards" in str(
                app.screen.query_one("#sample-summary", Static).render())
            await pilot.click("#save-configuration")
        assert app.return_value["state"] == "DISABLED"

    asyncio.run(exercise())
    saved = read_configuration(campaign, "draft")
    assert saved["generators"]["custom-long"]["binder_length"] == 34
    assert saved["generators"]["rfd4_proteina"]["binder_length"] == 12
    assert saved["generators"]["rfd4_proteina"]["resources"]["cpus"] == 15
    assert saved["generators"]["rfd4_proteina"]["hotspots"] == ["A4"]
    assert saved["orchestration"]["concurrency"] == 1
    assert not saved["enabled"]


@pytest.mark.parametrize("cancel", ["escape", "button"])
def test_failed_save_then_cancel_preserves_saved_files_and_form(campaign, cancel):
    create_draft(campaign)
    before = snapshot(campaign / "runs/draft")

    async def exercise():
        app = EditRunApp(campaign, "draft")
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            field(app, "resources", "cpus").value = "0"
            app.screen.query_one("#configuration-concurrency", Input).value = "3"
            app.screen.query_one("#configuration-queue-buffer", Input).value = "5400"
            await pilot.click("#save-configuration")
            assert feedback(app)
            assert field(app, "resources", "cpus").value == "0"
            save_error = feedback(app)
            await pilot.pause(0.35)
            assert feedback(app) == save_error
            assert snapshot(campaign / "runs/draft") == before
            if cancel == "button":
                await pilot.click("#cancel-configuration")
            else:
                await pilot.press("escape")
        assert app.return_value is None

    asyncio.run(exercise())
    assert snapshot(campaign / "runs/draft") == before


def test_invalid_native_scalar_can_be_corrected_before_switching(campaign):
    create_draft(campaign)

    async def exercise():
        app = EditRunApp(campaign, "draft")
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            select = app.screen.query_one("#configuration-stage", Select)
            field(app, "resources", "cpus").value = "not a number"
            select.value = "generators/custom-long"
            await pilot.pause()
            assert select.value == "generators/rfd4_proteina"
            assert "integer" in feedback(app)
            field(app, "resources", "cpus").value = "5"
            select.value = "generators/custom-long"
            await pilot.pause()
            await pilot.press("ctrl+s")
            assert app.return_value is not None, feedback(app)
        assert app.return_value["submitted"] is False

    asyncio.run(exercise())
    assert read_configuration(campaign, "draft")["generators"]["rfd4_proteina"]["resources"]["cpus"] == 5


def test_scorer_native_model_fields_save_independently(campaign, tmp_path):
    configure_runtime(campaign, install_runtime(tmp_path / "models", "boltz2"))
    document = new_configuration(campaign, "models", generators=["rfd4_proteina"],
                                 scorers=["boltz2-smoke"], binder_length=12)
    save_configuration(campaign, "models", document)

    async def exercise():
        app = EditRunApp(campaign, "models")
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            app.screen.query_one("#configuration-stage", Select).value = "scorers/boltz2-smoke"
            await pilot.pause()
            field(app, "settings", "model", "recycling_steps").value = "4"
            field(app, "resources", "walltime").value = "00:45:00"
            await pilot.press("ctrl+s")
            assert app.return_value is not None, feedback(app)
        assert app.return_value["submitted"] is False

    asyncio.run(exercise())
    saved = read_configuration(campaign, "models")["scorers"]["boltz2-smoke"]
    assert saved["settings"]["model"]["recycling_steps"] == 4
    assert saved["resources"]["walltime"] == "00:45:00"


def test_new_configuration_cancel_discards_yaml_changes(campaign):
    before = snapshot(campaign)

    async def exercise():
        app = NewRunApp(campaign, "cancelled", generators=["rfd4_proteina"],
                        scorers=["sequence"], binder_length=12)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.press("ctrl+e")
            await pilot.pause()
            field(app, "binder_length").value = "37"
            app.screen.query_one("#configuration-concurrency", Input).value = "3"
            app.screen.query_one("#configuration-queue-buffer", Input).value = "5400"
            await pilot.click("#show-yaml")
            editor = app.screen.query_one("#configuration-yaml", TextArea)
            document = yaml.safe_load(editor.text)
            document["enabled"] = False
            editor.load_text(yaml.safe_dump(document))
            await pilot.click("#cancel-configuration")
        assert app.return_value is None

    asyncio.run(exercise())
    assert snapshot(campaign) == before


def test_edit_run_config_json_is_noninteractive_and_retains_named_stages(campaign, tmp_path, monkeypatch):
    document = create_draft(campaign)
    document["generators"]["custom-long"]["resources"]["memory_gb"] = 91
    config = tmp_path / "replacement.yaml"
    config.write_text(yaml.safe_dump(document))
    monkeypatch.setattr(runs_cli, "can_prompt", lambda: False)
    result = invoke("edit-run", "draft", "--directory", campaign, "--config", config)
    assert result.exit_code == 0, result.output
    saved = read_configuration(campaign, "draft")
    assert saved["generators"]["custom-long"]["resources"]["memory_gb"] == 91
    assert saved["generators"]["custom-long"]["binder_length"] == 29
    assert not (campaign / "pipelines").exists()


@pytest.mark.parametrize("options", [[], ["--tui"], ["--tui", "--config", "unused.yaml"]])
def test_edit_cli_noninteractive_errors_never_change_draft(campaign, options):
    create_draft(campaign)
    before = snapshot(campaign / "runs/draft")
    result = invoke("edit-run", "draft", "--directory", campaign, *options)
    assert result.exit_code == 2
    assert snapshot(campaign / "runs/draft") == before


def test_run_budget_preview_tracks_worker_waves_samples_and_scorer_shards(native_campaign, tmp_path):
    campaign = native_campaign
    configure_runtime(campaign, install_runtime(tmp_path / "budget-scorer", "boltz2"))
    fixtures.change(campaign / "campaign.yaml", lambda raw: raw["site"].update(
        max_workers=2, max_total_gpus=2))
    campaign_before = (campaign / "campaign.yaml").read_bytes()

    async def exercise():
        app = NewRunApp(campaign, "budget", generators=["bindcraft2", "pxdesign"],
                        scorers=["boltz2-smoke"], binder_length=18)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.press("ctrl+e")
            await pilot.pause()
            field(app, "resources", "walltime").value = "04:00:00"
            field(app, "resources", "gpus").value = "1"
            field(app, "settings", "sampling", "jobs").value = "3"
            field(app, "settings", "sampling", "designs_per_job").value = "10"
            field(app, "settings", "sampling", "max_trajectories").value = "1"
            app.screen.query_one("#configuration-concurrency", Input).value = "2"
            app.screen.query_one("#configuration-stage", Select).value = "generators/pxdesign"
            await pilot.pause()
            field(app, "resources", "walltime").value = "01:00:00"
            field(app, "resources", "gpus").value = "1"
            field(app, "settings", "sampling", "jobs").value = "3"
            field(app, "settings", "sampling", "designs_per_job").value = "20"
            await wait_for_preview(pilot, lambda: "60 requested samples" in str(
                app.screen.query_one("#sample-summary", Static).render()))
            summary = str(app.screen.query_one("#budget-summary", Static).render())
            assert "2 workers, 2 GPUs" in summary
            assert "bindcraft2: 1" in summary and "pxdesign: 1" in summary
            assert "bindocracy campaign-settings --tui" in summary
            assert "60 requested samples (failures possible)" in str(
                app.screen.query_one("#sample-summary", Static).render())
            app.screen.query_one("#configuration-tabs", TabbedContent).active = "run-budget"
            before = int(app.screen.query_one("#configuration-deadline-seconds", Input).value)
            app.screen.query_one("#configuration-queue-buffer", Input).value = "7200"
            await wait_for_preview(pilot, lambda: int(
                app.screen.query_one("#configuration-deadline-seconds", Input).value) > before)
            assert int(app.screen.query_one("#configuration-deadline-seconds", Input).value) > before
            preview = str(app.screen.query_one("#budget-preview", Static).render())
            for stage, minimum in (("bindcraft2", 43200), ("pxdesign", 10800)):
                seconds = preview.split(f"{stage}: 1 workers; deadline budget: ", 1)[1].split(" seconds", 1)[0]
                assert int(seconds.replace(",", "")) >= minimum
            assert "Controller walltime:" in preview
            assert app.screen.query_one("#configuration-controller-walltime", Input).disabled
            app.screen.query_one("#configuration-tabs", TabbedContent).active = "tool-settings"
            app.screen.query_one("#configuration-stage", Select).value = "generators/bindcraft2"
            await pilot.pause()
            assert "Warning: accepted target 10 exceeds attempt cap 1" in str(
                app.screen.query_one("#sample-summary", Static).render())
            app.screen.query_one("#configuration-stage", Select).value = "scorers/boltz2-smoke"
            await pilot.pause()
            assert any("scoring jobs/shards" in str(label.render()) for label in app.screen.query(Label))
            field(app, "settings", "sharding", "jobs").value = "5"
            await wait_for_preview(pilot, lambda: "Scoring jobs/shards: 5" in str(
                app.screen.query_one("#sample-summary", Static).render()))
            assert "Scoring jobs/shards: 5; split actual candidates" in str(
                app.screen.query_one("#sample-summary", Static).render())
            await pilot.press("ctrl+s")
            assert app.return_value is not None, feedback(app)
        assert app.return_value["submitted"] is False

    asyncio.run(exercise())
    saved = read_configuration(campaign, "budget")
    assert saved["orchestration"]["deadline_mode"] == "auto"
    assert saved["orchestration"]["concurrency"] == 2
    assert saved["orchestration"]["queue_buffer_seconds"] == 7200
    assert saved["scorers"]["boltz2-smoke"]["settings"]["sharding"]["jobs"] == 5
    assert saved["generators"]["bindcraft2"]["settings"]["sampling"]["max_trajectories"] == 1
    assert (campaign / "campaign.yaml").read_bytes() == campaign_before
    assert not (campaign / "runs/budget/execution.json").exists()


def test_manual_budget_and_nested_yaml_roundtrip_then_save(campaign):
    create_draft(campaign)
    campaign_before = (campaign / "campaign.yaml").read_bytes()

    async def exercise():
        app = EditRunApp(campaign, "draft")
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            await pilot.click("#show-yaml")
            editor = app.screen.query_one("#configuration-yaml", TextArea)
            document = yaml.safe_load(editor.text)
            document["orchestration"].update(
                deadline_mode="manual", queue_buffer_seconds=1800, concurrency=2,
                deadline_seconds=160000, poll_seconds=19)
            document["orchestration"]["controller"]["walltime"] = "2-00:00:00"
            document["generators"]["custom-long"]["hotspots"] = ["A4"]
            editor.load_text(yaml.safe_dump(document, sort_keys=False))
            await pilot.click("#show-fields")
            await pilot.pause()
            assert app.screen.query_one("#configuration-deadline-mode", Select).value == "manual"
            assert not app.screen.query_one("#configuration-controller-walltime", Input).disabled
            assert app.screen.query_one("#configuration-concurrency", Input).value == "2"
            await pilot.click("#show-yaml")
            assert yaml.safe_load(editor.text) == document
            await pilot.pause(0.25)
            await pilot.click("#show-fields")
            await pilot.pause()
            app.screen.query_one("#configuration-tabs", TabbedContent).active = "run-budget"
            app.screen.query_one("#configuration-controller-walltime", Input).value = "3-00:00:00"
            app.screen.query_one("#configuration-deadline-seconds", Input).value = "250000"
            await pilot.press("ctrl+s")
            assert app.return_value is not None, feedback(app)
        assert app.return_value["submitted"] is False

    asyncio.run(exercise())
    saved = read_configuration(campaign, "draft")
    assert saved["orchestration"]["deadline_mode"] == "manual"
    assert saved["orchestration"]["queue_buffer_seconds"] == 1800
    assert saved["orchestration"]["deadline_seconds"] == 250000
    assert saved["orchestration"]["controller"]["walltime"] == "3-00:00:00"
    assert saved["orchestration"]["poll_seconds"] == 19
    assert saved["generators"]["custom-long"]["hotspots"] == ["A4"]
    assert (campaign / "campaign.yaml").read_bytes() == campaign_before


@pytest.mark.parametrize("selector, invalid, corrected", [
    ("configuration-concurrency", "not a number", "2"),
    ("configuration-queue-buffer", "-1", "1800"),
    ("configuration-deadline-seconds", "0", "250000"),
    ("configuration-controller-walltime", "not a time", "3-00:00:00"),
])
def test_invalid_run_budget_input_remains_editable_until_corrected(campaign, selector, invalid, corrected):
    create_draft(campaign)
    before = snapshot(campaign)

    async def exercise():
        app = EditRunApp(campaign, "draft")
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            app.screen.query_one("#configuration-tabs", TabbedContent).active = "run-budget"
            app.screen.query_one("#configuration-deadline-mode", Select).value = "manual"
            await pilot.pause()
            app.screen.query_one("#configuration-controller-walltime", Input).value = "3-00:00:00"
            app.screen.query_one("#configuration-deadline-seconds", Input).value = "250000"
            control = app.screen.query_one(f"#{selector}", Input)
            control.value = invalid
            await wait_for_preview(pilot, lambda: "Budget unavailable" in str(
                app.screen.query_one("#budget-preview", Static).render()))
            assert "Budget unavailable" in str(app.screen.query_one("#budget-preview", Static).render())
            await pilot.press("ctrl+s")
            assert feedback(app)
            assert control.value == invalid
            assert snapshot(campaign) == before
            control.value = corrected
            await wait_for_preview(pilot, lambda: "Budget unavailable" not in str(
                app.screen.query_one("#budget-preview", Static).render()))
            assert "Budget unavailable" not in str(app.screen.query_one("#budget-preview", Static).render())
            await pilot.press("ctrl+s")
            assert app.return_value is not None, feedback(app)
        assert app.return_value["submitted"] is False

    asyncio.run(exercise())
    assert read_configuration(campaign, "draft")["orchestration"]["deadline_mode"] == "manual"


def test_short_manual_deadline_warns_and_can_be_repaired_with_automatic_mode(campaign):
    create_draft(campaign)
    before = snapshot(campaign)

    async def exercise():
        app = EditRunApp(campaign, "draft")
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            app.screen.query_one("#configuration-tabs", TabbedContent).active = "run-budget"
            mode = app.screen.query_one("#configuration-deadline-mode", Select)
            mode.value = "manual"
            await pilot.pause()
            app.screen.query_one("#configuration-controller-walltime", Input).value = "00:02:00"
            app.screen.query_one("#configuration-deadline-seconds", Input).value = "60"
            await wait_for_preview(pilot, lambda: "Run deadline: 60 seconds" in str(
                app.screen.query_one("#budget-preview", Static).render()))
            assert "Warning:" in str(app.screen.query_one("#budget-preview", Static).render())
            await pilot.press("ctrl+s")
            assert feedback(app)
            assert snapshot(campaign) == before
            mode.value = "auto"
            await wait_for_preview(pilot, lambda: int(
                app.screen.query_one("#configuration-deadline-seconds", Input).value) > 60)
            assert int(app.screen.query_one("#configuration-deadline-seconds", Input).value) > 60
            await pilot.press("ctrl+s")
            assert app.return_value is not None, feedback(app)
        assert app.return_value["submitted"] is False

    asyncio.run(exercise())
    assert read_configuration(campaign, "draft")["orchestration"]["deadline_mode"] == "auto"


def test_invalid_yaml_deadline_mode_recovers_without_losing_edits(campaign):
    create_draft(campaign)

    async def exercise():
        app = EditRunApp(campaign, "draft")
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            await pilot.click("#show-yaml")
            editor = app.screen.query_one("#configuration-yaml", TextArea)
            document = yaml.safe_load(editor.text)
            document["orchestration"]["deadline_mode"] = "sometimes"
            document["generators"]["custom-long"]["binder_length"] = 31
            editor.load_text(yaml.safe_dump(document))
            await pilot.click("#show-fields")
            assert "deadline_mode must be auto or manual" in feedback(app)
            assert yaml.safe_load(editor.text) == document
            document["orchestration"].update(deadline_mode="auto", queue_buffer_seconds=5400)
            editor.load_text(yaml.safe_dump(document))
            await pilot.pause(0.25)
            await pilot.click("#show-fields")
            await pilot.pause()
            assert app.screen.query_one("#configuration-queue-buffer", Input).value == "5400"
            app.screen.query_one("#configuration-stage", Select).value = "generators/custom-long"
            await pilot.pause()
            assert field(app, "binder_length").value == "31"
            await pilot.press("ctrl+s")
            assert app.return_value is not None, feedback(app)
        assert app.return_value["submitted"] is False

    asyncio.run(exercise())
    saved = read_configuration(campaign, "draft")
    assert saved["orchestration"]["deadline_mode"] == "auto"
    assert saved["orchestration"]["queue_buffer_seconds"] == 5400
    assert saved["generators"]["custom-long"]["binder_length"] == 31


def test_submitted_run_editor_refuses_without_touching_files(campaign, tmp_path, monkeypatch):
    document = create_draft(campaign)
    (campaign / "runs/draft/execution.json").write_text('{}')
    before = snapshot(campaign / "runs/draft")
    with pytest.raises(ValueError, match="submitted|execution|new named run"):
        EditRunApp(campaign, "draft")
    config = tmp_path / "replacement.yaml"
    config.write_text(yaml.safe_dump(deepcopy(document)))
    monkeypatch.setattr(runs_cli, "can_prompt", lambda: True)
    result = CliRunner().invoke(cli_app, ["edit-run", "draft", "--directory", str(campaign),
                                         "--config", str(config)])
    assert result.exit_code == 2
    assert snapshot(campaign / "runs/draft") == before
