"""Campaign-wide budget edits, without real scheduler submissions."""
from __future__ import annotations

import asyncio
from copy import deepcopy
from pathlib import Path

import pytest
import test_launch_execution as fixtures
import yaml
from test_campaign_control import Scheduler
from test_launch_execution import change
from test_onboarding_cli import invoke, result_of
from test_pipelines import complete_scheduler, finish_generation
from textual.widgets import Input, Static

from bindocracy.campaign import control
from bindocracy.launches import campaign_settings as settings
from bindocracy.launches.authoring import load_campaign
from bindocracy.launches.campaign_settings import read_settings, save_settings
from bindocracy.launches.campaign_settings_tui import CampaignSettingsApp
from bindocracy.launches.execution import prepare_launch, submit_launch
from bindocracy.launches.status import status_report
from bindocracy.pipelines.execution import submit_pipeline
from bindocracy.pipelines.planning import init_generation_pipeline, plan_pipeline

campaign = fixtures.campaign
onboarded = fixtures.onboarded


def updated(root, *, workers=6, gpus=6, walltime="06:00:00"):
    document = read_settings(root)
    document["site"].update(max_workers=workers, max_total_gpus=gpus,
                            controller={"walltime": walltime})
    return document


def files(root):
    return {str(path.relative_to(root)): path.read_bytes() for path in root.rglob("*") if path.is_file()}


def test_new_campaign_explicit_ceilings_preserve_unrelated_fields(campaign):
    change(campaign / "campaign.yaml", lambda raw: raw["site"].update(max_workers=1, max_total_gpus=1))
    before = yaml.safe_load((campaign / "campaign.yaml").read_text())
    launch_before = files(campaign / "launches")
    saved = save_settings(campaign, updated(campaign))
    after = yaml.safe_load((campaign / "campaign.yaml").read_text())
    expected = deepcopy(before)
    expected["site"].update(max_workers=6, max_total_gpus=6)
    expected["site"]["controller"]["walltime"] = "06:00:00"
    assert after == expected
    assert saved == read_settings(campaign)
    assert files(campaign / "launches") == launch_before
    assert not list((campaign / "runs").iterdir())
    assert not (campaign / "pipelines").exists()


def test_inherited_site_is_pinned_without_changing_project(campaign):
    original = yaml.safe_load((campaign / "campaign.yaml").read_text())
    project = Path(original["project_config"])
    before_project = project.read_bytes()
    change(campaign / "campaign.yaml", lambda raw: raw.pop("site"))
    save_settings(campaign, updated(campaign, gpus=0))
    resolved, _ = load_campaign(campaign)
    assert resolved.site.max_workers == 6
    assert resolved.site.max_total_gpus == 0
    assert resolved.site.controller.account == original["site"]["controller"]["account"]
    assert project.read_bytes() == before_project


def test_stale_snapshot_including_unrelated_campaign_changes_is_rejected(campaign):
    document = updated(campaign)
    change(campaign / "campaign.yaml", lambda raw: raw["resources"].update(cpus=13))
    before = (campaign / "campaign.yaml").read_bytes()
    with pytest.raises(ValueError, match="changed since it was opened"):
        save_settings(campaign, document)
    assert (campaign / "campaign.yaml").read_bytes() == before


@pytest.mark.parametrize("field,value", [
    ("max_workers", 0), ("max_workers", -1), ("max_workers", True),
    ("max_workers", 1.5), ("max_total_gpus", -1), ("max_total_gpus", False),
    ("controller", {"walltime": "00:00:00"}), ("controller", {"walltime": "nonsense"}),
])
def test_invalid_budgets_leave_campaign_untouched(campaign, field, value):
    document = updated(campaign)
    document["site"][field] = value
    before = (campaign / "campaign.yaml").read_bytes()
    with pytest.raises(ValueError):
        save_settings(campaign, document)
    assert (campaign / "campaign.yaml").read_bytes() == before


def test_budget_only_config_preserves_controller_settings(campaign, tmp_path):
    before = yaml.safe_load((campaign / "campaign.yaml").read_text())
    config = tmp_path / "budget-only.yaml"
    config.write_text("site:\n  max_workers: 6\n  max_total_gpus: 0\n")
    result = result_of(invoke("campaign-settings", "--directory", campaign, "--config", config))
    after = yaml.safe_load((campaign / "campaign.yaml").read_text())
    assert result["site"]["max_workers"] == 6
    assert result["site"]["max_total_gpus"] == 0
    assert after["site"]["controller"] == before["site"]["controller"]


def test_failed_atomic_publication_preserves_original(campaign, monkeypatch):
    before = (campaign / "campaign.yaml").read_bytes()

    def fail_replace(source, destination):
        raise OSError("publication interrupted")

    monkeypatch.setattr(settings.os, "replace", fail_replace)
    with pytest.raises(OSError, match="publication interrupted"):
        save_settings(campaign, updated(campaign))
    assert (campaign / "campaign.yaml").read_bytes() == before
    assert not list(campaign.glob(".campaign-*.yaml"))


@pytest.mark.parametrize("uncertain", [False, True])
def test_native_active_or_uncertain_work_refuses_edits(campaign, uncertain):
    record = prepare_launch(campaign, "rfd4_proteina")
    scheduler = Scheduler()
    submit_launch(campaign, record["run_id"], record["digest"], scheduler=scheduler.transport)
    scheduler.hide = uncertain
    before = (campaign / "campaign.yaml").read_bytes()
    with pytest.raises(ValueError, match="active or uncertain.*r0001"):
        save_settings(campaign, updated(campaign), scheduler=scheduler.transport)
    assert (campaign / "campaign.yaml").read_bytes() == before
    assert len(scheduler.jobs) == 1


def test_corrupt_execution_record_is_uncertain_not_an_idle_campaign(campaign):
    run = campaign / "runs/r0001"
    run.mkdir()
    (run / "manifest.json").write_text("{broken")
    before = (campaign / "campaign.yaml").read_bytes()
    with pytest.raises(ValueError, match="active or uncertain"):
        save_settings(campaign, updated(campaign))
    assert (campaign / "campaign.yaml").read_bytes() == before


def test_completed_native_campaign_can_be_edited_repeatedly(campaign):
    record = prepare_launch(campaign, "rfd4_proteina")
    scheduler = Scheduler()
    submit_launch(campaign, record["run_id"], record["digest"], scheduler=scheduler.transport)
    finish_generation(record)
    complete_scheduler(scheduler, record)
    assert status_report(campaign, scheduler=scheduler.transport)["runs"][0]["state"] == "COMPLETED"
    save_settings(campaign, updated(campaign), scheduler=scheduler.transport)
    save_settings(campaign, updated(campaign, workers=8, gpus=8), scheduler=scheduler.transport)
    assert read_settings(campaign)["site"]["max_workers"] == 8
    assert len(scheduler.jobs) == 1


def frozen_pipeline(root):
    init_generation_pipeline(root, "budget-test", ["rfd4_proteina"])
    plan = plan_pipeline(root, "budget-test")
    return plan, Path(plan["plan_dir"]) / "plan.json"


@pytest.mark.parametrize("uncertain", [False, True])
def test_pipeline_controller_before_first_stage_blocks_budget_edits(campaign, uncertain):
    plan, path = frozen_pipeline(campaign)
    scheduler = Scheduler()
    submit_pipeline(path, plan["digest"], scheduler=scheduler.transport)
    scheduler.hide = uncertain
    before = (campaign / "campaign.yaml").read_bytes()
    with pytest.raises(ValueError, match="active or uncertain.*budget-test"):
        save_settings(campaign, updated(campaign), scheduler=scheduler.transport)
    assert (campaign / "campaign.yaml").read_bytes() == before
    assert not list((campaign / "runs").iterdir())
    assert len(scheduler.jobs) == 1


def test_busy_pipeline_refuses_without_waiting_or_changing_campaign(campaign):
    plan, _ = frozen_pipeline(campaign)
    before = (campaign / "campaign.yaml").read_bytes()
    with control._locked(plan), pytest.raises(ValueError, match="busy or uncertain"):
        save_settings(campaign, updated(campaign))
    assert (campaign / "campaign.yaml").read_bytes() == before


def test_corrupt_pipeline_plan_refuses_with_actionable_guidance(campaign):
    _, path = frozen_pipeline(campaign)
    path.write_text("{broken")
    before = (campaign / "campaign.yaml").read_bytes()
    with pytest.raises(ValueError, match="active or uncertain.*cannot inspect"):
        save_settings(campaign, updated(campaign))
    assert (campaign / "campaign.yaml").read_bytes() == before


def test_finalized_pipeline_does_not_forever_forbid_budget_edits(campaign):
    plan, path = frozen_pipeline(campaign)
    scheduler = Scheduler()
    submit_pipeline(path, plan["digest"], scheduler=scheduler.transport)
    for job in scheduler.jobs.values():
        job["state"] = "CANCELLED"
    save_settings(campaign, updated(campaign), scheduler=scheduler.transport)
    # The historical plan now has input drift. Status must remain readable.
    save_settings(campaign, updated(campaign, workers=7), scheduler=scheduler.transport)
    assert read_settings(campaign)["site"]["max_workers"] == 7
    assert len(scheduler.jobs) == 1


@pytest.mark.parametrize("row", [
    {"name": "late-controller", "state": "COMPLETED", "attempts": [{"jobs": [{"state": "RUNNING"}]}]},
    {"name": "failed-siblings", "state": "FAILED", "outstanding": True},
])
def test_terminal_labels_cannot_hide_outstanding_workers(campaign, monkeypatch, row):
    monkeypatch.setattr(settings, "status_report", lambda *args, **kwargs: {
        "runs": [], "pipelines": [row], "authored_runs": [], "errors": [],
    })
    before = (campaign / "campaign.yaml").read_bytes()
    with pytest.raises(ValueError, match="active or uncertain"):
        save_settings(campaign, updated(campaign))
    assert (campaign / "campaign.yaml").read_bytes() == before


def test_cli_flags_config_roundtrip_and_stale_revision(campaign, tmp_path):
    exported = result_of(invoke("campaign-settings", "--directory", campaign))
    assert exported == read_settings(campaign)
    changed = result_of(invoke("campaign-settings", "--directory", campaign,
                               "--max-workers", 6, "--max-total-gpus", 6,
                               "--controller-walltime", "06:00:00"))
    assert changed["site"] == updated(campaign)["site"]
    config = tmp_path / "budgets.yaml"
    config.write_text(yaml.safe_dump(changed))
    assert result_of(invoke("campaign-settings", "--directory", campaign, "--config", config)) == changed
    partial = result_of(invoke("campaign-settings", "--directory", campaign, "--max-workers", 7))
    assert partial["site"]["max_workers"] == 7
    assert partial["site"]["max_total_gpus"] == 6
    assert partial["site"]["controller"] == changed["site"]["controller"]
    failed = invoke("campaign-settings", "--directory", campaign, "--config", config)
    assert failed.exit_code != 0
    assert "changed since it was opened" in failed.output
    assert read_settings(campaign) == partial


@pytest.mark.parametrize("options", [
    ["--tui"], ["--max-workers", "0"], ["--max-total-gpus", "-1"],
    ["--tui", "--max-workers", "6"], ["--config", "budgets.yaml", "--max-workers", "6"],
])
def test_cli_invalid_or_nonterminal_options_do_not_change_campaign(campaign, options):
    before = files(campaign)
    assert invoke("campaign-settings", "--directory", campaign, *options).exit_code != 0
    assert files(campaign) == before


@pytest.mark.parametrize("cancel", ["escape", "button"])
def test_tui_cancel_discards_changes_without_mutating_campaign(campaign, cancel):
    before = files(campaign)

    async def exercise():
        app = CampaignSettingsApp(campaign)
        async with app.run_test(size=(80, 24)) as pilot:
            app.query_one("#max-workers", Input).value = "6"
            app.query_one("#max-total-gpus", Input).value = "6"
            app.query_one("#controller-walltime", Input).value = "08:00:00"
            assert files(campaign) == before
            if cancel == "button":
                await pilot.click("#cancel-budgets")
            else:
                await pilot.press("escape")
        assert app.return_value is None

    asyncio.run(exercise())
    assert files(campaign) == before


def test_tui_invalid_input_then_save_uses_shared_validation(campaign):
    before = (campaign / "campaign.yaml").read_bytes()

    async def exercise():
        app = CampaignSettingsApp(campaign)
        async with app.run_test(size=(80, 24)) as pilot:
            app.query_one("#max-workers", Input).value = "0"
            await pilot.press("ctrl+s")
            assert str(app.query_one("#budget-feedback", Static).render())
            assert (campaign / "campaign.yaml").read_bytes() == before
            app.query_one("#max-workers", Input).value = "6"
            app.query_one("#max-total-gpus", Input).value = "6"
            app.query_one("#controller-walltime", Input).value = "08:00:00"
            await pilot.click("#save-budgets")
        assert app.return_value["site"] == {
            "max_workers": 6, "max_total_gpus": 6, "controller": {"walltime": "08:00:00"},
        }

    asyncio.run(exercise())
    assert read_settings(campaign)["site"]["controller"]["walltime"] == "08:00:00"


def test_tui_stale_edit_keeps_form_open_and_preserves_external_changes(campaign):
    async def exercise():
        app = CampaignSettingsApp(campaign)
        async with app.run_test(size=(80, 24)) as pilot:
            app.query_one("#max-workers", Input).value = "6"
            change(campaign / "campaign.yaml", lambda raw: raw["site"].update(max_workers=3))
            before = (campaign / "campaign.yaml").read_bytes()
            await pilot.press("ctrl+s")
            assert "changed since it was opened" in str(app.query_one("#budget-feedback", Static).render())
            assert (campaign / "campaign.yaml").read_bytes() == before
            await pilot.press("escape")
        assert app.return_value is None

    asyncio.run(exercise())
