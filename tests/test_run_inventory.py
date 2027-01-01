"""Run choices follow effective campaign assets, not the scorer plugin catalog."""
from pathlib import Path

import pytest
import test_installed_inventory as assets
import test_launch_execution as fixtures
import yaml
from typer.testing import CliRunner

from bindocracy.cli import app
from bindocracy.launches import runs_cli
from bindocracy.launches.authoring import load_campaign
from bindocracy.launches.models import LaunchConfig
from bindocracy.launches.runs import installed_tools
from bindocracy.onboarding.scorers import preset_settings

campaign = fixtures.campaign
onboarded = fixtures.onboarded


def install_runtime(root, *bundles):
    root.mkdir()
    settings = assets.scorer_settings(root)
    Path(settings["runtime"]["exec_wrapper"]).chmod(0o755)
    for bundle in bundles:
        assets.install_bundle(Path(settings["runtime"]["weights"]), bundle)
    return settings


def configure_runtime(campaign, settings):
    fixtures.change(campaign / "campaign.yaml", lambda raw: raw["tools"].update(scorer=settings))


def local_scorer(campaign, name, preset, runtime=None):
    document, _ = load_campaign(campaign)
    tool, settings = preset_settings(preset)
    if runtime is not None:
        settings["runtime"] = runtime
    launch = LaunchConfig(tool=tool, stage="score", cluster=document.cluster,
                          resources=document.resources, settings=settings)
    path = campaign / "scorers" / name / "config.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump(launch.model_dump(mode="json")))
    return path


def test_run_choices_require_actual_model_weights_and_exact_variant(campaign, tmp_path):
    configure_runtime(campaign, install_runtime(tmp_path / "models", "boltz2", "esmfold2", "protenix-base"))
    choices = installed_tools(campaign)
    assert {"boltz2-smoke", "esmfold2-smoke", "protenix-base-smoke"} <= set(choices["scorer_choices"])
    assert not {"boltz1-smoke", "af2-smoke", "protenix-mini-smoke", "promera-smoke"} & set(choices["scorer_choices"])
    assert {"sequence", "epitope", "weighted-objective"} <= set(choices["scorer_choices"])
    assert [(row["name"], row["variants"]) for row in choices["scorer_models"]] == [
        ("boltz2", []), ("esmfold2", []), ("protenix", ["base"]),
    ]


@pytest.mark.parametrize("damage", ["no-weights", "missing-checkpoint", "missing-runtime"])
def test_unusable_assets_are_not_offered_even_when_runtime_directory_exists(campaign, tmp_path, damage):
    settings = install_runtime(tmp_path / "models", *(() if damage == "no-weights" else ("boltz2",)))
    if damage == "missing-checkpoint":
        (Path(settings["runtime"]["weights"]) / "boltz/boltz2_conf.ckpt").unlink()
    elif damage == "missing-runtime":
        Path(settings["runtime"]["container"]).unlink()
    configure_runtime(campaign, settings)
    choices = installed_tools(campaign)
    assert "boltz2-smoke" not in choices["scorer_choices"]
    assert choices["scorer_models"] == []
    assert "sequence" in choices["scorer_choices"]


def test_project_inheritance_and_campaign_runtime_override(campaign, tmp_path):
    settings = install_runtime(tmp_path / "project-models", "boltz2")
    document, _ = load_campaign(campaign)
    fixtures.change(document.project_config, lambda raw: raw["tools"].update(scorer=settings))
    assert "boltz2-smoke" in installed_tools(campaign)["scorer_choices"]
    empty = tmp_path / "campaign-weights"
    empty.mkdir()
    configure_runtime(campaign, {"runtime": {"weights": str(empty)}})
    assert "boltz2-smoke" not in installed_tools(campaign)["scorer_choices"]


def test_campaign_scorers_use_their_effective_runtime_and_do_not_shadow_with_unavailable_preset(campaign, tmp_path):
    configure_runtime(campaign, install_runtime(tmp_path / "models", "boltz2"))
    local_scorer(campaign, "available", "boltz2-smoke")
    local_scorer(campaign, "unavailable", "esmfold2-smoke")
    # This name shadows the built-in Boltz2 preset; selecting it must not resolve
    # to an unavailable custom protocol merely because Boltz2 is installed.
    local_scorer(campaign, "boltz2-smoke", "esmfold2-smoke")
    private = install_runtime(campaign / "private", "esmfold2")
    runtime = dict(private["runtime"], weights="../../private/weights")
    local_scorer(campaign, "private-esm", "esmfold2-smoke", runtime)
    choices = installed_tools(campaign)["scorer_choices"]
    assert "available" in choices and "private-esm" in choices
    assert "unavailable" not in choices and "boltz2-smoke" not in choices
    assert "esmfold2-smoke" not in choices


@pytest.mark.parametrize("installed_variant,selectable", [("mini", True), ("base", False)])
def test_legacy_protenix_without_variant_uses_driver_mini_requirement(campaign, tmp_path, installed_variant, selectable):
    configure_runtime(campaign, install_runtime(tmp_path / "models", f"protenix-{installed_variant}"))
    path = local_scorer(campaign, "legacy", "protenix-mini-smoke")
    fixtures.change(path, lambda raw: raw["settings"]["model"].pop("variant"))
    assert ("legacy" in installed_tools(campaign)["scorer_choices"]) is selectable


def test_text_prompt_only_advertises_available_models_and_creates_selected_run(campaign, tmp_path, monkeypatch):
    configure_runtime(campaign, install_runtime(tmp_path / "models", "boltz2"))
    monkeypatch.setattr(runs_cli, "can_prompt", lambda: True)
    result = CliRunner().invoke(app, ["new-run", "screen", "--interactive", "--directory", str(campaign)],
                                input="rfd4_proteina\nsequence\n12\n")
    assert result.exit_code == 0, result.output
    assert "boltz2-smoke" in result.output
    assert "esmfold2-smoke" not in result.output and "protenix-base-smoke" not in result.output
    run = yaml.safe_load((campaign / "runs/screen/run.yaml").read_text())
    assert set(run["generators"]) == {"rfd4_proteina"}
    assert set(run["scorers"]) == {"sequence"}
