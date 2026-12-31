"""Public round authoring: exact unions, hotspot isolation, and shared budgets."""
import pytest
import test_pipeline_authoring as authoring
import yaml
from pydantic import ValidationError
from test_launch_execution import change
from typer.testing import CliRunner

from bindocracy.cli import app
from bindocracy.launches.authoring import add_launch
from bindocracy.pipelines.models import Pipeline, Stage
from bindocracy.pipelines.planning import init_pipeline, plan_pipeline

campaign = authoring.campaign
onboarded = authoring.onboarded


def round_document(root, name="round"):
    return yaml.safe_load((root / "pipelines" / name / "pipeline.yaml").read_text())


def prepare(root, *, different_hotspot=False):
    authoring.generators(root)
    if different_hotspot:
        change(root / "launches/second/config.yaml", lambda launch: launch.update(hotspots=["A4"]))
    change(root / "campaign.yaml", lambda raw: raw["site"].update(max_workers=4, max_total_gpus=4))
    for name in ("rfd4_proteina", "second"):
        change(root / "launches" / name / "config.yaml",
               lambda launch: launch["settings"]["sampling"].update(jobs=3))
    authoring.scorer(root, "sequence", "sequence")


def test_repeated_design_cli_freezes_union_and_fair_generation_shares(campaign):
    prepare(campaign)
    result = CliRunner().invoke(app, [
        "pipeline-init", "round", "--directory", str(campaign),
        "--design", "rfd4_proteina", "--design", "second", "--scorer", "sequence",
    ])
    assert result.exit_code == 0, result.output
    plan = plan_pipeline(campaign, "round")
    scoring = plan["pipeline"]["stages"][-1]
    assert scoring["source"] is None
    assert scoring["sources"] == ["rfd4_proteina", "second"]
    assert scoring["after"] == ["rfd4_proteina", "second"]
    assert plan["pipeline"]["concurrency"] == 4
    assert plan["stage_workers"]["rfd4_proteina"] == plan["stage_workers"]["second"] == 2
    assert plan["task_counts"] == {"rfd4_proteina": 3, "second": 3}
    assert not list((campaign / "runs").iterdir())


def test_heterogeneous_gpu_costs_leave_capacity_for_both_generators(campaign):
    prepare(campaign)
    add_launch(campaign, "wide", "boltzgen", binder_length=80, resource_override={"gpus": 3})
    init_pipeline(campaign, "round", ["sequence"], design=["wide", "second"])
    plan = plan_pipeline(campaign, "round")
    assert plan["stage_workers"]["wide"] == 1
    assert plan["stage_workers"]["second"] == 1
    assert sum(plan["stage_workers"][name] * plan["launches"][name]["resources"]["gpus"]
               for name in ("wide", "second")) == 4


def test_hotspot_branches_reuse_launches_without_mixing_candidate_contexts(campaign):
    prepare(campaign, different_hotspot=True)
    init_pipeline(campaign, "round", ["sequence"], design=["rfd4_proteina", "second"])
    plan = plan_pipeline(campaign, "round")
    scorers = plan["pipeline"]["stages"][2:]
    assert [stage["launch"] for stage in scorers] == ["sequence", "sequence"]
    assert [stage["source"] for stage in scorers] == ["rfd4_proteina", "second"]
    assert all(stage["after"] == ["rfd4_proteina", "second"] for stage in scorers)
    assert plan["targets"][scorers[0]["name"]]["hotspots"] == ["A3"]
    assert plan["targets"][scorers[1]["name"]]["hotspots"] == ["A4"]


def test_context_local_geometry_and_metric_inference(campaign):
    prepare(campaign, different_hotspot=True)
    authoring.scorer(campaign, "prediction", "boltz2-smoke")
    authoring.scorer(campaign, "geometry", "epitope")
    authoring.scorer(campaign, "ranking", "weighted-objective")
    init_pipeline(campaign, "round", ["ranking", "geometry", "prediction"],
                  design=["rfd4_proteina", "second"])
    stages = {stage["name"]: stage for stage in round_document(campaign)["stages"]}
    for context in (1, 2):
        suffix = f"-context{context}"
        assert stages["geometry" + suffix]["structures_from"] == "prediction" + suffix
        inputs = stages["ranking" + suffix]["metric_inputs"]
        assert inputs["confidence"]["stage"] == "prediction" + suffix
        assert inputs["distance"]["stage"] == "geometry" + suffix


def test_all_generators_excludes_scorers_and_plan_only_never_submits(campaign):
    prepare(campaign)
    result = CliRunner().invoke(app, [
        "generate-all", "--directory", str(campaign), "--name", "round", "--plan-only",
    ])
    assert result.exit_code == 0, result.output
    assert "3 generation jobs" in result.output
    assert "up to 2 workers" in result.output
    assert "Nothing submitted" in result.output
    assert {stage["launch"] for stage in round_document(campaign)["stages"]} == {"rfd4_proteina", "second"}
    assert not list((campaign / "runs").iterdir())


def test_all_generators_combines_scoring_and_rejects_conflicting_selection(campaign):
    prepare(campaign)
    command = ["pipeline-init", "round", "--directory", str(campaign),
               "--all-generators", "--scorer", "sequence"]
    rejected = CliRunner().invoke(app, [*command, "--source-run", "r0001"])
    assert rejected.exit_code == 2
    assert not (campaign / "pipelines/round").exists()
    result = CliRunner().invoke(app, command)
    assert result.exit_code == 0, result.output
    assert round_document(campaign)["stages"][-1]["sources"] == ["rfd4_proteina", "second"]


def test_handwritten_mixed_context_union_rejected_before_run(campaign):
    prepare(campaign, different_hotspot=True)
    init_pipeline(campaign, "round", ["sequence"], design=["rfd4_proteina", "second"])
    path = campaign / "pipelines/round/pipeline.yaml"
    def mix(raw):
        raw["stages"][-1].update(source=None, sources=["rfd4_proteina", "second"])
    change(path, mix)
    with pytest.raises(ValueError, match="source contexts differ"):
        plan_pipeline(campaign, "round")
    assert not list((campaign / "runs").iterdir())


@pytest.mark.parametrize("sources,after,source", [
    (["a", "a"], [], None), (["a"], [], "b"), ([], ["a", "a"], None),
    (["source"], [], None), ([], ["source"], None),
])
def test_ambiguous_or_duplicate_dependency_lists_rejected(sources, after, source):
    with pytest.raises(ValidationError):
        Stage(name="score", launch="sequence", deadline_seconds=60,
              sources=sources, after=after, source=source)


@pytest.mark.parametrize("concurrency", [0, -1, True, 1.5])
def test_invalid_concurrency_rejected(campaign, concurrency):
    prepare(campaign)
    raw = round_document(campaign, "screen")
    raw["concurrency"] = concurrency
    with pytest.raises(ValidationError):
        Pipeline.model_validate(raw)


def test_unknown_barrier_rejected_before_plan_publication(campaign):
    prepare(campaign)
    init_pipeline(campaign, "round", ["sequence"], design=["rfd4_proteina", "second"])
    change(campaign / "pipelines/round/pipeline.yaml", lambda raw: raw["stages"][-1].update(after=["missing"]))
    with pytest.raises(ValueError, match="earlier stage"):
        plan_pipeline(campaign, "round")
    assert not list((campaign / "runs").iterdir())
    assert not (campaign / "pipelines/round/current.json").exists()
