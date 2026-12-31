"""A campaign browser must not mistake unscored candidates for successful scores."""
import json
from pathlib import Path

import pytest
import test_launch_execution as fixtures
from test_onboarding_cli import invoke, result_of

from bindocracy.launches.results import render_results, results_report
from bindocracy.runs.designset import build_design_set, write_design_set
from bindocracy.store.query import DesignQuery, select_designs
from bindocracy.store.records import (
    ArtifactRecord,
    CollectedRun,
    ConfigRecord,
    DesignRecord,
    MetricRecord,
    RunRecord,
)
from bindocracy.store.store import CampaignStore

campaign = fixtures.campaign
onboarded = fixtures.onboarded


@pytest.fixture
def populated(campaign):
    database = campaign / "campaign.duckdb"
    config = ConfigRecord(general_name="target", general_schema_version=1,
                          general_config_json={"target": {"hotspots": ["A3"]}},
                          model_name="epitope-a", tool="rfd4_proteina", model_schema_version=1,
                          model_config_json={"name": "epitope-a"})
    source = RunRecord(name="r0001", tool="rfd4_proteina", kind="generate",
                       model_config_id=config.model_config_id, status="succeeded",
                       output_uri=str(campaign / "runs/r0001/results"))
    directory = campaign / "runs/r0001"
    directory.mkdir(parents=True)
    (directory / "manifest.json").write_text(json.dumps({
        "run_id": "r0001", "tool": "rfd4_proteina", "config": "actual-launch",
        "result_directory": source.output_uri,
    }))
    designs = tuple(DesignRecord(design_id=f"candidate-{i}", run_id=source.run_id,
                                 native_id=f"native-{i}", candidate_type="sequence", sequence="ACDEFG")
                    for i in range(5))
    structure = campaign / "pose.cif"
    structure.write_text("data_test\n")
    source_pose = Path(source.output_uri) / "poses/pose.cif"
    source_pose.parent.mkdir(parents=True)
    source_pose.write_text("data_generated\n")
    scored_pose = campaign / "runs/r0002/results/poses/pose.cif"
    scored_pose.parent.mkdir(parents=True)
    scored_pose.write_text("data_predicted\n")
    with CampaignStore(database) as store:
        store.ingest(CollectedRun(run=source, designs=designs, artifacts=(
            ArtifactRecord(run_id=source.run_id, design_id=designs[0].design_id,
                           kind="complex", uri=str(structure)),
            ArtifactRecord(run_id=source.run_id, design_id=designs[0].design_id,
                           kind="generated_structure", uri="poses/pose.cif"),
        )), configs=[config])
        query = DesignQuery(limit=4)
        frozen = build_design_set(select_designs(store.connection, query), database=database, query=query)
        _, manifest = write_design_set(frozen, campaign / "selections")
        scorer = RunRecord(name="r0002", tool="scorer", kind="evaluate",
                           model_config_id=config.model_config_id, status="partial",
                           output_uri=str(scored_pose.parent.parent),
                           workflow_metadata={"design_set_manifest": str(manifest),
                                              "design_set_digest": frozen.digest,
                                              "protocol_sha256": "protocol-a", "model": "boltz2"})
        metrics = (
            MetricRecord(run_id=scorer.run_id, design_id="candidate-0", name="iptm", value=0.8, direction="max"),
            MetricRecord(run_id=scorer.run_id, design_id="candidate-1", name="iptm", value=None, status="failed"),
            MetricRecord(run_id=scorer.run_id, design_id="candidate-2", name="iptm", value=None, status="missing"),
            MetricRecord(run_id=scorer.run_id, design_id="candidate-0", name="iptm", value=0.6, direction="max", replicate=1),
        )
        # Direction is a metric contract, including failed/missing measurements.
        metrics = tuple(metric.model_copy(update={"direction": "max"}) for metric in metrics)
        store.ingest(CollectedRun(run=scorer, metrics=metrics, artifacts=(
            ArtifactRecord(run_id=scorer.run_id, design_id=designs[0].design_id,
                           kind="predicted_structure", uri="poses/pose.cif"),
        )))
        empty = RunRecord(name="r0003", tool="scorer", kind="evaluate", status="failed",
                          model_config_id=config.model_config_id,
                          workflow_metadata=scorer.workflow_metadata, error={"message": "GPU task failed"})
        store.ingest(CollectedRun(run=empty))
    return campaign, manifest


def test_frozen_scope_not_campaign_size_and_replicates_not_pooled(populated):
    root, _ = populated
    report = result_of(invoke("results", "--directory", root, "--limit", "2"))
    assert report["candidate_count"] == 5 and len(report["candidates"]) == 2
    coverage = report["coverage"]
    assert [(row["replicate"], row["ok"], row["failed"], row["missing"])
            for row in coverage] == [(0, 1, 1, 2), (1, 1, 0, 3)]
    assert all(row["requested"] == 4 for row in coverage)
    failed = next(row for row in report["runs"] if row["name"] == "r0003")
    assert failed["coverage"] == {"requested": 4, "measured": 0, "unreported": 4}
    assert failed["status"] == "failed"
    assert report["runs"][0]["hotspots"] == ["A3"]
    assert report["runs"][0]["launch_config"] == "actual-launch"
    assert "GPU task failed" in render_results(report)


def test_details_show_sequence_exact_measurements_and_file_availability(populated):
    root, _ = populated
    report = result_of(invoke("results", "--directory", root, "--design", "candidate-0"))
    candidate = report["candidates"][0]
    assert candidate["sequence"] == "ACDEFG"
    assert candidate["artifacts"][0]["available"] is True
    assert [(row["replicate"], row["value"]) for row in candidate["scores"]] == [(0, 0.8), (1, 0.6)]
    (root / "pose.cif").unlink()
    assert results_report(root, design="candidate-0")["candidates"][0]["artifacts"][0]["available"] is False
    ambiguous = invoke("results", "--directory", root, "--design", "candidate-")
    assert ambiguous.exit_code == 2 and "unique prefix" in ambiguous.stderr


def test_relative_artifacts_use_their_owning_run_not_the_campaign_or_design_run(populated):
    root, _ = populated
    artifacts = results_report(root, design="candidate-0")["candidates"][0]["artifacts"]
    relative = [item for item in artifacts if item["uri"] == "poses/pose.cif"]
    assert len(relative) == 2
    for item in relative:
        assert item["available"] is True
        assert Path(item["path"]) == root / "runs" / item["run_name"] / "results/poses/pose.cif"
    Path(relative[0]["path"]).unlink()
    artifacts = results_report(root, design="candidate-0")["candidates"][0]["artifacts"]
    assert [item["available"] for item in artifacts if item["uri"] == "poses/pose.cif"] == [False, True]


@pytest.mark.parametrize("output_uri", [None, "s3://example/run"])
def test_relative_artifact_without_local_owner_does_not_guess_campaign_location(populated, output_uri):
    root, _ = populated
    with CampaignStore(root / "campaign.duckdb") as store:
        config_id = store.connection.execute("SELECT model_config_id FROM configs LIMIT 1").fetchone()[0]
        run = RunRecord(name="legacy", tool="scorer", kind="evaluate", status="succeeded",
                        model_config_id=config_id, output_uri=output_uri)
        store.ingest(CollectedRun(run=run, artifacts=(
            ArtifactRecord(run_id=run.run_id, design_id="candidate-0", kind="predicted_structure",
                           uri="pose.cif"),
        )))
    report = results_report(root, design="candidate-0")
    artifact = next(item for item in report["candidates"][0]["artifacts"] if item["run_name"] == "legacy")
    assert artifact["available"] is None and "path" not in artifact
    assert "no absolute local run output directory" in render_results(report)


def test_unknown_scope_never_invents_missing_coverage(populated):
    root, manifest = populated
    manifest.unlink()
    report = results_report(root)
    assert all(row["missing"] is None and row["requested"] is None for row in report["coverage"])
    assert report["coverage"][0]["explicit_missing"] == 1
    assert len(report["warnings"]) == 2


def test_filtering_preserves_scope_and_read_only_database(populated):
    root, _ = populated
    database = root / "campaign.duckdb"
    before = database.stat().st_mtime_ns
    report = result_of(invoke("results", "--directory", root, "--source-run", "r0001"))
    assert report["candidate_count"] == 5
    assert database.stat().st_mtime_ns == before
    outside = results_report(root, design="candidate-4")
    assert not outside["coverage"]
    assert [run["name"] for run in outside["runs"]] == ["r0001"]
    assert invoke("results", "--directory", root, "--source-run", "missing").exit_code == 2


def test_empty_campaign_is_helpful_without_modifying_database(campaign):
    database = campaign / "campaign.duckdb"
    before = database.read_bytes()
    report = result_of(invoke("results", "--directory", campaign))
    assert report["database_exists"] and report["candidate_count"] == 0
    assert "No committed results" in render_results(report)
    assert database.read_bytes() == before


def test_nonfinite_values_are_not_successful_scores(populated):
    root, _ = populated
    # Simulate a legacy imported nonfinite value; the browser must emit valid JSON.
    with CampaignStore(root / "campaign.duckdb") as store:
        store.connection.execute("UPDATE metrics SET value = 'Infinity'::DOUBLE WHERE replicate = 1")
    report = result_of(invoke("results", "--directory", root, "--design", "candidate-0"))
    assert report["coverage"][1]["invalid"] == 1
    score = report["candidates"][0]["scores"][1]
    assert score["status"] == "nonfinite" and score["value"] is None
    json.dumps(report, allow_nan=False)
