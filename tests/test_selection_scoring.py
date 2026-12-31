"""Named selection scoring must keep exact identities and the producing target context."""
import json
from pathlib import Path

import pytest
import test_round_selection as fixtures
from test_onboarding_cli import invoke, result_of

from bindocracy.campaign.plan import load_plan
from bindocracy.launches.execution import check_launch, prepare_launch
from bindocracy.launches.selections import freeze_selection, review_selection
from bindocracy.runs.manifest import RunManifest
from bindocracy.runs.selection import read_only
from bindocracy.runs.steps import collect_step, generate_step, ingest_step
from bindocracy.store.inspection import ResultsQuery

onboarded = fixtures.onboarded
campaign = fixtures.campaign
round_campaign = fixtures.round_campaign


def reviewed(root, names, *, count=2):
    with read_only(root / "campaign.duckdb") as connection:
        identifiers = [row[0] for row in connection.execute(
            "SELECT d.design_id FROM designs d JOIN runs r USING (run_id) "
            "WHERE r.name IN (SELECT unnest(?)) ORDER BY d.design_id LIMIT ?", [names, count],
        ).fetchall()]
    review = review_selection(root, "shortlist", ResultsQuery(source_runs=tuple(names), designs=tuple(identifiers)))
    freeze_selection(root, "shortlist", review["digest"])
    return identifiers, review


def test_public_selection_scores_only_shortlist_and_ingests_exact_ids(round_campaign):
    root = round_campaign
    source, manifest = fixtures.source(root)
    identifiers, review = reviewed(root, [source["run_id"]])
    checked = result_of(invoke("launch-check", "sequence", "--directory", root, "--selection", "shortlist"))
    assert checked["status"] == "ready"
    record = result_of(invoke("score-run", "--directory", root, "--selection", "shortlist",
                              "--scorer", "sequence", "--plan-only"))
    assert record["selection_name"] == "shortlist" and record["state"] == "WAITING"
    from test_campaign_control import Scheduler

    from bindocracy.launches.status import status_report
    scheduler = Scheduler()
    row = next(row for row in status_report(root, scheduler=scheduler.transport)["runs"]
               if row["run_id"] == record["run_id"])
    assert row["selection_name"] == "shortlist" and row["state"] == "WAITING"
    selection = fixtures.selection(record)
    assert [entry.design_id for entry in selection.entries] == identifiers
    assert selection.query["review_digest"] == review["digest"]
    planned = RunManifest.read(load_plan(record["plan"])["runs"][0]["manifest"])
    assert planned.parent_run_id == manifest.run_id
    output = Path(record["result_directory"])
    for task in planned.tasks:
        assert generate_step(output / "run.json", task.task_id, planned.path(task.log), planned.path(task.status)) == 0
    collect_step(output / "run.json", output / "collected.json", output / "logs/collect.log")
    ingest_step(record["database"], output / "collected.json", output / "ingested.json", output / "logs/ingest.log")
    with read_only(root / "campaign.duckdb") as connection:
        measured = connection.execute("SELECT DISTINCT design_id FROM metrics WHERE run_id = ? ORDER BY design_id",
                                      [planned.run_id]).fetchall()
    assert [row[0] for row in measured] == sorted(identifiers)
    assert result_of(invoke("results", "--directory", root, "--source-run", source["run_id"]))["candidate_count"] == 4
    # Dropping the check would hide real cross-selection identity corruption.
    execution_manifest = root / "runs" / record["run_id"] / "manifest.json"
    changed = json.loads(execution_manifest.read_text())
    changed["selection_name"] = "different-shortlist"
    execution_manifest.write_text(json.dumps(changed))
    row = next(row for row in status_report(root, scheduler=scheduler.transport)["runs"]
               if row["run_id"] == record["run_id"])
    assert row["state"] == "UNKNOWN" and "different launch identities" in row["error"]


def test_partial_sources_require_explicit_review_and_keep_original_context(round_campaign):
    root = round_campaign
    # The saved native output has four candidates, fewer than the eight requested.
    # Ingest it through the real parser so this is a genuinely partial source.
    fixtures.launches.change(root / "launches/rfd4_proteina/config.yaml",
                             lambda document: document["settings"]["sampling"].update(designs_per_job=8))
    source, manifest = fixtures.source(root)
    identifiers, review = reviewed(root, [source["run_id"]])
    assert any("partial" in warning for warning in review["warnings"])
    fixtures.launches.change(root / "campaign.yaml", lambda document: document["target"].update(hotspots=["A17"]))
    record = prepare_launch(root, "sequence", selection_name="shortlist")
    assert record["effective_target"]["hotspots"] == manifest.config.general_config_json["target"]["hotspots"]
    assert [entry.design_id for entry in fixtures.selection(record).entries] == identifiers
    with pytest.raises(ValueError, match="failed, partial"):
        prepare_launch(root, "sequence", source_run=source["run_id"])


def test_mixed_contexts_rejected_before_allocating_score_run(round_campaign):
    root = round_campaign
    first, _ = fixtures.source(root)
    fixtures.launches.change(root / "launches/rfd4_proteina/config.yaml", lambda document: document.update(hotspots=["A4"]))
    second, _ = fixtures.source(root)
    review = review_selection(root, "mixed", ResultsQuery(source_runs=(first["run_id"], second["run_id"])))
    freeze_selection(root, "mixed", review["digest"])
    with pytest.raises(ValueError, match="different target/hotspot"):
        prepare_launch(root, "sequence", selection_name="mixed")
    assert not (root / "runs/r0003").exists()


def test_multiple_origins_record_exact_source_ids(round_campaign):
    root = round_campaign
    first, manifest1 = fixtures.source(root)
    second, manifest2 = fixtures.source(root)
    review = review_selection(root, "union", ResultsQuery(source_runs=(first["run_id"], second["run_id"])))
    freeze_selection(root, "union", review["digest"])
    record = prepare_launch(root, "sequence", selection_name="union")
    manifest = RunManifest.read(load_plan(record["plan"])["runs"][0]["manifest"])
    assert set(manifest.parent_run_ids) == {manifest1.run_id, manifest2.run_id}
    assert fixtures.selection(record).n_designs == 8


@pytest.mark.parametrize("case", ["not-frozen", "source-and-selection", "generator", "tampered-fasta"])
def test_invalid_selected_scoring_never_allocates_or_submits(round_campaign, case):
    root = round_campaign
    source, _ = fixtures.source(root)
    if case == "not-frozen":
        review_selection(root, "shortlist", ResultsQuery())
    else:
        reviewed(root, [source["run_id"]])
    if case == "tampered-fasta":
        fasta = next((root / "selections/shortlist/frozen").glob("*.fasta"))
        fasta.write_text(">000000\nAAAA\n")
    kwargs = {"selection_name": "shortlist"}
    name = "rfd4_proteina" if case == "generator" else "sequence"
    if case == "source-and-selection":
        kwargs["source_run"] = source["run_id"]
    with pytest.raises(ValueError):
        check_launch(root, name, **kwargs)
    with pytest.raises(ValueError):
        prepare_launch(root, name, **kwargs)
    assert not (root / "runs/r0002").exists()


def test_score_cli_requires_one_source_but_authoring_does_not(round_campaign):
    root = round_campaign
    assert invoke("score-run", "--directory", root, "--scorer", "sequence", "--plan-only").exit_code == 2
    assert invoke("score-run", "r0001", "--directory", root, "--scorer", "sequence",
                  "--selection", "name", "--plan-only").exit_code == 2
    authored = result_of(invoke("score-run", "--directory", root, "--scorer", "sequence", "--author-only"))
    assert Path(authored["config"]).is_file()
    assert not list((root / "runs").iterdir())


def test_preparation_key_never_replaces_selected_membership(round_campaign):
    root = round_campaign
    source, _ = fixtures.source(root)
    reviewed(root, [source["run_id"]])
    first = prepare_launch(root, "sequence", selection_name="shortlist", preparation_key="selected-score")
    replay = prepare_launch(root, "sequence", selection_name="shortlist", preparation_key="selected-score")
    assert first["run_id"] == replay["run_id"] and first["digest"] == replay["digest"]
    assert json.loads(Path(first["plan"]).read_text())["launch"]["selection_name"] == "shortlist"
