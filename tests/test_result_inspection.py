"""Review consumers must never confuse a display page or failed score with a shortlist."""
import json
from pathlib import Path

import pytest
import test_campaign_results as fixtures
from test_onboarding_cli import invoke, result_of

from bindocracy.launches.inspection_cli import render_selection
from bindocracy.launches.results import results_report
from bindocracy.launches.selections import (
    freeze_selection,
    load_frozen_selection,
    review_selection,
    show_selection,
)
from bindocracy.store.inspection import ResultsQuery
from bindocracy.store.locking import locked_connection

campaign = fixtures.campaign
onboarded = fixtures.onboarded
populated = fixtures.populated


def scoped(**changes):
    return ResultsQuery(evaluator="r0002", metric="iptm", **changes)


def test_metric_threshold_is_exact_and_read_only(populated):
    root, _ = populated
    database = root / "campaign.duckdb"
    before = database.stat().st_mtime_ns
    report = result_of(invoke("results", "--directory", root, "--evaluator", "r0002", "--metric", "iptm",
                              "--min-score", "0.8", "--max-score", "0.8", "--order", "score-desc"))
    assert [row["design_id"] for row in report["candidates"]] == ["candidate-0"]
    assert report["candidates"][0]["metric_value"] == 0.8
    assert results_report(root, query=scoped(replicate=1, min_score=0.7))["candidate_count"] == 0
    assert database.stat().st_mtime_ns == before


def test_human_review_names_incomplete_evaluator_and_configuration(populated):
    root, _ = populated
    review = review_selection(root, "metric-review", scoped(min_score=0.7000000000000001))
    text = render_selection(review)
    assert "Evaluator: r0002 (scorer)" in text and "partial" in text
    assert "Model configuration:" in text
    assert "do not establish completion" in " ".join(text.split())
    assert "Required value >= 0.7000000000000001" in text


def test_pagination_keeps_full_coverage_and_explicit_sort(populated):
    root, _ = populated
    report = results_report(root, query=scoped(order="score-desc"), limit=1, offset=4)
    assert [row["design_id"] for row in report["candidates"]] == ["candidate-4"]
    assert report["candidate_count"] == 5
    assert report["coverage"][0]["requested"] == 4
    assert report["coverage"][0]["unreported"] == 1
    assert {row["name"] for row in report["runs"]} == {"r0001", "r0002", "r0003"}
    empty = results_report(root, query=scoped(), limit=1, offset=100)
    assert empty["candidates"] == [] and empty["coverage"] == report["coverage"]
    assert empty["candidate_count"] == 5


def test_hotspot_tool_length_and_prefix_selectors(populated):
    root, _ = populated
    selected = result_of(invoke("results-select", "picked", "--directory", root, "--source-run", "r0001",
                               "--tool", "rfd4_proteina", "--hotspot", "A3", "--min-length", "6",
                               "--max-length", "6", "--design", "candidate-1", "--design", "candidate-2"))
    assert [row["design_id"] for row in selected["candidates"]] == ["candidate-1", "candidate-2"]
    assert selected["state"] == "review"
    assert results_report(root, query=ResultsQuery(hotspots=("A67",)))["candidate_count"] == 0
    assert results_report(root, query=ResultsQuery(hotspots=("A3", "A67")))["candidate_count"] == 0
    assert results_report(root, query=ResultsQuery(min_length=7))["candidate_count"] == 0
    ambiguous = invoke("results", "--directory", root, "--design", "candidate")
    assert ambiguous.exit_code == 2 and "unique prefix" in ambiguous.stderr


@pytest.mark.parametrize("arguments", [
    {"metric": "iptm"}, {"evaluator": "r0002"}, {"min_score": 0.5}, {"replicate": 1},
    {"order": "score-desc"}, {"min_length": 0}, {"min_length": 8, "max_length": 7},
    {"evaluator": "r0002", "metric": "iptm", "min_score": 0.9, "max_score": 0.8},
    {"evaluator": "r0002", "metric": "iptm", "min_score": float("nan")},
    {"evaluator": "r0002", "metric": "iptm", "max_score": float("inf")},
])
def test_invalid_filter_contract(arguments):
    with pytest.raises(ValueError):
        ResultsQuery(**arguments)


@pytest.mark.parametrize("changes", [{"replicate": 99}, {"metric": "not-recorded"}, {"evaluator": "r0003"}])
def test_unrecorded_metric_scope_is_not_invented(populated, changes):
    root, _ = populated
    query = ResultsQuery(**{"evaluator": "r0002", "metric": "iptm", **changes})
    with pytest.raises(ValueError, match="No recorded metric"):
        results_report(root, query=query)


def test_nonfinite_failed_and_unreported_never_pass(populated):
    root, _ = populated
    with locked_connection(root / "campaign.duckdb") as connection:
        connection.execute("UPDATE metrics SET value = 'Infinity'::DOUBLE WHERE replicate = 0 AND status = 'ok'")
    assert results_report(root, query=scoped(min_score=-1))["candidate_count"] == 0
    report = result_of(invoke("results", "--directory", root, "--evaluator", "r0002", "--metric", "iptm"))
    assert [row["metric_status"] for row in report["candidates"]] == [
        "invalid", "failed", "missing", "unreported", "unreported",
    ]
    assert all(row["metric_value"] is None for row in report["candidates"])


def test_review_all_not_page_and_freeze_requires_approval(populated):
    root, _ = populated
    before = (root / "campaign.duckdb").stat().st_mtime_ns
    review = result_of(invoke("results-select", "all", "--directory", root))
    assert review["candidate_count"] == 5 and review["state"] == "review"
    assert not (root / "selections/all/frozen").exists()
    assert invoke("selection-freeze", "all", "--directory", root).exit_code == 2
    assert invoke("selection-freeze", "all", "--directory", root, "--approve", "wrong").exit_code == 2
    frozen = result_of(invoke("selection-freeze", "all", "--directory", root, "--approve", review["digest"]))
    assert frozen["state"] == "frozen" and Path(frozen["fasta"]).is_file()
    assert load_frozen_selection(root, "all").n_designs == 5
    assert freeze_selection(root, "all", review["digest"]) == frozen
    assert (root / "campaign.duckdb").stat().st_mtime_ns == before
    assert invoke("results-select", "all", "--directory", root).exit_code == 2


def test_score_changes_before_freeze_refuse_but_after_freeze_do_not_reselect(populated):
    root, _ = populated
    review = review_selection(root, "first", scoped(min_score=0.7))
    frozen = freeze_selection(root, "first", review["digest"])
    review_selection(root, "stale", scoped(min_score=0.7))
    with locked_connection(root / "campaign.duckdb") as connection:
        connection.execute("UPDATE metrics SET value = 0.1 WHERE replicate = 0 AND status = 'ok'")
    with pytest.raises(ValueError, match="evidence changed"):
        stale = show_selection(root, "stale")
        freeze_selection(root, "stale", stale["digest"])
    selected = load_frozen_selection(root, "first")
    assert [row.design_id for row in selected.entries] == ["candidate-0"]
    assert show_selection(root, "first")["digest"] == frozen["digest"]


def test_new_candidates_do_not_expand_review_and_exact_id_wins(populated):
    root, _ = populated
    review = review_selection(root, "before", ResultsQuery())
    with locked_connection(root / "campaign.duckdb") as connection:
        connection.execute("INSERT INTO designs (design_id, run_id, native_id, candidate_type, sequence, length, status, created_at) "
                           "SELECT 'candidate-01', run_id, 'new', 'sequence', 'ACDEFG', 6, 'produced', now() "
                           "FROM designs WHERE design_id = 'candidate-0'")
    assert results_report(root, design="candidate-0")["design"] == "candidate-0"
    assert results_report(root)["candidate_count"] == 6
    freeze_selection(root, "before", review["digest"])
    assert load_frozen_selection(root, "before").n_designs == 5


def test_empty_and_backbones_require_explicit_exclusion(populated):
    root, _ = populated
    review = review_selection(root, "empty", ResultsQuery(min_length=100))
    with pytest.raises(ValueError, match="empty selection"):
        freeze_selection(root, "empty", review["digest"])
    with locked_connection(root / "campaign.duckdb") as connection:
        connection.execute("INSERT INTO designs (design_id, run_id, native_id, candidate_type, status, created_at) "
                           "SELECT 'backbone', run_id, 'bb', 'backbone', 'produced', now() FROM designs WHERE design_id = 'candidate-0'")
    review = review_selection(root, "backbones", ResultsQuery())
    with pytest.raises(ValueError, match="sequences-only"):
        freeze_selection(root, "backbones", review["digest"])
    review = review_selection(root, "sequences", ResultsQuery(require_sequence=True))
    freeze_selection(root, "sequences", review["digest"])
    assert load_frozen_selection(root, "sequences").n_designs == 5


@pytest.mark.parametrize("damage", ["review", "manifest", "fasta", "database-sequence", "database-origin"])
def test_damaged_frozen_selection_is_not_consumed(populated, damage):
    root, _ = populated
    review = review_selection(root, "safe", ResultsQuery())
    report = freeze_selection(root, "safe", review["digest"])
    if damage == "fasta":
        Path(report["fasta"]).write_text(">000000\nAAAA\n")
    elif damage in {"review", "manifest"}:
        path = Path(report[damage])
        payload = json.loads(path.read_text())
        if damage == "review":
            payload["candidates"][0]["sequence"] = "AAAAAA"
        else:
            payload["entries"][0]["sequence"] = "AAAAAA"
        path.write_text(json.dumps(payload))
    else:
        with locked_connection(root / "campaign.duckdb") as connection:
            field, value = ("sequence", "AAAAAA") if damage == "database-sequence" else ("native_id", "changed")
            # The unreferenced fifth design can have its indexed native ID replaced;
            # DuckDB correctly refuses indexed updates on FK-referenced candidates.
            identifier = "candidate-0" if damage == "database-sequence" else "candidate-4"
            connection.execute(f"UPDATE designs SET {field} = ? WHERE design_id = ?", [value, identifier])
    with pytest.raises(ValueError):
        load_frozen_selection(root, "safe")


def test_safe_names_and_detail_offset_fail_without_publication(populated):
    root, _ = populated
    with pytest.raises(ValueError):
        review_selection(root, "../escape", ResultsQuery())
    with pytest.raises(ValueError, match="offset"):
        results_report(root, design="candidate-0", offset=1)
