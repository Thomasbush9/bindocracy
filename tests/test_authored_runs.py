"""Authored public services: real native planning/parsing/ingestion, injected Slurm."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import test_launch_execution as fixtures
import yaml
from test_campaign_control import Scheduler
from test_launch_execution import change
from test_onboarding_cli import invoke, result_of
from test_pipelines import complete_scheduler, finish_function, finish_generation
from typer.testing import CliRunner

from bindocracy.cli import app
from bindocracy.launches import runs_cli
from bindocracy.launches.authoring import load_launch
from bindocracy.launches.execution import prepare_launch, read_record
from bindocracy.launches.runs import (
    add_campaign_scorer,
    load_run,
    new_run,
    run_authored,
    run_campaign,
)
from bindocracy.launches.scoring import (
    complete_candidates,
    expected_measurements,
    protocol_identity,
    score_database,
)
from bindocracy.launches.status import render_status, status_report
from bindocracy.pipelines.execution import tick
from bindocracy.runs.selection import read_only
from bindocracy.store.locking import locked_connection

campaign = fixtures.campaign
onboarded = fixtures.onboarded


def author(root, tmp_path, name="screen", *, multi=False):
    generator = load_launch(root, "rfd4_proteina").model_dump(mode="json")
    generator["settings"]["sampling"].update(jobs=1, designs_per_job=4, batch_size=2)
    raw = {"generators": {"design": generator}, "scorers": {"sequence": "sequence"}}
    if multi:
        raw["generators"]["second"] = {**generator, "resources": {**generator["resources"], "cpus": 3}}
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(raw))
    return new_run(root, name, config=path)


def execution(root, name="screen"):
    return Path(json.loads((root / "runs" / name / "execution.json").read_text())["plan"])


def advance_scoring(root, result, scheduler):
    path = Path(result["scorers"][0]["executions"][-1]["plan"])
    journal = json.loads((path.parent / "control/journal.json").read_text())
    attempt = journal["attempts"][-1]["id"]
    status = tick(path, attempt, scheduler=scheduler.transport)
    record = read_record(root, status["stages"][0]["run_id"])
    finish_function(record)
    complete_scheduler(scheduler, record)
    assert tick(path, attempt, scheduler=scheduler.transport)["state"] == "COMPLETED"
    return record


def test_authoring_requires_both_roles_and_installed_assets(campaign, tmp_path):
    raw = tmp_path / "empty.yaml"
    raw.write_text("generators: {}\nscorers: {}\n")
    with pytest.raises(ValueError, match="at least one generator and one scorer"):
        new_run(campaign, "empty", config=raw)
    with pytest.raises(ValueError, match="not installed/configured"):
        new_run(campaign, "missing", generators=["genie3"], scorers=["sequence"], binder_length=8)
    assert not (campaign / "runs/empty").exists()
    assert not (campaign / "runs/missing").exists()


def test_public_yaml_authoring_preserves_tool_resources_and_relative_paths(campaign, tmp_path):
    script = tmp_path / "measure.py"
    script.write_text("def evaluate(candidate):\n    return {'value': 1.0}\n")
    generator = load_launch(campaign, "rfd4_proteina").model_dump(mode="json")
    config = tmp_path / "draft.yaml"
    config.write_text(yaml.safe_dump({
        "generators": {"design": generator},
        "scorers": {"custom": {"tool": "function", "resources": {"gpus": 0, "cpus": 3},
            "settings": {"function": {"name": "custom", "script": "measure.py", "inputs": ["sequence"],
                                      "metrics": {"value": {"direction": "max"}}}}}},
    }))
    result = result_of(invoke("new-run", "named", "--directory", campaign, "--config", config))
    assert Path(result["config"]) == campaign / "runs/named/run.yaml"
    _, _, _, document, launches = load_run(campaign, "named")
    assert launches["custom"].settings["function"]["script"] == str(script)
    assert launches["custom"].resources.cpus == 3
    assert launches["custom"].resources.gpus == 0
    assert document.orchestration["stages"][1]["source"] == "design"
    assert not (campaign / "pipelines").exists()
    before = (campaign / "runs/named/run.yaml").read_bytes()
    with pytest.raises(ValueError, match="already exists"):
        new_run(campaign, "named", config=config)
    assert (campaign / "runs/named/run.yaml").read_bytes() == before


@pytest.mark.parametrize("enabled, expected", [(True, "EDITABLE"), (False, "DISABLED")])
def test_status_distinguishes_authored_runs_from_native_records(campaign, tmp_path, enabled, expected):
    author(campaign, tmp_path)
    change(campaign / "runs/screen/run.yaml", lambda value: value.update(enabled=enabled))
    scheduler = Scheduler()
    report = status_report(campaign, scheduler=scheduler.transport)
    assert report["runs"] == []
    assert [(row["name"], row["state"]) for row in report["authored_runs"]] == [("screen", expected)]
    assert f"Run screen: {expected}" in render_status(report)
    assert "No recorded runs" not in render_status(report)
    assert scheduler.args == []
    assert status_report(campaign, config="screen", scheduler=scheduler.transport)["authored_runs"]
    assert not status_report(campaign, tool="boltzgen", scheduler=scheduler.transport)["authored_runs"]


def test_status_keeps_malformed_authored_runs_visible(campaign, tmp_path):
    author(campaign, tmp_path)
    change(campaign / "runs/screen/run.yaml", lambda value: value.update(generators={}))
    row = status_report(campaign)["authored_runs"][0]
    assert row["state"] == "UNKNOWN"
    assert "generators" in row["error"]


def test_native_stages_have_distinct_ids_and_done_requires_ingestion(campaign, tmp_path):
    author(campaign, tmp_path, multi=True)
    scheduler = Scheduler()
    initial = run_authored(campaign, "screen", scheduler=scheduler.transport)
    path = execution(campaign)
    attempt = initial["attempts"][-1]["id"]
    (campaign / "runs/screen/DONE").touch()
    assert run_authored(campaign, "screen", scheduler=scheduler.transport)["state"] != "DONE"
    assert status_report(campaign, scheduler=scheduler.transport)["authored_runs"][0]["state"] != "DONE"
    assert len(scheduler.args) == 1
    status = tick(path, attempt, scheduler=scheduler.transport)
    for label in ("design", "second"):
        stage = next(item for item in status["stages"] if item["name"] == label)
        record = read_record(campaign, stage["run_id"])
        finish_generation(record)
        complete_scheduler(scheduler, record)
        status = tick(path, attempt, scheduler=scheduler.transport)
    scorer = read_record(campaign, status["stages"][-1]["run_id"])
    assert run_authored(campaign, "screen", scheduler=scheduler.transport)["state"] != "DONE"
    filtered = status_report(campaign, tool="rfd4_proteina", scheduler=scheduler.transport)
    assert filtered["authored_runs"][0]["state"] != "DONE"
    finish_function(scorer)
    complete_scheduler(scheduler, scorer)
    tick(path, attempt, scheduler=scheduler.transport)
    result = run_authored(campaign, "screen", scheduler=scheduler.transport)
    assert result["name"] == "screen" and result["state"] == "DONE"
    reported = status_report(campaign, config="screen", scheduler=scheduler.transport)
    assert reported["authored_runs"][0]["state"] == "DONE"
    assert len(reported["authored_runs"][0]["stages"]) == 3
    assert len({stage["run_id"] for stage in result["stages"]}) == 3
    assert len({stage["database_run_id"] for stage in result["stages"]}) == 3
    with read_only(campaign / "campaign.duckdb") as connection:
        assert connection.execute("SELECT count(*) FROM designs").fetchone()[0] == 8
        assert connection.execute("SELECT count(*) FROM runs WHERE kind='evaluate'").fetchone()[0] == 1
    calls = len(scheduler.args)
    run_campaign(campaign, "all", scheduler=scheduler.transport)
    assert len(scheduler.args) == calls


def test_parallel_authored_runs_share_native_campaign_capacity(campaign, tmp_path):
    change(campaign / "campaign.yaml", lambda value: value["site"].update(max_workers=1, max_total_gpus=1))
    author(campaign, tmp_path, name="first")
    author(campaign, tmp_path, name="second")
    scheduler = Scheduler()
    result = run_campaign(campaign, "all", scheduler=scheduler.transport)
    assert len(result["runs"]) == 2 and len(scheduler.args) == 2  # native controllers only
    paths = [execution(campaign, name) for name in ("first", "second")]
    attempts = [row["attempts"][-1]["id"] for row in result["runs"]]
    tick(paths[0], attempts[0], scheduler=scheduler.transport)
    second = tick(paths[1], attempts[1], scheduler=scheduler.transport)
    assert second["stages"][0]["state"] == "WAITING"
    assert len(scheduler.args) == 3
    run_campaign(campaign, "all", scheduler=scheduler.transport)
    assert len(scheduler.args) == 3


def test_terminal_authoring_and_json_never_prompt(campaign, monkeypatch):
    monkeypatch.setattr(runs_cli, "can_prompt", lambda: True)
    result = CliRunner().invoke(app, ["new-run", "terminal", "--interactive", "--directory", str(campaign)],
                                input="rfd4_proteina\nsequence\n12\n")
    assert result.exit_code == 0, result.output
    assert (campaign / "runs/terminal/sequence.yaml").is_file()
    monkeypatch.setattr(runs_cli, "can_prompt", lambda: False)
    result = invoke("new-run", "json", "--tui", "--directory", campaign, input="rfd4_proteina\nsequence\n12\n")
    assert result.exit_code == 2
    assert not (campaign / "runs/json").exists()


def test_different_generator_epitopes_produce_independent_score_branches(campaign, tmp_path):
    generator = load_launch(campaign, "rfd4_proteina").model_dump(mode="json")
    generator["settings"]["sampling"].update(jobs=1, designs_per_job=4, batch_size=2)
    alternate = {**generator, "hotspots": ["A1"]}
    path = tmp_path / "contexts.yaml"
    path.write_text(yaml.safe_dump({"generators": {"first": generator, "second": alternate},
                                    "scorers": {"sequence": "sequence"}}))
    new_run(campaign, "contexts", config=path)
    scheduler = Scheduler()
    dispatched = run_authored(campaign, "contexts", scheduler=scheduler.transport)
    plan = execution(campaign, "contexts")
    attempt = dispatched["attempts"][-1]["id"]
    status = tick(plan, attempt, scheduler=scheduler.transport)
    for label in ("first", "second"):
        stage = next(row for row in status["stages"] if row["name"] == label)
        record = read_record(campaign, stage["run_id"])
        finish_generation(record)
        complete_scheduler(scheduler, record)
        status = tick(plan, attempt, scheduler=scheduler.transport)
    for label in ("sequence-context1", "sequence-context2"):
        stage = next(row for row in status["stages"] if row["name"] == label)
        record = read_record(campaign, stage["run_id"])
        finish_function(record)
        complete_scheduler(scheduler, record)
        status = tick(plan, attempt, scheduler=scheduler.transport)
    assert run_authored(campaign, "contexts", scheduler=scheduler.transport)["state"] == "DONE"
    with read_only(campaign / "campaign.duckdb") as connection:
        contexts = connection.execute(
            "SELECT c.general_config_json, count(DISTINCT m.design_id) FROM runs r "
            "JOIN configs c USING(model_config_id) JOIN metrics m USING(run_id) "
            "WHERE r.kind='evaluate' GROUP BY c.general_config_json"
        ).fetchall()
    assert {tuple(json.loads(target)["target"]["hotspots"]): count for target, count in contexts} == {
        ("A3",): 4, ("A1",): 4,
    }


def test_dispatch_refuses_changed_science_but_enablement_can_skip(campaign, tmp_path):
    author(campaign, tmp_path)
    scheduler = Scheduler()
    run_authored(campaign, "screen", scheduler=scheduler.transport)
    change(campaign / "runs/screen/design.yaml", lambda value: value.update(binder_length=70))
    with pytest.raises(ValueError, match="changed after dispatch"):
        run_authored(campaign, "screen", scheduler=scheduler.transport)
    change(campaign / "runs/screen/run.yaml", lambda value: value.update(enabled=False))
    assert run_campaign(campaign, "all", scheduler=scheduler.transport)["runs"][0]["state"] == "DISABLED"
    assert len(scheduler.args) == 1


def test_score_refuses_empty_database_and_missing_scorer(campaign):
    with pytest.raises(ValueError, match="no candidates"):
        score_database(campaign)
    record = prepare_launch(campaign, "rfd4_proteina")
    finish_generation(record)
    with pytest.raises(ValueError, match="No campaign scorer"):
        score_database(campaign)


def test_database_scoring_replays_and_scores_only_new_candidates(campaign):
    change(campaign / "launches/rfd4_proteina/config.yaml", lambda value: value["settings"]["sampling"].update(designs_per_job=4, batch_size=2))
    generated = prepare_launch(campaign, "rfd4_proteina")
    finish_generation(generated)
    result_of(invoke("add-scorer", "sequence", "--preset", "sequence", "--directory", campaign))
    scheduler = Scheduler()
    first = score_database(campaign, scorer="sequence", scheduler=scheduler.transport)
    assert first["scorers"][0]["new_candidates"] == 4
    repeated = score_database(campaign, scorer="sequence", scheduler=scheduler.transport)
    assert repeated["scorers"][0]["new_candidates"] == 0
    assert len(scheduler.args) == 1
    advance_scoring(campaign, first, scheduler)
    complete = score_database(campaign, scorer="sequence", scheduler=scheduler.transport)
    assert complete["scorers"][0]["state"] == "DONE"
    assert complete["scorers"][0]["missing"] == 0
    second = prepare_launch(campaign, "rfd4_proteina")
    finish_generation(second)
    extension = score_database(campaign, scorer="sequence", scheduler=scheduler.transport)
    assert extension["scorers"][0]["complete"] == 4
    assert extension["scorers"][0]["new_candidates"] == 4
    advance_scoring(campaign, extension, scheduler)
    assert score_database(campaign, scorer="sequence", scheduler=scheduler.transport)["scorers"][0]["complete"] == 8


def test_exact_protocol_metric_replica_and_finite_coverage(campaign):
    change(campaign / "launches/rfd4_proteina/config.yaml", lambda value: value["settings"]["sampling"].update(designs_per_job=4, batch_size=2))
    generated = prepare_launch(campaign, "rfd4_proteina")
    finish_generation(generated)
    add_campaign_scorer(campaign, "sequence", preset="sequence")
    scheduler = Scheduler()
    first = score_database(campaign, scorer="sequence", scheduler=scheduler.transport)
    record = advance_scoring(campaign, first, scheduler)
    with read_only(campaign / "campaign.duckdb") as connection:
        run_id, workflow, config, general = connection.execute(
            "SELECT r.run_id, r.workflow_metadata, c.model_config_json, c.general_config_json "
            "FROM runs r JOIN configs c USING(model_config_id) WHERE kind='evaluate'"
        ).fetchone()
        workflow, config, general = map(json.loads, (workflow, config, general))
        required = expected_measurements("function", workflow, config)
        identity = protocol_identity("function", workflow, config, general["target"])
        assert len(complete_candidates(connection, tool="function", identity=identity, required=required)) == 4
        assert not complete_candidates(connection, tool="function", identity="different-protocol", required=required)
        assert not complete_candidates(connection, tool="function", identity=identity, required=required | {(next(iter(required))[0], 1)})
    with locked_connection(campaign / "campaign.duckdb") as connection:
        rows = connection.execute("SELECT metric_id, design_id FROM metrics WHERE run_id=? AND name='sequence_length' ORDER BY design_id", [run_id]).fetchall()
        connection.execute("DELETE FROM metrics WHERE metric_id=?", [rows[0][0]])
        connection.execute("UPDATE metrics SET value='NaN'::DOUBLE WHERE metric_id=?", [rows[1][0]])
        connection.execute("UPDATE metrics SET status='failed' WHERE metric_id=?", [rows[2][0]])
    with read_only(campaign / "campaign.duckdb") as connection:
        assert complete_candidates(connection, tool="function", identity=identity, required=required) == {rows[3][1]}
    result = score_database(campaign, scorer="sequence", scheduler=scheduler.transport)
    assert result["scorers"][0]["missing"] == 3
    assert result["scorers"][0]["new_candidates"] == 0  # no implicit retry of incomplete evidence
    assert record["stage"] == "score"
    with locked_connection(campaign / "campaign.duckdb") as connection:
        connection.execute("INSERT INTO runs SELECT * REPLACE ('split-evaluation' AS run_id) FROM runs WHERE run_id=?", [run_id])
        connection.execute("UPDATE metrics SET run_id='split-evaluation' WHERE metric_id=?", [rows[3][0]])
        assert not complete_candidates(connection, tool="function", identity=identity, required=required)
