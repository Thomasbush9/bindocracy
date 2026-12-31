"""CPU-only pipeline contracts: real collection/ingestion, injected Slurm and clock."""
from __future__ import annotations

import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import test_launch_execution as launch_fixtures
import yaml
from conftest import RFD4_EXAMPLE, RFD4_FIXTURE, write_rfd4_task
from test_campaign_control import Scheduler
from test_launch_execution import add_sequence_scorer, change
from test_onboarding_cli import invoke, result_of

from bindocracy.campaign import control
from bindocracy.campaign.models import Controller
from bindocracy.launches.authoring import add_launch
from bindocracy.launches.execution import prepare_launch, read_record
from bindocracy.launches.status import render_status, status_report
from bindocracy.pipelines import execution
from bindocracy.pipelines.execution import pipeline_status, submit_pipeline, tick
from bindocracy.pipelines.planning import init_pipeline, plan_pipeline
from bindocracy.pipelines.results import pipeline_results
from bindocracy.runs.designset import DesignSet
from bindocracy.runs.manifest import RunManifest
from bindocracy.runs.selection import read_only
from bindocracy.runs.steps import collect_step, generate_step, ingest_step
from bindocracy.store.locking import locked_connection

campaign = launch_fixtures.campaign
onboarded = launch_fixtures.onboarded


class Clock:
    now = 1000.0

    def __call__(self):
        return self.now


def pipeline_path(root):
    return root / "pipelines" / "screen" / "pipeline.yaml"


def finish(record, *, ingest=True):
    output = Path(record["result_directory"])
    collect_step(output / "run.json", output / "collected.json", output / "logs/collect.log")
    if ingest:
        ingest_step(record["database"], output / "collected.json", output / "ingested.json", output / "logs/ingest.log")
    (output / "generation.done").touch()
    return RunManifest.read(output / "run.json")


def finish_generation(record, *, status="succeeded", ingest=True):
    output = Path(record["result_directory"])
    target = yaml.safe_load(Path(record["campaign_config"]).read_text())["target"]["name"]
    table = (RFD4_FIXTURE / "per_example_metrics.csv").read_text().replace(RFD4_EXAMPLE, target)
    write_rfd4_task(output, 0, table=table, status={
        "task_id": 0, "status": status, "finished_at": "2026-01-01T00:00:00+00:00",
    })
    return finish(record, ingest=ingest)


def finish_function(record):
    output = Path(record["result_directory"])
    assert generate_step(output / "run.json", 0, output / "logs/generate.log", output / "tasks/0000/status.json") == 0
    return finish(record)


def complete_scheduler(scheduler, record):
    journal = json.loads((Path(record["plan"]).parent / "control/journal.json").read_text())
    for attempt in journal["attempts"]:
        for job in attempt["jobs"]:
            scheduler.jobs[job["id"]]["state"] = "COMPLETED"


def add_objective(root, tmp_path, *, structure=False):
    script = tmp_path / "objective.py"
    script.write_text(
        "from pathlib import Path\nfrom bindocracy_io import run_scoring\n"
        "def score(candidate, args):\n"
        "    value = candidate['metrics']['confidence']\n"
        + ("    value += len(Path(candidate['structure']).read_bytes())\n" if structure else "")
        + "    return {'combined_loss': value * value}\n"
        "if __name__ == '__main__':\n    raise SystemExit(run_scoring(score))\n"
    )
    model = tmp_path / "objective.yaml"
    model.write_text(yaml.safe_dump({
        "schema_version": 1, "tool": "function", "name": "objective",
        "function": {"name": "combine", "script": str(script),
                     "inputs": ["structure"] if structure else [], "required_metrics": ["confidence"],
                     "metrics": {"combined_loss": {"direction": "min"}}},
        "resources": {"gpus": 0, "cpus": 1, "memory_gb": 1, "walltime": "00:01:00"},
    }))
    add_launch(root, "objective", "function", config=model, partition="cpu")
    return script


def configure(root, tmp_path, *, existing=False, objective=False):
    change(root / "launches/rfd4_proteina/config.yaml",
           lambda launch: launch["settings"]["sampling"].update(designs_per_job=4, batch_size=2))
    add_sequence_scorer(root, tmp_path)
    scorers = ["sequence"]
    if objective:
        add_objective(root, tmp_path)
        scorers.append("objective")
    source = None
    if existing:
        source = prepare_launch(root, "rfd4_proteina")
        finish_generation(source)
    init_pipeline(root, "screen", scorers, design=None if existing else "rfd4_proteina",
                  source_run=source["run_id"] if source else None,
                  metrics=["objective:confidence=sequence:sequence_net_charge:0"] if objective else [])
    return source


def approve(root, *, clock=None, scheduler=None):
    clock = clock or Clock()
    scheduler = scheduler or Scheduler()
    plan = plan_pipeline(root, "screen")
    path = Path(plan["plan_dir"]) / "plan.json"
    result = submit_pipeline(path, plan["digest"], scheduler=scheduler.transport, clock=clock)
    return path, result["attempts"][-1]["id"], scheduler, clock


def test_editable_configs_preserve_scorers_and_never_submit_before_approval(campaign, tmp_path):
    project = yaml.safe_load((campaign / "campaign.yaml").read_text())["project_config"]
    result_of(invoke("add", "scorer", "sequence", "--project", project, "--preset", "sequence"))
    result = result_of(invoke("pipeline-init", "screen", "--scorer", "sequence", "--design", "rfd4_proteina", "--directory", campaign))
    config = Path(result["config"])
    document = yaml.safe_load(config.read_text())
    assert document["stages"][1]["source"] == "design"
    assert document["stages"][1]["metric_inputs"] == {}
    scorer = campaign / "launches/sequence/config.yaml"
    change(scorer, lambda value: value["resources"].update(memory_gb=3))
    before = scorer.read_bytes()
    plan = result_of(invoke("pipeline-plan", "screen", "--directory", campaign))
    assert plan["launches"]["sequence"]["resources"]["memory_gb"] == 3
    assert scorer.read_bytes() == before
    assert not list((campaign / "runs").iterdir())
    status = result_of(invoke("pipeline-status", "screen", "--directory", campaign))
    assert status["state"] == "WAITING" and status["attempts"] == []
    refused = invoke("pipeline-run", "screen", "--directory", campaign, input="y\n")
    assert refused.exit_code == 2
    assert "--approve" in json.loads(refused.stderr)["error"]["message"]
    with pytest.raises(ValueError, match="already exists"):
        init_pipeline(campaign, "screen", ["sequence"], design="rfd4_proteina")
    assert config.read_text() == yaml.safe_dump(document, sort_keys=False)


@pytest.mark.parametrize("kind", ["config", "script", "snapshot"])
def test_approval_binds_config_and_script_bytes(campaign, tmp_path, kind):
    configure(campaign, tmp_path, objective=True)
    plan = plan_pipeline(campaign, "screen")
    path = Path(plan["plan_dir"]) / "plan.json"
    scheduler = Scheduler()
    with pytest.raises(ValueError, match="exactly match"):
        submit_pipeline(path, "sha256:wrong", scheduler=scheduler.transport)
    if kind == "config":
        change(campaign / "launches/sequence/config.yaml", lambda value: value["resources"].update(cpus=2))
    elif kind == "script":
        (tmp_path / "objective.py").write_text("raise RuntimeError('changed scientific objective')\n")
    else:
        snapshot = next(source for source in plan["snapshots"] if source.endswith("objective.py"))
        Path(snapshot).write_text("changed archived script\n")
    with pytest.raises(ValueError, match="drift"):
        submit_pipeline(path, plan["digest"], scheduler=scheduler.transport)
    assert not scheduler.jobs and not list((campaign / "runs").iterdir())


@pytest.mark.parametrize("problem", ["alias", "deadline", "gpu", "cycle"])
def test_invalid_pipeline_cannot_request_even_controller_resources(campaign, tmp_path, problem):
    configure(campaign, tmp_path, objective=True)
    if problem == "alias":
        change(pipeline_path(campaign), lambda document: document["stages"][-1].update(metric_inputs={}))
    elif problem == "deadline":
        change(pipeline_path(campaign), lambda document: document.update(deadline_seconds=999999))
    elif problem == "gpu":
        change(campaign / "launches/sequence/config.yaml", lambda document: document["resources"].update(gpus=99))
    else:
        change(pipeline_path(campaign), lambda document: document["stages"][1].update(source="objective"))
    with pytest.raises(ValueError):
        plan_pipeline(campaign, "screen")
    assert not list((campaign / "runs").iterdir())


def test_controller_submission_reconciles_lost_reply_and_never_duplicates(campaign, tmp_path):
    configure(campaign, tmp_path)
    plan = plan_pipeline(campaign, "screen")
    path = Path(plan["plan_dir"]) / "plan.json"
    scheduler = Scheduler()
    def interrupt(argv, job_id):
        saved = json.loads((path.parent / "control/journal.json").read_text())
        assert saved["approved_digest"] == plan["digest"]
        assert saved["attempts"][0]["jobs"][0]["id"] is None
        raise subprocess.TimeoutExpired(argv, 1)
    scheduler.accept_hook = interrupt
    with pytest.raises(control.CampaignError, match="unknown"):
        submit_pipeline(path, plan["digest"], scheduler=scheduler.transport)
    scheduler.accept_hook = None
    result = submit_pipeline(path, plan["digest"], scheduler=scheduler.transport)
    assert result["attempts"][0]["jobs"][0]["id"] == "100"
    assert len(scheduler.args) == 1
    assert "--no-requeue" in scheduler.args[0]
    assert not any(arg.startswith(("--gpus", "--gres")) for arg in scheduler.args[0])
    scheduler.hide = True
    with pytest.raises(ValueError, match="UNKNOWN"):
        submit_pipeline(path, plan["digest"], resume=True, scheduler=scheduler.transport)
    assert len(scheduler.args) == 1


@pytest.mark.parametrize("interrupt_at", ["prepare", "submit"])
def test_interrupted_stage_transition_reuses_exact_execution(campaign, tmp_path, monkeypatch, interrupt_at):
    configure(campaign, tmp_path)
    path, attempt, scheduler, clock = approve(campaign)
    original = getattr(execution, "prepare_launch" if interrupt_at == "prepare" else "submit_launch")
    def interrupt(*args, **kwargs):
        original(*args, **kwargs)
        raise KeyboardInterrupt("controller interrupted after durable publication")
    target = "prepare_launch" if interrupt_at == "prepare" else "submit_launch"
    monkeypatch.setattr(execution, target, interrupt)
    with pytest.raises(KeyboardInterrupt):
        tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    monkeypatch.setattr(execution, target, original)
    result = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert result["stages"][0]["run_id"] == "r0001"
    assert not (campaign / "runs/r0002").exists()
    assert len(scheduler.args) == 2  # pipeline controller plus ordinary stage controller
    tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert len(scheduler.args) == 2


def test_partial_preparation_is_retained_and_never_replaced(campaign, tmp_path, monkeypatch):
    configure(campaign, tmp_path)
    path, attempt, scheduler, clock = approve(campaign)
    import bindocracy.launches.execution as launch_execution
    original = launch_execution.build_plan
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt("before publication")
    monkeypatch.setattr(launch_execution, "build_plan", interrupted)
    with pytest.raises(KeyboardInterrupt):
        tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    monkeypatch.setattr(launch_execution, "build_plan", original)
    result = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert result["state"] == "PREPARATION_FAILED"
    assert "interrupted before publication" in result["error"]
    assert (campaign / "runs/r0001/manifest.json").exists()
    assert not (campaign / "runs/r0002").exists()
    assert len(scheduler.args) == 1


@pytest.mark.parametrize("upstream", ["failed", "partial", "unknown", "uncollected"])
def test_failed_partial_unknown_or_uningested_upstream_stops(campaign, tmp_path, upstream):
    configure(campaign, tmp_path)
    path, attempt, scheduler, clock = approve(campaign)
    first = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    record = read_record(campaign, first["stages"][0]["run_id"])
    if upstream == "unknown":
        for job_id in scheduler.jobs:
            if job_id != "100":
                scheduler.jobs[job_id]["state"] = "UNKNOWN"
    else:
        finish_generation(record, status=upstream if upstream in {"failed", "partial"} else "succeeded",
                          ingest=upstream != "uncollected")
        complete_scheduler(scheduler, record)
    result = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert result["state"] == "BLOCKED"
    assert result["stages"][1]["run_id"] is None
    assert len(scheduler.args) == 2
    tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert len(scheduler.args) == 2


@pytest.mark.parametrize("scope", ["pipeline", "stage"])
def test_deadlines_stop_before_any_downstream_submission(campaign, tmp_path, scope):
    configure(campaign, tmp_path)
    if scope == "stage":
        change(pipeline_path(campaign), lambda document: document["stages"][0].update(deadline_seconds=2))
    path, attempt, scheduler, clock = approve(campaign)
    if scope == "pipeline":
        clock.now += 10000
    else:
        tick(path, attempt, scheduler=scheduler.transport, clock=clock)
        clock.now += 3
    result = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert result["state"] == "DEADLINE"
    assert result["stages"][1]["run_id"] is None
    assert len(scheduler.args) == (1 if scope == "pipeline" else 2)


@pytest.mark.parametrize("existing", [False, True])
def test_cpu_pipeline_reaches_db_with_exact_metric_uuid_and_ranked_csv(campaign, tmp_path, existing):
    configure(campaign, tmp_path, existing=existing, objective=True)
    # A distractor generation has the same sequences but different exact IDs.
    other = prepare_launch(campaign, "rfd4_proteina")
    other_manifest = finish_generation(other)
    path, attempt, scheduler, clock = approve(campaign)
    result = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    for index, stage in enumerate(result["stages"]):
        current = result["stages"][index]
        record = read_record(campaign, current["run_id"])
        manifest = finish_generation(record) if current["name"] == "design" else finish_function(record)
        if current["name"] == "sequence":
            sequence_run_id = manifest.run_id
            sequence_short_id = record["run_id"]
        complete_scheduler(scheduler, record)
        result = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert result["state"] == "COMPLETED"
    objective = result["stages"][-1]
    record = read_record(campaign, objective["run_id"])
    model = yaml.safe_load((Path(record["launch_config"]).parent / "model.yaml").read_text())
    assert model["metric_inputs"]["confidence"] == {
        "run_id": sequence_run_id, "metric": "sequence_net_charge", "replicate": 0,
    }
    assert sequence_run_id != sequence_short_id
    with read_only(campaign / "campaign.duckdb") as connection:
        values = connection.execute(
            "SELECT m.value, upstream.value, d.run_id, m.details FROM metrics m "
            "JOIN metrics upstream ON upstream.design_id=m.design_id AND upstream.run_id=? "
            "AND upstream.name='sequence_net_charge' "
            "JOIN designs d ON d.design_id=m.design_id WHERE m.run_id=?",
            [sequence_run_id, objective["database_run_id"]],
        ).fetchall()
    assert values
    assert all(value == upstream ** 2 and producing != other_manifest.run_id for value, upstream, producing, _ in values)
    assert all(sequence_run_id in str(details) for _, _, _, details in values)
    output = tmp_path / "ranked.csv"
    ranked = pipeline_results(path, "objective", "combine_combined_loss", output=output)
    assert ranked["descending"] is False and not ranked["excluded"]
    assert [row["value"] for row in ranked["rows"]] == sorted(row["value"] for row in ranked["rows"])
    assert all(row["source_run_id"] != other_manifest.run_id for row in ranked["rows"])
    assert "source_run_id" in output.read_text() and "sequence" in output.read_text()
    assert pipeline_status(path, scheduler=scheduler.transport)["state"] == "COMPLETED"


def test_status_reports_preparation_without_waiting_or_overwriting_controller(campaign, tmp_path):
    configure(campaign, tmp_path)
    path, _, scheduler, _ = approve(campaign)
    plan = execution.load_pipeline(path, verify=False)
    with ThreadPoolExecutor(max_workers=1) as pool, control._locked(plan):
        journal = control._read(plan)
        journal["state"] = "RUNNING"
        first_stage = next(iter(journal["stages"]))
        journal["stages"][first_stage]["state"] = "PREPARING"
        control._save(plan, journal)
        for job in scheduler.jobs.values():
            job["state"] = "RUNNING"
        journal_path = path.parent / "control/journal.json"
        before = journal_path.read_bytes()
        report = pool.submit(pipeline_status, path, scheduler=scheduler.transport).result(timeout=2)
        assert report["state"] == "RUNNING"
        assert report["stages"][0]["state"] == "PREPARING"
        assert report["attempts"][-1]["jobs"][0]["state"] == "RUNNING"
        assert journal_path.read_bytes() == before


def test_grouped_status_uses_same_execution_observation_in_pipeline(campaign, tmp_path, monkeypatch):
    configure(campaign, tmp_path)
    path, attempt, scheduler, clock = approve(campaign)
    first = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    record = read_record(campaign, first["stages"][0]["run_id"])
    journal = json.loads((Path(record["plan"]).parent / "control/journal.json").read_text())
    job_ids = {job["id"] for item in journal["attempts"] for job in item["jobs"]}
    for job_id in job_ids:
        scheduler.jobs[job_id]["state"] = "RUNNING"
    snapshot = scheduler.transport.snapshot
    calls = 0

    def changing_snapshot(since):
        nonlocal calls
        calls += 1
        if calls > 1:
            for job_id in job_ids:
                scheduler.jobs[job_id]["state"] = "FAILED"
        return snapshot(since)

    monkeypatch.setattr(scheduler.transport, "snapshot", changing_snapshot)
    report = status_report(campaign, scheduler=scheduler.transport)
    assert report["runs"][0]["state"] == "RUNNING"
    assert report["pipelines"][0]["stages"][0]["execution"]["state"] == "RUNNING"
    failed = status_report(campaign, scheduler=scheduler.transport)
    stage = failed["pipelines"][0]["stages"][0]
    assert f"{stage['tool']}/{stage['config']} FAILED — {stage['run_id']}" in render_status(failed)


def test_explicit_controller_resume_does_not_replace_running_stage(campaign, tmp_path):
    configure(campaign, tmp_path)
    path, attempt, scheduler, clock = approve(campaign)
    first = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    scheduler.jobs["100"]["state"] = "FAILED"
    with pytest.raises(ValueError, match="explicitly"):
        submit_pipeline(path, first["digest"], scheduler=scheduler.transport, clock=clock)
    resumed = submit_pipeline(path, first["digest"], resume=True, scheduler=scheduler.transport, clock=clock)
    result = tick(path, resumed["attempts"][-1]["id"], scheduler=scheduler.transport, clock=clock)
    assert result["stages"][0]["run_id"] == first["stages"][0]["run_id"]
    assert len(scheduler.args) == 3
    with pytest.raises(ValueError, match="current approved"):
        tick(path, attempt, scheduler=scheduler.transport, clock=clock)


def test_prediction_structure_and_metric_bind_to_same_exact_database_run(campaign, tmp_path, scorer_configs):
    configure(campaign, tmp_path, existing=True)
    source = "r0001"
    _, scorer = scorer_configs
    scorer.runtime.container.write_bytes(b"\0" * 32 + b"SIF_MAGIC\0")
    model = tmp_path / "fold.yaml"
    settings = scorer.model_dump(mode="json")
    settings["model"]["use_target_msa"] = False
    model.write_text(yaml.safe_dump(settings))
    add_launch(campaign, "fold", "scorer", config=model)
    add_objective(campaign, tmp_path, structure=True)
    document = yaml.safe_load(pipeline_path(campaign).read_text())
    deadline = document["deadline_seconds"]
    document["stages"] = [
        {"name": "fold", "launch": "fold", "source": "source", "deadline_seconds": deadline},
        {"name": "objective", "launch": "objective", "source": "source", "deadline_seconds": deadline,
         "structures_from": "fold", "metric_inputs": {
             "confidence": {"stage": "fold", "metric": "boltz2_iptm", "replicate": 0}}},
    ]
    pipeline_path(campaign).write_text(yaml.safe_dump(document))
    path, attempt, scheduler, clock = approve(campaign)
    first = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    record = read_record(campaign, first["stages"][0]["run_id"])
    manifest = RunManifest.read(Path(record["result_directory"]) / "run.json")
    design_set = DesignSet.read(manifest.workflow["design_set_manifest"])
    task_dir = manifest.directory / "tasks/0000"
    structures = task_dir / "structures"
    structures.mkdir(parents=True)
    rows = []
    for entry in design_set.entries:
        structure = structures / f"{entry.index}.cif"
        shutil.copyfile(RFD4_FIXTURE / f"{RFD4_EXAMPLE}_0_generated.cif", structure)
        rows.append({"index": entry.index, "condition": "complex", "replicate": 0,
                     "metrics": {"iptm": 0.7}, "seconds": 1.0, "failed": None,
                     "structure": f"structures/{entry.index}.cif"})
    (task_dir / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (task_dir / "status.json").write_text(json.dumps({
        "task_id": 0, "status": "succeeded", "finished_at": "2026-01-01T00:00:00+00:00",
    }))
    finish(record)
    complete_scheduler(scheduler, record)
    second = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    objective = read_record(campaign, second["stages"][1]["run_id"])
    archived = yaml.safe_load((Path(objective["launch_config"]).parent / "model.yaml").read_text())
    assert archived["structures_from"] == manifest.run_id
    assert archived["metric_inputs"]["confidence"]["run_id"] == manifest.run_id
    assert objective["parent_run_id"] == source
    finish_function(objective)
    complete_scheduler(scheduler, objective)
    final = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert final["state"] == "COMPLETED"
    with read_only(campaign / "campaign.duckdb") as connection:
        rows = connection.execute("SELECT details FROM metrics WHERE run_id=?", [final["stages"][1]["database_run_id"]]).fetchall()
    assert rows and all(manifest.run_id in str(row[0]) for row in rows)


def test_persistent_controller_finishes_cpu_pipeline_after_one_approval(campaign, tmp_path):
    from bindocracy.pipelines.worker import run

    configure(campaign, tmp_path, objective=True)
    path, attempt, scheduler, clock = approve(campaign)

    def finish_stage(seconds):
        report = pipeline_status(path, scheduler=scheduler.transport)
        active = next(stage for stage in report["stages"]
                      if stage["run_id"] is not None and stage["state"] != "COMPLETED")
        record = read_record(campaign, active["run_id"])
        if record["stage"] == "design":
            finish_generation(record)
        else:
            finish_function(record)
        complete_scheduler(scheduler, record)
        clock.now += seconds

    assert run(path, attempt, scheduler=scheduler.transport, clock=clock, sleep=finish_stage) == 0
    report = pipeline_status(path, scheduler=scheduler.transport)
    assert report["state"] == "COMPLETED"
    assert len(scheduler.args) == 4
    ids = [stage["database_run_id"] for stage in report["stages"]]
    with read_only(campaign / "campaign.duckdb") as connection:
        rows = connection.execute("SELECT run_id, status, n_produced FROM runs WHERE run_id IN (SELECT unnest(?))", [ids]).fetchall()
    assert {row[0] for row in rows} == set(ids)
    assert all(row[1] == "succeeded" and row[2] > 0 for row in rows)


def test_approved_controller_budget_applies_to_ordinary_stage_controller(campaign, tmp_path):
    configure(campaign, tmp_path)

    def budget(document):
        document["controller"].update(walltime="00:10:00", account="approved-account", partition="approved-cpu")
        document["deadline_seconds"] = 500
        for stage in document["stages"]:
            stage["deadline_seconds"] = 500

    change(pipeline_path(campaign), budget)
    approved = yaml.safe_load(pipeline_path(campaign).read_text())
    original_resources = yaml.safe_load((campaign / "launches" / "rfd4_proteina" / "config.yaml").read_text())["resources"]
    path, attempt, scheduler, clock = approve(campaign)
    result = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    record = read_record(campaign, result["stages"][0]["run_id"])
    frozen_site = yaml.safe_load((campaign / "runs" / record["run_id"] / "inputs" / "site.yaml").read_text())
    approved_controller = Controller.model_validate(approved["controller"])
    assert Controller.model_validate(frozen_site["controller"]) == approved_controller
    assert Controller.model_validate(json.loads(Path(record["plan"]).read_text())["site"]["controller"]) == approved_controller
    assert "--account=approved-account" in scheduler.args[-1]
    assert "--partition=approved-cpu" in scheduler.args[-1]
    assert "--time=00:10:00" in scheduler.args[-1]
    worker = yaml.safe_load(Path(record["launch_config"]).read_text())["resources"]
    assert worker == original_resources

    changed = Controller.model_validate({**approved["controller"], "account": "different-account"})
    digest = json.loads(path.read_text())["digest"]
    with pytest.raises(ValueError, match="different approved request"):
        prepare_launch(campaign, "rfd4_proteina", preparation_key=f"pipeline:{digest}:design",
                       controller_override=changed)


def test_interrupted_reservation_keeps_run_identity_owned(campaign, tmp_path, monkeypatch):
    from bindocracy.launches import execution as launches

    configure(campaign, tmp_path)
    atomic = launches.control._atomic

    def interrupt_after_reservation(path, value):
        atomic(path, value)
        if path.parent.name == "preparations":
            raise KeyboardInterrupt

    monkeypatch.setattr(launches.control, "_atomic", interrupt_after_reservation)
    with pytest.raises(KeyboardInterrupt):
        prepare_launch(campaign, "rfd4_proteina", preparation_key="reserved-stage")
    monkeypatch.setattr(launches.control, "_atomic", atomic)
    unrelated = prepare_launch(campaign, "rfd4_proteina")
    assert unrelated["run_id"] == "r0002"
    with pytest.raises(ValueError, match="interrupted before publication"):
        prepare_launch(campaign, "rfd4_proteina", preparation_key="reserved-stage")


def test_metric_replicate_is_exact_and_never_falls_back(campaign, tmp_path):
    configure(campaign, tmp_path, existing=True, objective=True)
    change(pipeline_path(campaign), lambda document:
           document["stages"][-1]["metric_inputs"]["confidence"].update(replicate=1))
    path, attempt, scheduler, clock = approve(campaign)
    first = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    record = read_record(campaign, first["stages"][0]["run_id"])
    finish_function(record)  # produces replicate zero, never replicate one
    complete_scheduler(scheduler, record)
    result = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert result["state"] == "PREPARATION_FAILED"
    assert result["stages"][-1]["run_id"] is None
    assert len(scheduler.args) == 2


def test_script_drift_after_approval_stops_before_preparation(campaign, tmp_path):
    configure(campaign, tmp_path, objective=True)
    path, attempt, scheduler, clock = approve(campaign)
    (tmp_path / "objective.py").write_text("raise RuntimeError('edited after approval')\n")
    result = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert result["state"] == "BLOCKED" and "drift" in result["error"]
    assert all(stage["run_id"] is None for stage in result["stages"])
    assert len(scheduler.args) == 1


def test_ranked_report_excludes_absent_failed_and_nonfinite_candidates(campaign, tmp_path):
    configure(campaign, tmp_path, existing=True, objective=True)
    path, attempt, scheduler, clock = approve(campaign)
    result = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    for index in range(2):
        record = read_record(campaign, result["stages"][index]["run_id"])
        finish_function(record)
        complete_scheduler(scheduler, record)
        result = tick(path, attempt, scheduler=scheduler.transport, clock=clock)
    assert result["state"] == "COMPLETED"
    baseline = pipeline_results(path, "objective", "combine_combined_loss")
    candidates = [row["design_id"] for row in baseline["rows"]]
    database_run_id = baseline["database_run_id"]
    with locked_connection(campaign / "campaign.duckdb") as connection:
        connection.execute(
            "DELETE FROM metrics WHERE run_id=? AND design_id=? AND name=?",
            [database_run_id, candidates[0], "combine_combined_loss"],
        )
        connection.execute(
            "UPDATE metrics SET status='failed', value=NULL WHERE run_id=? AND design_id=? AND name=?",
            [database_run_id, candidates[1], "combine_combined_loss"],
        )
        connection.execute(
            "UPDATE metrics SET value=? WHERE run_id=? AND design_id=? AND name=?",
            [float("nan"), database_run_id, candidates[2], "combine_combined_loss"],
        )
    report = pipeline_results(path, "objective", "combine_combined_loss", output=tmp_path / "ranked.csv")
    assert len(report["rows"]) == len(candidates) - 3
    assert report["missing_count"] == 1
    assert {row["status"] for row in report["excluded"]} == {"missing", "failed", "nonfinite"}
    assert all(row["source_run_id"] and row["source_run_name"] and row["sequence"] for row in report["excluded"])
    assert all(row["value"] is None for row in report["excluded"])


@pytest.mark.parametrize("invalid", ["monomer-only", "no-structures", "no-hotspots"])
def test_structure_dependencies_reject_unusable_predictions_before_generation(campaign, tmp_path, scorer_configs, invalid):
    configure(campaign, tmp_path)
    _, scorer = scorer_configs
    scorer.runtime.container.write_bytes(b"\0" * 32 + b"SIF_MAGIC\0")
    model = tmp_path / "prediction.yaml"
    settings = scorer.model_dump(mode="json")
    if invalid == "monomer-only":
        settings["readers"].update(complex=False, monomer=True)
    elif invalid == "no-structures":
        settings["save_structures"] = False
    model.write_text(yaml.safe_dump(settings))
    add_launch(campaign, "fold", "scorer", config=model, partition="gpu")
    if invalid == "no-hotspots":
        geometry = tmp_path / "geometry.yaml"
        geometry.write_text(yaml.safe_dump({
            "schema_version": 1, "tool": "function", "name": "epitope", "builtin": "epitope",
            "resources": {"gpus": 0, "cpus": 1, "memory_gb": 1, "walltime": "00:01:00"},
        }))
        add_launch(campaign, "objective", "function", config=geometry, partition="cpu")
        change(campaign / "campaign.yaml", lambda document: document["target"].update(hotspots=[]))
    else:
        add_objective(campaign, tmp_path, structure=True)

    def dependencies(document):
        generator = document["stages"][0]
        document["stages"] = [
            generator,
            {"name": "fold", "launch": "fold", "source": "design", "deadline_seconds": 60},
            {"name": "objective", "launch": "objective", "source": "design", "structures_from": "fold",
             "metric_inputs": {} if invalid == "no-hotspots" else {
                 "confidence": {"stage": "fold", "metric": "boltz2_iptm", "replicate": 0}},
             "deadline_seconds": 60},
        ]

    change(pipeline_path(campaign), dependencies)
    with pytest.raises(ValueError, match="hotspots" if invalid == "no-hotspots" else "complex predictions"):
        plan_pipeline(campaign, "screen")
    assert not list((campaign / "runs").iterdir())


def test_epitope_requires_explicit_structure_dependency_before_generation(campaign, tmp_path):
    configure(campaign, tmp_path)
    model = tmp_path / "epitope.yaml"
    model.write_text(yaml.safe_dump({
        "schema_version": 1, "tool": "function", "name": "epitope", "builtin": "epitope",
        "resources": {"gpus": 0, "cpus": 1, "memory_gb": 1, "walltime": "00:01:00"},
    }))
    add_launch(campaign, "geometry", "function", config=model, partition="cpu")
    change(pipeline_path(campaign), lambda document: document["stages"][1].update(launch="geometry"))
    with pytest.raises(ValueError, match="structures_from"):
        plan_pipeline(campaign, "screen")
    assert not list((campaign / "runs").iterdir())
