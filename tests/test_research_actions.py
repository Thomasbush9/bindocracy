"""Offline gateway contracts: native planning/ingestion, only scheduler transport faked."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import test_pipelines as native
import yaml
from test_campaign_control import Scheduler
from test_launch_execution import change

from bindocracy.agentic.research import actions
from bindocracy.campaign import control
from bindocracy.launches.execution import read_record
from bindocracy.pipelines.execution import tick
from bindocracy.provisioning import compute
from bindocracy.tools import registered_tools

campaign = native.campaign
onboarded = native.onboarded


@pytest.fixture
def research(campaign, onboarded, tmp_path, monkeypatch):
    project, _ = onboarded
    config = {"project": str(project / "bindocracy.yaml"), "campaign": str(campaign),
              "permissions": {"install_tools": True, "allow_build": False, "accepted_licenses": []}}
    work = tmp_path / "research"
    work.mkdir()
    scheduler = Scheduler()
    monkeypatch.setattr(control, "Slurm", lambda **kwargs: scheduler.transport)
    return config, work, scheduler


def prepare(research, command, identifier="1"):
    config, work, _ = research
    return actions.prepare({"id": identifier, "command": command, "rationale": "Review native evidence", "evidence": []}, config, work)


def advance(research, prepared):
    return actions.advance(prepared, research[0], research[1])


@pytest.mark.parametrize("command", [
    [], [""], ["version", None], ["version", "\0"], ["version", "\n"],
    ["bash", "-c", "sbatch"], ["bindocracy", "pipeline-run", "x"],
    ["launch-plan", "x", "--on-compute"], ["pipeline-run", "x", "--resume"],
    ["tools", "install", "boltzgen-local", "--local-build"],
    ["launch-add", "x", "--tool", "function", "--", "--on-compute"],
    ["launch-add", "../elsewhere", "--tool", "function"],
    ["results", "--directory", "/tmp"],
    ["tools", "list", "--project", "/tmp"],
    ["results", "--directory=.", "--directory=.."],
    ["tools", "catalog", "/tmp/recipe.yaml"],
    ["config", "schema", "--help"],
    ["launch-add", "outside", "--tool", "function", "--config", "/tmp/model.yaml"],
    ["pipeline-results", "screen", "--output", "/tmp/export.json"],
])
def test_disguised_commands_and_scope_escape_never_submit(research, command):
    with pytest.raises(ValueError):
        prepare(research, command)
    assert research[2].args == []


@pytest.mark.parametrize("identifier", ["..", ".", "../other", True])
def test_action_identity_cannot_escape_journal(research, identifier):
    with pytest.raises(ValueError):
        prepare(research, ["version"], identifier)
    assert not (research[1].parent / "prepared.json").exists()


def test_all_registered_plugin_schemas_are_available_without_tool_filter(research):
    for index, tool in enumerate(registered_tools()):
        prepared = prepare(research, ["config", "schema", "--tool", tool], str(index))
        observed = advance(research, prepared)
        assert observed["state"] == "completed", observed
        assert observed["result"]["properties"]
    assert research[2].args == []


def test_empty_hotspots_clear_inherited_epitope_without_submission(research):
    config, _, scheduler = research
    root = Path(config["campaign"])
    before = (root / "campaign.yaml").read_bytes()
    assert yaml.safe_load(before)["target"]["hotspots"]
    authored = prepare(research, ["launch-add", "unconstrained", "--tool", "rfd4_proteina",
                                 "--binder-length", "80", "--hotspots", ""])
    result = advance(research, authored)
    assert result["state"] == "completed", result
    launch = yaml.safe_load((root / "launches/unconstrained/config.yaml").read_text())
    assert launch["hotspots"] == []
    checked = advance(research, prepare(research, ["launch-check", "unconstrained"], "2"))
    assert checked["state"] == "completed", checked
    assert checked["result"]["hotspots"] == []
    assert (root / "campaign.yaml").read_bytes() == before
    assert scheduler.args == []


def test_full_custom_scoring_authoring_and_replay(research):
    config, work, scheduler = research
    model = work / "custom.yaml"
    script = work / "objective.py"
    script.write_text("def objective(candidate):\n    return {'unusual_measure': 0.0}\n")
    model.write_text(yaml.safe_dump({
        "schema_version": 1, "name": "unrestricted", "tool": "function",
        "function": {"name": "unrestricted", "script": str(script), "inputs": [],
                     "metrics": {"unusual_measure": {"direction": "min"}}, "args": ["--custom-mode", "17"]},
        "resources": {"gpus": 0, "cpus": 3, "memory_gb": 2, "walltime": "00:03:00"},
    }))
    authored = prepare(research, ["scorer-add", "custom", "--config", str(model)])
    result = advance(research, authored)
    assert result["state"] == "completed", result
    assert advance(research, authored) == result
    materialized = prepare(research, ["score-run", "--scorer", "custom", "--author-only"], "2")
    result = advance(research, materialized)
    assert result["state"] == "completed", result
    launch = yaml.safe_load((Path(config["campaign"]) / "launches/custom/config.yaml").read_text())
    assert launch["settings"]["function"]["args"] == ["--custom-mode", "17"]
    assert "unusual_measure" in launch["settings"]["function"]["metrics"]
    assert launch["resources"]["cpus"] == 3
    assert not scheduler.args


def test_frozen_budget_ignores_model_cost_claims_and_tracks_cpu_workers():
    controller = {"gpus": 0, "cpus": 2, "walltime": "00:10:00"}
    plan = {"pipeline": {"controller": controller, "stages": [
                {"name": "new-plugin", "deadline_seconds": 120},
                {"name": "unknown-candidates", "deadline_seconds": 30}]},
            "launches": {"new-plugin": {"resources": {"gpus": 3, "cpus": 8, "walltime": "00:00:31"}},
                         "unknown-candidates": {"resources": {"gpus": 0, "cpus": 4, "walltime": "00:02:00"}}},
            "stage_workers": {"new-plugin": 2, "unknown-candidates": 3},
            "task_counts": {"new-plugin": 4}}
    costs = actions.pipeline_costs(plan)
    assert costs["gpu_hours"] == pytest.approx(4 * 60 * 3 / 3600)
    assert costs["cpu_hours"] == pytest.approx((3 * 2 * 600 + 4 * 60 * 8 + 3 * 720 * 4) / 3600)
    frozen = {"site": {"controller": controller}, "runs": [
        {"tasks": 7, "resources": {"gpu": 2, "cpus_per_task": 5, "runtime": 9}}]}
    assert actions.launch_costs(frozen) == pytest.approx({"gpu_hours": 2.1, "cpu_hours": 5.25 + 1 / 3})


def test_prepare_repeat_and_plan_tamper_are_fail_closed(research):
    config, work, scheduler = research
    native.configure(Path(config["campaign"]), work)
    prepared = prepare(research, ["pipeline-run", "screen"])
    assert prepare(research, ["pipeline-run", "screen"]) == prepared
    assert prepared["costs"]["gpu_hours"] > 0
    assert not scheduler.args
    with pytest.raises(ValueError, match="another request"):
        prepare(research, ["version"])
    altered = {**prepared, "costs": {"gpu_hours": 0, "cpu_hours": 0}}
    with pytest.raises(ValueError, match="integrity"):
        advance(research, altered)
    change(Path(config["campaign"]) / "launches/rfd4_proteina/config.yaml",
           lambda value: value["settings"]["sampling"].update(seed_base=91))
    result = advance(research, prepared)
    assert result["state"] == "unknown"
    assert not scheduler.args
    assert advance(research, prepared)["state"] == "unknown"
    assert not scheduler.args


def test_pipeline_lost_reply_reconciles_without_resubmission(research):
    config, work, scheduler = research
    native.configure(Path(config["campaign"]), work)
    prepared = prepare(research, ["pipeline-run", "screen"])
    def lost_reply(*args):
        raise subprocess.TimeoutExpired("sbatch", 1)
    scheduler.accept_hook = lost_reply
    assert advance(research, prepared)["state"] == "unknown"
    scheduler.hide = True
    assert advance(research, prepared)["state"] == "unknown"
    scheduler.hide = False
    assert advance(research, prepared)["state"] == "running"
    assert len(scheduler.args) == 1
    assert "--no-requeue" in scheduler.args[0]


def test_interrupted_local_intent_never_starts_new_pipeline(research):
    config, work, scheduler = research
    native.configure(Path(config["campaign"]), work)
    prepared = prepare(research, ["pipeline-run", "screen"])
    control._atomic(work / "actions/1/journal.json", {"state": "unknown", "phase": "intent"})
    assert advance(research, prepared)["state"] == "unknown"
    assert not scheduler.args


def test_native_ingestion_then_selection_scoring_is_end_to_end(research):
    config, work, scheduler = research
    root = Path(config["campaign"])
    native.configure(root, work)
    prepared = prepare(research, ["pipeline-run", "screen"])
    assert advance(research, prepared)["state"] == "running"
    path = Path(prepared["plan"])
    journal = json.loads((path.parent / "control/journal.json").read_text())
    attempt = journal["attempts"][0]["id"]
    state = tick(path, attempt, scheduler=scheduler.transport)
    generator = read_record(root, state["stages"][0]["run_id"])
    native.finish_generation(generator, ingest=False)
    # Files alone cannot satisfy downstream completion or database evidence.
    observed = advance(research, prepared)
    assert observed["state"] != "completed"
    from bindocracy.runs.steps import ingest_step
    output = Path(generator["result_directory"])
    ingest_step(generator["database"], output / "collected.json", output / "ingested.json", output / "logs/ingest.log")
    native.complete_scheduler(scheduler, generator)
    state = tick(path, attempt, scheduler=scheduler.transport)
    scorer = read_record(root, state["stages"][1]["run_id"])
    native.finish_function(scorer)
    native.complete_scheduler(scheduler, scorer)
    assert tick(path, attempt, scheduler=scheduler.transport)["state"] == "COMPLETED"
    done = advance(research, prepared)
    assert done["state"] == "completed", done
    assert all(stage["database_run_id"] for stage in done["result"]["stages"])
    inspected = advance(research, prepare(research, ["pipeline-results", "screen", "--stage", "sequence",
        "--metric", "sequence_net_charge", "--ascending"], "2"))
    assert inspected["state"] == "completed", inspected
    assert all(row["metric"] == "sequence_net_charge" and row["evaluator"] for row in inspected["result"]["measurements"])
    selected = advance(research, prepare(research, ["results-select", "shortlist", "--source-run", generator["run_id"],
        "--sequences-only", "--review-only"], "3"))
    assert selected["state"] == "completed", selected
    frozen = advance(research, prepare(research, ["selection-freeze", "shortlist", "--approve", selected["result"]["digest"]], "4"))
    assert frozen["state"] == "completed", frozen
    selection_score = prepare(research, ["score-run", "--scorer", "sequence", "--selection", "shortlist"], "5")
    assert selection_score["kind"] == "launch" and selection_score["costs"]["cpu_hours"] > 0
    assert advance(research, selection_score)["state"] == "running"
    record = read_record(root, selection_score["run_id"])
    native.finish_function(record)
    native.complete_scheduler(scheduler, record)
    assert advance(research, selection_score)["state"] == "completed"


@pytest.mark.parametrize("state", ["FAILED", "TIMEOUT", "CANCELLED", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED"])
def test_stopped_controller_is_terminal_without_automatic_retry(research, state):
    config, work, scheduler = research
    native.configure(Path(config["campaign"]), work)
    prepared = prepare(research, ["pipeline-run", "screen"])
    assert advance(research, prepared)["state"] == "running"
    next(iter(scheduler.jobs.values()))["state"] = state
    assert advance(research, prepared)["state"] == "failed"
    assert advance(research, prepared)["state"] == "failed"
    assert len(scheduler.args) == 1


def test_native_pipeline_authoring_preserves_repeated_scientific_choices(research):
    config, work, scheduler = research
    native.configure(Path(config["campaign"]), work)
    prepared = prepare(research, ["pipeline-init", "alternate", "--design", "rfd4_proteina",
        "--scorer", "sequence"])
    result = advance(research, prepared)
    assert result["state"] == "completed", result
    frozen = prepare(research, ["pipeline-run", "alternate"], "2")
    assert frozen["costs"]["cpu_hours"] > 0 and frozen["costs"]["gpu_hours"] > 0
    assert scheduler.args == []


def test_source_build_reserves_native_cpu_allocation_without_building(research):
    config, _, scheduler = research
    config["permissions"].update(allow_build=True, accepted_licenses=["boltzgen-source"])
    prepared = prepare(research, ["tools", "install", "boltzgen-source", "--allow-build",
        "--build-cpus", "3", "--build-walltime", "00:20:00"])
    assert prepared["costs"] == {"gpu_hours": 0, "cpu_hours": 1.0}
    assert not Path(prepared["native"]["directory"]).exists()
    assert scheduler.args == []


def test_install_and_license_permissions_precede_allocation(research):
    config, _, scheduler = research
    config["permissions"]["install_tools"] = False
    with pytest.raises(ValueError, match="install_tools"):
        prepare(research, ["tools", "link", "boltzgen-local"])
    config["permissions"]["install_tools"] = True
    with pytest.raises(ValueError, match="cannot accept"):
        prepare(research, ["tools", "link", "boltzgen-local", "--accept-license"], "2")
    recipe = actions._registered_recipe("boltzgen-source")
    config["permissions"]["accepted_licenses"] = [recipe.id]
    with pytest.raises(ValueError, match="allow_build"):
        prepare(research, ["tools", "install", recipe.id, "--allow-build"], "3")
    assert scheduler.args == []


def install_prepared(research, identifier="1"):
    _, work, _ = research
    image = work / "boltzgen.sif"
    image.write_bytes(b"\0" * 32 + b"SIF_MAGIC\0")
    return prepare(research, ["tools", "install", "boltzgen-local", "--asset", f"image={image}",
        "--root", str(work / "library"), "--replace-registration", "--build-cpus", "2", "--build-walltime", "00:03:00"], identifier)


def test_install_worker_receipt_and_project_seal_update(research, monkeypatch):
    config, _, scheduler = research
    prepared = install_prepared(research)
    assert prepared["costs"] == {"gpu_hours": 0, "cpu_hours": 0.1}
    running = advance(research, prepared)
    assert running["state"] == "running", running
    job_id = running["result"]["job_id"]
    monkeypatch.setenv("SLURM_JOB_ID", job_id)
    request = Path(prepared["native"]["directory"]) / "request.json"
    # Local-only recipe exercises native verification/registration, never builds/downloads.
    assert compute._durable_worker(request, prepared["native"]["digest"]) == 0
    scheduler.jobs[job_id]["state"] = "COMPLETED"
    done = advance(research, prepared)
    assert done["state"] == "completed", done
    assert done["input_updates"][0]["path"] == config["project"]
    assert done["input_updates"][0]["before_sha256"] != done["input_updates"][0]["after_sha256"]
    assert advance(research, prepared) == done
    assert len(scheduler.args) == 1


@pytest.mark.parametrize("state", ["FAILED", "TIMEOUT", "CANCELLED", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED"])
def test_install_terminal_failure_never_reexecutes(research, state):
    prepared = install_prepared(research)
    running = advance(research, prepared)
    research[2].jobs[running["result"]["job_id"]]["state"] = state
    assert advance(research, prepared)["state"] == "failed"
    assert advance(research, prepared)["state"] == "failed"
    assert len(research[2].args) == 1


def test_install_ambiguous_submit_and_missing_receipt_are_not_success(research):
    prepared = install_prepared(research)
    scheduler = research[2]
    def lost_reply(*args):
        raise subprocess.TimeoutExpired("sbatch", 1)
    scheduler.accept_hook = lost_reply
    scheduler.hide = True
    assert advance(research, prepared)["state"] == "unknown"
    assert advance(research, prepared)["state"] == "unknown"
    scheduler.hide = False
    observed = advance(research, prepared)
    assert observed["state"] == "running"
    scheduler.jobs[observed["result"]["job_id"]]["state"] = "COMPLETED"
    assert advance(research, prepared)["state"] == "unknown"
    assert len(scheduler.args) == 1


def test_link_requires_no_allocation_and_preserves_audited_registration(research):
    config, work, scheduler = research
    image = work / "linked.sif"
    image.write_bytes(b"\0" * 32 + b"SIF_MAGIC\0")
    prepared = prepare(research, ["tools", "link", "boltzgen-local", "--asset", f"image={image}",
        "--root", str(work / "links"), "--replace-registration"])
    result = advance(research, prepared)
    assert result["state"] == "completed", result
    assert result["input_updates"][0]["path"] == config["project"]
    assert advance(research, prepared) == result
    assert scheduler.args == []


def test_explicit_shared_provisioning_paths_keep_native_permission_boundary(research, tmp_path):
    config, _, scheduler = research
    shared = tmp_path / "external shared assets"
    shared.mkdir()
    image = shared / "boltzgen.sif"
    image.write_bytes(b"\0" * 32 + b"SIF_MAGIC\0")
    command = ["tools", "link", "boltzgen-local", "--directory", str(shared),
               "--root", str(shared / "registry"), "--replace-registration"]
    config["permissions"]["install_tools"] = False
    with pytest.raises(actions.PreflightRejected, match="install_tools"):
        prepare(research, command)
    assert not (shared / "registry").exists()
    config["permissions"]["install_tools"] = True
    prepared = prepare(research, command, "2")
    result = advance(research, prepared)
    assert result["state"] == "completed", result
    project = yaml.safe_load(Path(config["project"]).read_text())
    assert Path(project["tools"]["boltzgen"]["runtime"]["container"]) == image
    assert scheduler.args == []


def test_target_msa_uses_durable_native_registration(research, tmp_path, monkeypatch):
    from test_msa_durable import Scheduler as MsaScheduler
    from test_onboarding_cli import invoke, result_of
    from test_target_msa import msa_environment
    config, work, _ = research
    (tmp_path / "msa").mkdir()
    target, msa, _, _, normal = msa_environment(tmp_path / "msa", monkeypatch)
    change(Path(config["project"]), lambda value: value.update(msa=msa.model_dump(mode="json")))
    result_of(invoke("target-add", "msa-query", "--project", config["project"],
                    "--directory", target.sequence_fasta.parent, "--fasta", target.sequence_fasta,
                    "--chain", "A", "--non-interactive"))
    scheduler = MsaScheduler(normal)
    # MSA owns its separate transport; undo the launch scheduler factory seam.
    monkeypatch.setattr(control, "Slurm", research[2].transport.__class__)
    monkeypatch.setattr("bindocracy.runs.msa.subprocess.run", scheduler)
    prepared = prepare(research, ["target-msa", "msa-query", "--output", str(work / "query.a3m"),
        "--cpus", "2", "--walltime", "00:03:00"])
    assert prepared["costs"] == {"gpu_hours": 0.05, "cpu_hours": 0.1}
    assert scheduler.submissions == 0
    assert advance(research, prepared)["state"] == "running"
    assert advance(research, prepared)["state"] == "running"
    scheduler.state = "COMPLETED"
    completed = advance(research, prepared)
    assert completed["state"] == "completed", completed
    assert completed["result"]["registered"]
    assert (work / "query.a3m").read_text().startswith(">query\n")
    assert advance(research, prepared) == completed
    assert scheduler.submissions == 1


def test_install_recovers_preintent_request_but_never_replays_intent(research):
    prepared = install_prepared(research)
    native_plan = prepared["native"]
    request = Path(native_plan["directory"]) / "request.json"
    request.parent.mkdir(parents=True)
    compute._publish(request, (json.dumps(native_plan, indent=2) + "\n").encode())
    assert advance(research, prepared)["state"] == "running"
    # Loss of both job observations does not authorize another installation.
    research[2].jobs.clear()
    assert advance(research, prepared)["state"] == "unknown"
    assert advance(research, prepared)["state"] == "unknown"
    assert len(research[2].args) == 1


def test_install_ambiguous_duplicate_identity_never_claims_completion(research):
    prepared = install_prepared(research)
    outcome = advance(research, prepared)
    scheduler = research[2]
    original = scheduler.jobs[outcome["result"]["job_id"]]
    scheduler.jobs["999"] = {**original, "id": "999"}
    assert advance(research, prepared)["state"] == "unknown"
    assert len(scheduler.args) == 1


def test_rejected_preflight_is_distinct_from_reserved_identity_corruption(research):
    with pytest.raises(actions.PreflightRejected):
        prepare(research, ["pipeline-run", "not-authored"])
    prepared = prepare(research, ["version"], "2")
    with pytest.raises(ValueError) as error:
        prepare(research, ["tools", "list"], "2")
    assert not isinstance(error.value, actions.PreflightRejected)
    assert advance(research, prepared)["state"] == "completed"


def test_scheduler_requeue_cannot_escape_reservation():
    scheduler = Scheduler()
    with pytest.raises(control.CampaignError, match="requeue"):
        scheduler.transport.submit(["--requeue"])
    assert scheduler.args == []
