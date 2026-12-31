"""Target-scoped authoring through frozen execution, submission and real CPU scoring."""

import csv
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import test_onboarding_cli as onboarding
import yaml
from conftest import RFD4_BINDER, RFD4_EXAMPLE, RFD4_FIXTURE, write_rfd4_task
from test_campaign_control import Scheduler
from test_onboarding_cli import invoke, result_of
from typer.testing import CliRunner

from bindocracy.campaign.plan import load_plan
from bindocracy.cli import app
from bindocracy.launches import cli as launch_cli
from bindocracy.launches.authoring import add_launch, effective_target, load_campaign, load_launch
from bindocracy.launches.execution import (
    AdmissionUnavailable,
    check_launch,
    prepare_launch,
    submit_launch,
)
from bindocracy.launches.status import render_status, status_report
from bindocracy.runs.designset import DesignSet
from bindocracy.runs.manifest import RunManifest
from bindocracy.runs.selection import read_only
from bindocracy.runs.steps import collect_step, generate_step, ingest_step

onboarded = onboarding.onboarded


@pytest.fixture
def campaign(onboarded, tmp_path):
    project, _ = onboarded
    root = tmp_path / "target-screen"
    result_of(invoke("new-campaign", root, "--project", project, "--target", "target",
                     "--tools", "rfd4_proteina", "--binder-length", str(len(RFD4_BINDER))))
    return root


def change(path, update):
    value = yaml.safe_load(path.read_text())
    update(value)
    path.write_text(yaml.safe_dump(value, sort_keys=False))


def test_target_hotspots_regenerate_native_inputs_and_reruns_preserve_snapshots(campaign):
    change(campaign / "campaign.yaml", lambda document: document["target"].update(hotspots=[4]))
    config = campaign / "launches/rfd4_proteina/config.yaml"
    change(config, lambda launch: launch.update(binder_length=96))
    change(config, lambda launch: launch["settings"]["sampling"].update(
        jobs=2, designs_per_job=2, batch_size=1,
    ))
    checked = check_launch(campaign, "rfd4_proteina")
    assert checked["tasks"] == 2 and checked["requested_per_task"] == 2
    assert not list((campaign / "runs").iterdir())
    first = prepare_launch(campaign, "rfd4_proteina")
    inputs = Path(first["launch_config"]).parent
    general = yaml.safe_load((inputs / "general.yaml").read_text())
    model = yaml.safe_load((inputs / "model.yaml").read_text())
    native = next(iter(yaml.safe_load(Path(model["spec"]["template"]).read_text()).values()))
    assert general["target"]["hotspots"] == ["A4"]
    assert native["conditions"]["C_HOT"][True] == [{"select": "sel('A/*/[4]')"}]
    assert native["contig"].endswith("BINDER:96")
    old_files = {path: path.read_bytes() for path in inputs.parent.rglob("*") if path.is_file()}
    change(config, lambda launch: launch["settings"]["sampling"].update(seed_base=73))
    second = prepare_launch(campaign, "rfd4_proteina")
    assert first["run_id"] == "r0001" and second["run_id"] == "r0002"
    assert second["result_directory"] != first["result_directory"]
    assert all(path.read_bytes() == content for path, content in old_files.items())
    next_model = yaml.safe_load((Path(second["launch_config"]).parent / "model.yaml").read_text())
    assert next_model["sampling"]["seed_base"] == 73
    assert load_plan(second["plan"])["launch"]["config"] == "rfd4_proteina"


@pytest.mark.parametrize("hotspots,expected", [
    (None, ("A3",)), ([4, " a05 "], ("A4", "A5")), ([], ()),
])
def test_per_launch_epitope_inherits_or_overrides_without_mutating_campaign(campaign, hotspots, expected):
    config = campaign / "launches/rfd4_proteina/config.yaml"
    change(config, lambda launch: launch.update(hotspots=hotspots))
    document, _ = load_campaign(campaign)
    before = document.model_dump()
    target = effective_target(document, load_launch(campaign, "rfd4_proteina"))
    assert target.hotspots == expected
    assert target.structure_cif == document.target.structure_cif
    assert document.model_dump() == before
    checked = check_launch(campaign, "rfd4_proteina")
    assert checked["hotspots"] == list(expected)
    record = prepare_launch(campaign, "rfd4_proteina")
    manifest = RunManifest.read(Path(record["result_directory"]) / "run.json")
    assert manifest.config.general_config_json["target"]["hotspots"] == list(expected)
    assert record["effective_target"]["hotspots"] == list(expected)


@pytest.mark.parametrize("hotspots", [[True], [0], [-1], ["B4"], ["A-4"], "A4"])
def test_invalid_launch_epitope_never_publishes_run(campaign, hotspots):
    change(campaign / "launches/rfd4_proteina/config.yaml", lambda launch: launch.update(hotspots=hotspots))
    with pytest.raises(ValueError):
        prepare_launch(campaign, "rfd4_proteina")
    assert not list((campaign / "runs").iterdir())


def test_launch_add_hotspots_regenerates_native_inputs_and_preserves_base(campaign):
    before = (campaign / "campaign.yaml").read_bytes()
    result_of(invoke("launch-add", "other-site", "--tool", "rfd4_proteina", "--directory", campaign,
                     "--binder-length", len(RFD4_BINDER), "--hotspots", "a04"))
    record = prepare_launch(campaign, "other-site")
    model = yaml.safe_load((Path(record["launch_config"]).parent / "model.yaml").read_text())
    native = next(iter(yaml.safe_load(Path(model["spec"]["template"]).read_text()).values()))
    assert native["conditions"]["C_HOT"][True] == [{"select": "sel('A/*/[4]')"}]
    assert (campaign / "campaign.yaml").read_bytes() == before
    assert load_launch(campaign, "rfd4_proteina").hotspots is None
    assert load_launch(campaign, "other-site").hotspots == ("A4",)


def test_empty_campaign_inherits_later_project_tool_link(onboarded, tmp_path):
    project, _ = onboarded
    project_path = project / "bindocracy.yaml"
    document = yaml.safe_load(project_path.read_text())
    runtime = document["tools"].pop("rfd4_proteina")
    project_path.write_text(yaml.safe_dump(document))
    root = tmp_path / "initially-empty"
    result_of(invoke("new-campaign", root, "--project", project, "--target", "target"))
    change(project_path, lambda value: value["tools"].update(rfd4_proteina=runtime))
    add_launch(root, "newly-linked", "rfd4_proteina", binder_length=len(RFD4_BINDER))
    config = root / "launches/newly-linked/config.yaml"
    change(config, lambda value: value["settings"].pop("runtime"))
    assert load_launch(root, "newly-linked").settings["runtime"] == runtime["runtime"]
    assert check_launch(root, "newly-linked")["status"] == "ready"
    change(root / "campaign.yaml", lambda value: value["tools"].update(
        rfd4_proteina={"sampling": {"seed_base": 43}},
    ))
    change(config, lambda value: value["settings"]["sampling"].update(seed_base=71))
    assert load_launch(root, "newly-linked").settings["sampling"]["seed_base"] == 71
    change(config, lambda value: value["settings"]["sampling"].pop("seed_base"))
    assert load_launch(root, "newly-linked").settings["sampling"]["seed_base"] == 43


@pytest.mark.parametrize("hotspot", [True, 0, -1])
def test_invalid_numeric_hotspots_create_no_run(campaign, hotspot):
    change(campaign / "campaign.yaml", lambda document: document["target"].update(hotspots=[hotspot]))
    with pytest.raises(ValueError):
        prepare_launch(campaign, "rfd4_proteina")
    assert not list((campaign / "runs").iterdir())


@pytest.mark.parametrize("change_kind", ["epitope", "source", "name"])
def test_prepared_campaign_cannot_change_its_scientific_identity(campaign, change_kind):
    prepare_launch(campaign, "rfd4_proteina")
    path = campaign / "campaign.yaml"
    if change_kind == "epitope":
        change(path, lambda document: document["target"].update(hotspots=["A4"]))
    elif change_kind == "name":
        change(path, lambda document: document.update(name="different-objective"))
    else:
        source = Path(yaml.safe_load(path.read_text())["target"]["sequence_fasta"])
        source.write_text(">changed\nACDEFA\n")
    with pytest.raises(ValueError, match="Create a new campaign"):
        prepare_launch(campaign, "rfd4_proteina")
    assert not (campaign / "runs/r0002").exists()


def test_invalid_sampling_does_not_create_or_submit_a_run(campaign, monkeypatch):
    change(campaign / "launches/rfd4_proteina/config.yaml",
           lambda launch: launch["settings"]["sampling"].update(jobs=0))
    monkeypatch.setattr(launch_cli, "can_prompt", lambda: True)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    def forbidden(*args, **kwargs):
        pytest.fail("Invalid authoring must not request a Slurm allocation")
    monkeypatch.setattr(launch_cli.subprocess, "run", forbidden)
    result = CliRunner().invoke(app, ["launch-run", "rfd4_proteina", "--directory", str(campaign)])
    assert result.exit_code == 2 and "Planning failed" not in result.output
    assert not list((campaign / "runs").iterdir())


def test_worker_resources_are_per_launch_and_do_not_change_controller(campaign):
    add_launch(campaign, "small", "rfd4_proteina", binder_length=80,
               resource_override={"gpus": 1, "cpus": 4, "memory_gb": 16, "walltime": "00:10:00"},
               account="worker-lab", partition="worker-gpu")
    prepared = prepare_launch(campaign, "small")
    plan = load_plan(prepared["plan"])
    resources = plan["runs"][0]["resources"]
    assert resources["gpu"] == 1 and resources["cpus_per_task"] == 4
    assert resources["mem_mb"] == 16384 and resources["runtime"] == 10
    assert resources["slurm_account"] == "worker-lab"
    assert resources["slurm_partition"] == "worker-gpu"
    assert plan["site"]["controller"]["account"] == "controller-account"
    assert plan["site"]["controller"]["partition"] == "cpu"


def test_admission_counts_active_and_unknown_runs_and_submission_is_idempotent(campaign):
    change(campaign / "campaign.yaml", lambda document: document["site"].update(
        max_workers=1, max_total_gpus=1,
    ))
    first = prepare_launch(campaign, "rfd4_proteina")
    second = prepare_launch(campaign, "rfd4_proteina")
    scheduler = Scheduler()
    with pytest.raises(ValueError, match="exactly match"):
        submit_launch(campaign, first["run_id"], "sha256:wrong", scheduler=scheduler.transport)
    assert not scheduler.jobs
    submit_launch(campaign, first["run_id"], first["digest"], scheduler=scheduler.transport)
    before = len(scheduler.args)
    submit_launch(campaign, first["run_id"], first["digest"], scheduler=scheduler.transport)
    assert len(scheduler.args) == before
    for state in ("PENDING", "UNKNOWN"):
        for job in scheduler.jobs.values():
            job["state"] = state
        with pytest.raises(AdmissionUnavailable, match="remains WAITING"):
            submit_launch(campaign, second["run_id"], second["digest"], scheduler=scheduler.transport)
        assert len(scheduler.args) == before
    for job in scheduler.jobs.values():
        job["state"] = "COMPLETED"
    submit_launch(campaign, second["run_id"], second["digest"], scheduler=scheduler.transport)
    assert len(scheduler.args) == before + 1


def finish_saved_generation(record):
    """Ingest real saved adapter fixtures; this deliberately does not run RFD4."""
    output = Path(record["result_directory"])
    target = yaml.safe_load(Path(record["campaign_config"]).read_text())["target"]["name"]
    table = (RFD4_FIXTURE / "per_example_metrics.csv").read_text().replace(RFD4_EXAMPLE, target)
    produced = len(list(csv.DictReader(table.splitlines())))
    write_rfd4_task(output, 0, table=table, status={
        "task_id": 0, "status": "succeeded", "n_attempted": produced, "n_produced": produced,
        "started_at": "2026-08-28T11:00:00+00:00", "finished_at": "2026-08-28T12:00:00+00:00",
        "exit_code": 0,
    })
    collect_step(output / "run.json", output / "collected.json", output / "logs/collect.log")
    ingest_step(record["database"], output / "collected.json",
                output / "ingested.json", output / "logs/ingest.log")
    (output / "generation.done").touch()
    return RunManifest.read(output / "run.json")


def add_sequence_scorer(campaign, tmp_path):
    imported = tmp_path / "sequence.yaml"
    imported.write_text(yaml.safe_dump({
        "schema_version": 1, "tool": "function", "name": "sequence-properties", "builtin": "sequence",
        "resources": {"gpus": 0, "cpus": 1, "memory_gb": 1, "walltime": "00:01:00"},
    }))
    add_launch(campaign, "sequence", "function", config=imported, partition="cpu")


@pytest.mark.parametrize("named_preset", [False, True])
def test_scoring_freezes_only_source_candidates_and_runs_real_cpu_metrics(campaign, tmp_path, named_preset):
    change(campaign / "launches/rfd4_proteina/config.yaml",
           lambda launch: launch["settings"]["sampling"].update(designs_per_job=4, batch_size=2))
    first = prepare_launch(campaign, "rfd4_proteina")
    source = finish_saved_generation(first)
    second = prepare_launch(campaign, "rfd4_proteina")
    other = finish_saved_generation(second)
    if named_preset:
        project = yaml.safe_load((campaign / "campaign.yaml").read_text())["project_config"]
        result_of(invoke("add", "scorer", "sequence", "--project", project, "--preset", "sequence"))
        scored = result_of(invoke("score-run", first["run_id"], "--scorer", "sequence",
                                 "--directory", campaign, "--plan-only"))
    else:
        add_sequence_scorer(campaign, tmp_path)
        scored = prepare_launch(campaign, "sequence", source_run=first["run_id"])
    assert scored["stage"] == "score" and scored["parent_run_id"] == first["run_id"]
    plan = load_plan(scored["plan"])
    assert plan["runs"][0]["resources"]["gpu"] == 0
    model = yaml.safe_load((Path(scored["launch_config"]).parent / "model.yaml").read_text())
    selection = DesignSet.read(model["design_set"])
    with read_only(campaign / "campaign.duckdb") as connection:
        source_ids = {row[0] for row in connection.execute(
            "SELECT design_id FROM designs WHERE run_id = ?", [source.run_id],
        ).fetchall()}
        other_ids = {row[0] for row in connection.execute(
            "SELECT design_id FROM designs WHERE run_id = ?", [other.run_id],
        ).fetchall()}
    assert source_ids and other_ids and source_ids.isdisjoint(other_ids)
    assert {entry.design_id for entry in selection.entries} == source_ids
    output = Path(scored["result_directory"])
    assert generate_step(output / "run.json", 0, output / "logs/generate.log",
                         output / "tasks/0000/status.json") == 0
    collect_step(output / "run.json", output / "collected.json", output / "logs/collect.log")
    ingest_step(scored["database"], output / "collected.json",
                output / "ingested.json", output / "logs/ingest.log")
    evaluated = RunManifest.read(output / "run.json")
    with read_only(campaign / "campaign.duckdb") as connection:
        rows = connection.execute(
            "SELECT design_id, name, status FROM metrics WHERE run_id = ?", [evaluated.run_id],
        ).fetchall()
    assert {row[0] for row in rows} == source_ids
    assert "sequence_net_charge" in {row[1] for row in rows}
    assert all(row[2] == "ok" for row in rows)
    assert load_plan(scored["plan"])["launch"]["parent_run_id"] == first["run_id"]


def test_hotspot_variants_share_database_and_scoring_preserves_original_context(campaign, tmp_path):
    config = campaign / "launches/rfd4_proteina/config.yaml"
    change(config, lambda launch: launch["settings"]["sampling"].update(designs_per_job=4, batch_size=2))
    change(config, lambda launch: launch.update(hotspots=[4]))
    first = prepare_launch(campaign, "rfd4_proteina")
    source = finish_saved_generation(first)
    first_bytes = (source.directory / "run.json").read_bytes()
    change(config, lambda launch: launch.update(hotspots=[3]))
    second = prepare_launch(campaign, "rfd4_proteina")
    other = finish_saved_generation(second)
    assert source.target == other.target
    assert source.general_config_id != other.general_config_id
    add_sequence_scorer(campaign, tmp_path)
    change(campaign / "launches/sequence/config.yaml", lambda launch: launch.update(hotspots=[2]))
    change(campaign / "campaign.yaml", lambda document: document["target"].update(hotspots=[5]))
    checked = check_launch(campaign, "sequence", source_run=first["run_id"])
    assert checked["hotspots"] == ["A4"]
    scored = prepare_launch(campaign, "sequence", source_run=first["run_id"])
    archived = RunManifest.read(Path(scored["result_directory"]) / "run.json")
    assert archived.config.general_config_json["target"] == source.config.general_config_json["target"]
    assert scored["effective_target"]["hotspots"] == ["A4"]
    report = status_report(campaign, scheduler=Scheduler().transport)
    assert {row["run_id"]: row["hotspots"] for row in report["runs"]} == {
        first["run_id"]: ["A4"], second["run_id"]: ["A3"], scored["run_id"]: ["A4"],
    }
    assert "r0001 hotspots: A4" in render_status(report)
    assert (source.directory / "run.json").read_bytes() == first_bytes
    with read_only(campaign / "campaign.duckdb") as connection:
        targets = connection.execute("SELECT value FROM _meta WHERE key = 'target_sha256'").fetchall()
        assert targets == [(source.target.sequence_sha256,)]
        run_ids = {row[0] for row in connection.execute("SELECT run_id FROM runs").fetchall()}
        assert {source.run_id, other.run_id} <= run_ids
    with pytest.raises(ValueError, match="Create a new campaign"):
        prepare_launch(campaign, "rfd4_proteina")


@pytest.mark.parametrize("entrypoint", ["check", "prepare", "pipeline"])
def test_scoring_refuses_mutated_source_fasta_before_downstream_work(campaign, tmp_path, entrypoint):
    from bindocracy.config.preflight import read_single_fasta
    from bindocracy.pipelines.planning import init_pipeline, plan_pipeline

    first = prepare_launch(campaign, "rfd4_proteina")
    source = finish_saved_generation(first)
    add_sequence_scorer(campaign, tmp_path)
    if entrypoint == "pipeline":
        init_pipeline(campaign, "review", ["sequence"], source_run=first["run_id"])
    fasta = Path(source.config.general_config_json["target"]["sequence_fasta"])
    sequence = read_single_fasta(fasta)
    replacement = "A" if sequence[-1] != "A" else "G"
    fasta.write_text(f">changed\n{sequence[:-1]}{replacement}\n")
    with pytest.raises(ValueError, match="target sequence|inputs no longer match"):
        if entrypoint == "check":
            check_launch(campaign, "sequence", source_run=first["run_id"])
        elif entrypoint == "prepare":
            prepare_launch(campaign, "sequence", source_run=first["run_id"])
        else:
            plan_pipeline(campaign, "review")
    assert not (campaign / "runs/r0002").exists()


def test_scoring_refuses_unfinished_source_without_publishing_execution(campaign, tmp_path):
    first = prepare_launch(campaign, "rfd4_proteina")
    add_sequence_scorer(campaign, tmp_path)
    with pytest.raises(ValueError, match="not finished collection/ingestion"):
        prepare_launch(campaign, "sequence", source_run=first["run_id"])
    assert not (campaign / "runs/r0002").exists()


@pytest.mark.parametrize("answer,submitted", [("\n", False), ("y\n", True)])
def test_interactive_launch_reviews_exact_plan_before_approval(campaign, monkeypatch, answer, submitted):
    monkeypatch.setattr(launch_cli, "can_prompt", lambda: True)
    monkeypatch.setattr(launch_cli, "_prepare_on_compute", lambda directory, name, source_run, selection_name=None:
                        prepare_launch(directory, name, source_run=source_run, selection_name=selection_name))
    calls = []
    def submit(directory, run_id, approve):
        plan = load_plan(directory / "runs" / run_id / "plan/plan.json")
        assert approve == plan["digest"]
        calls.append(run_id)
        return {"run_id": run_id, "state": "active"}
    monkeypatch.setattr(launch_cli, "submit_launch", submit)
    result = CliRunner().invoke(app, ["launch-run", "rfd4_proteina", "--directory", str(campaign)], input=answer)
    assert result.exit_code == 0, result.output
    assert result.output.index("GPU ceiling") < result.output.index("Submit this run?")
    assert calls == (["r0001"] if submitted else [])
    assert "Not submitted" in result.output if not submitted else "active" in result.output


def test_json_expert_launch_never_prompts_or_prepares(campaign):
    result = invoke("launch-run", "rfd4_proteina", "--directory", campaign, input="y\n")
    assert result.exit_code == 2
    assert "launch-plan" in json.loads(result.stderr)["error"]["message"]
    assert not list((campaign / "runs").iterdir())


def test_compute_planning_inherits_only_cpu_settings(campaign, monkeypatch):
    prepared = prepare_launch(campaign, "rfd4_proteina")
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setenv("SRUN_QOS", "gpu-only")
    calls = []
    def run(argv, **kwargs):
        calls.append((argv, kwargs))
        return SimpleNamespace(returncode=0, stdout=json.dumps({"ok": True, "result": prepared}), stderr="")
    monkeypatch.setattr(launch_cli.subprocess, "run", run)
    result = launch_cli._prepare_on_compute(campaign, "rfd4_proteina", None)
    assert result["run_id"] == "r0001"
    argv, kwargs = calls[0]
    assert "--account=controller-account" in argv and "--partition=cpu" in argv
    assert not any("gpu-qos" in arg for arg in argv)
    assert "SRUN_QOS" not in kwargs["env"]
    assert kwargs["stdin"] == subprocess.DEVNULL
    assert argv[-2:] == ["--directory", str(campaign)]


def test_compute_validation_failure_is_not_misreported_as_partition_error(campaign, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setattr(launch_cli.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(
        returncode=2, stdout="", stderr='{"ok": false, "error": {"message": "invalid scientific input"}}\nsrun: exit 2\n',
    ))
    with pytest.raises(ValueError, match="invalid scientific input") as error:
        launch_cli._prepare_on_compute(campaign, "rfd4_proteina", None)
    assert "partition/account" not in str(error.value)
