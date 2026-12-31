"""Mocked native scheduling regressions, not model/GPU qualification."""
import json
from pathlib import Path

import pytest
import typer
import yaml
from typer.testing import CliRunner

from bindocracy.campaign.control import CampaignError
from bindocracy.onboarding import target_cli
from bindocracy.onboarding import target_creation as creation
from bindocracy.onboarding.project import Project
from bindocracy.onboarding.targets import add_target, load_target
from bindocracy.runs.materialize import _identity, _read_structure


@pytest.fixture
def creation_request(tmp_path, monkeypatch):
    container = tmp_path / "model.sif"
    container.write_bytes(b"test asset: no container execution")
    wrapper = tmp_path / "exec.sh"
    wrapper.write_text("#!/bin/sh\nexit 1\n")
    wrapper.chmod(0o700)
    weights = tmp_path / "weights"
    weights.mkdir()
    database = tmp_path / "database"
    database.mkdir()
    cache = tmp_path / "cache"
    cache.mkdir()
    config = creation.TargetCreationConfig.model_validate({
        "sequence": "AC", "output": tmp_path / "target",
        "predictor": {"name": "boltz2", "recycling_steps": 3, "sampling_steps": 25,
                      "num_samples": 1, "use_target_msa": True},
        "runtime": {"container": container, "weights": weights, "exec_wrapper": wrapper,
                    "scratch": tmp_path / "scratch"},
        "resources": {"gpus": 1, "cpus": 2, "memory_gb": 8, "walltime": "00:05:00"},
        "msa": {"container": container, "database": database, "cache": cache},
        "cluster": {"executor": "slurm", "account": "test", "default_partition": "gpu"},
    })
    monkeypatch.setattr(creation.native_msa, "validate_msa_installation", lambda config: None)
    calls = {"msa": 0, "submit": 0, "state": "RUNNING", "align": ">query\nAC\n>homolog\nA-\n"}

    def plan(target, **kwargs):
        return {"output": str(kwargs["output"])}

    def advance(plan):
        calls["msa"] += 1
        Path(plan["output"]).write_text(calls["align"])
        return {"state": "completed", "result": {"status": "completed", "job_id": "100"}}

    class Scheduler:
        def submit(self, args):
            calls["submit"] += 1
            if calls.get("uncertain"):
                raise CampaignError("lost reply")
            return "200"

        def snapshot(self, since):
            return []

    monkeypatch.setattr(creation.native_msa, "plan_target_msa", plan)
    monkeypatch.setattr(creation.native_msa, "advance_target_msa", advance)
    monkeypatch.setattr(creation.native_msa, "_scheduler", Scheduler)
    monkeypatch.setattr(creation.native_msa, "_job_result", lambda job: {
        "state": calls["state"], "exit_code": "0:0" if calls["state"] == "COMPLETED" else None,
    })
    return config, calls


def prediction(config, *, sequence="AC", successful=True, missing_pose=False):
    import biotite.structure as struc
    import numpy as np
    from biotite.sequence import ProteinSequence
    from biotite.structure.io.pdb import PDBFile

    directory = config.output.parent / f".{config.output.name}.creation" / "prediction"
    directory.mkdir(exist_ok=True)
    (directory / "status.json").write_text(json.dumps({
        "task_id": 0, "status": "succeeded" if successful else "failed",
        "n_attempted": 1, "n_produced": int(successful),
    }))
    (directory / "metrics.jsonl").write_text(json.dumps({
        "index": 0, "condition": "monomer", "replicate": 0,
        "failed": None if successful else "model error", "metrics": {"mono_plddt": 85.0},
        "structure": None if missing_pose else "monomer.pdb",
    }) + "\n")
    if not missing_pose:
        atoms = struc.AtomArray(len(sequence))
        atoms.chain_id = ["A"] * len(sequence)
        atoms.res_id = np.arange(1, len(sequence) + 1)
        atoms.res_name = [ProteinSequence.convert_letter_1to3(letter) for letter in sequence]
        atoms.atom_name = ["CA"] * len(sequence)
        atoms.element = ["C"] * len(sequence)
        atoms.coord = np.arange(len(sequence) * 3, dtype=float).reshape((-1, 3))
        document = PDBFile()
        document.set_structure(atoms)
        document.write(directory / "monomer.pdb")
    return directory


@pytest.mark.parametrize("sequence", ["", "ACX", "A*C", ">header\nAC", "123"])
def test_malformed_sequence_precedes_any_work(creation_request, sequence):
    config, calls = creation_request
    with pytest.raises(ValueError, match="20 standard"):
        creation.create_target("sample", config.model_copy(update={"sequence": sequence}))
    assert calls["msa"] == calls["submit"] == 0
    assert not config.output.exists()


def test_single_record_fasta_and_sequence_agreement(creation_request, tmp_path):
    config, calls = creation_request
    path = tmp_path / "input.fasta"
    path.write_text(">one\nAC\n>two\nAC\n")
    with pytest.raises(ValueError):
        creation.create_target("sample", config.model_copy(update={"sequence": None, "fasta": path}))
    assert calls["submit"] == 0


@pytest.mark.parametrize("field", ["predictor", "msa", "resources"])
def test_missing_scientific_settings_are_rejected(creation_request, field):
    config, calls = creation_request
    values = config.model_dump()
    del values[field]
    with pytest.raises(ValueError, match=field):
        creation.TargetCreationConfig.model_validate(values)
    assert calls["submit"] == 0


def test_complete_outputs_identity_import_and_replay(creation_request, tmp_path):
    import numpy as np

    config, calls = creation_request
    first = creation.create_target("sample", config)
    assert first["state"] == "running"
    prediction(config)
    calls["state"] = "COMPLETED"
    assert creation.create_target("sample", config)["state"] == "completed"
    expected = {"sample.fasta", "sample.a3m", "sample.pdb", "sample.cif", "sample.yaml", "creation.json"}
    assert {path.name for path in config.output.iterdir()} == expected
    _, pdb = _read_structure(config.output / "sample.pdb", "pdb")
    _, cif = _read_structure(config.output / "sample.cif", "cif")
    assert _identity(pdb) == _identity(cif)
    assert np.array_equal(pdb.coord, cif.coord)
    before = {path.name: path.read_bytes() for path in config.output.iterdir()}
    assert creation.create_target("sample", config)["state"] == "completed"
    assert before == {path.name: path.read_bytes() for path in config.output.iterdir()}
    assert calls["submit"] == calls["msa"] == 1
    project = Project(project_dir=tmp_path / "campaign-inputs", images_dir=tmp_path)
    add_target(project, "sample", config.output)
    imported = load_target(project, "sample")
    assert imported.chain_id == "A"
    assert imported.msa.read_text() == calls["align"]


@pytest.mark.parametrize("case", ["failed_status", "missing_pose", "wrong_sequence", "scheduler_failure"])
def test_predictor_failure_never_publishes_or_retries(creation_request, case):
    config, calls = creation_request
    creation.create_target("sample", config)
    prediction(config, successful=case != "failed_status", missing_pose=case == "missing_pose",
               sequence="AG" if case == "wrong_sequence" else "AC")
    calls["state"] = "FAILED" if case == "scheduler_failure" else "COMPLETED"
    result = creation.create_target("sample", config)
    assert result["state"] == "failed"
    assert result["error"]
    assert not config.output.exists()
    assert creation.create_target("sample", config)["state"] == "failed"
    assert calls["submit"] == 1


@pytest.mark.parametrize("align", [">query\nAC\n", ">query\nAC\n>duplicate\nAC\n", ">query\nAG\n>hit\nA-\n"])
def test_missing_or_wrong_homolog_alignment_never_predicts(creation_request, align):
    config, calls = creation_request
    calls["align"] = align
    assert creation.create_target("sample", config)["state"] == "failed"
    assert calls["submit"] == 0
    assert not config.output.exists()


def test_lost_submit_reply_never_duplicates_allocation(creation_request):
    config, calls = creation_request
    calls["uncertain"] = True
    assert creation.create_target("sample", config)["state"] == "unknown"
    assert creation.create_target("sample", config)["state"] == "unknown"
    assert calls["submit"] == 1


def test_changed_request_refused_without_submission(creation_request):
    config, calls = creation_request
    creation.create_target("sample", config)
    changed = config.model_copy(update={"sequence": "AG"})
    with pytest.raises(ValueError, match="request changed"):
        creation.create_target("sample", changed)
    assert calls["submit"] == 1


@pytest.mark.parametrize("tamper", ["sequence", "extra", "missing"])
def test_published_target_tampering_refused(creation_request, tamper):
    config, calls = creation_request
    creation.create_target("sample", config)
    prediction(config)
    calls["state"] = "COMPLETED"
    creation.create_target("sample", config)
    if tamper == "sequence":
        (config.output / "sample.fasta").write_text(">sample\nAG\n")
    elif tamper == "extra":
        (config.output / "other").write_text("unexpected")
    else:
        (config.output / "sample.cif").unlink()
    with pytest.raises(ValueError, match="Published target"):
        creation.create_target("sample", config)
    assert calls["submit"] == 1


def test_cli_yaml_relative_paths_and_terminal_settings(creation_request, tmp_path, monkeypatch):
    config, calls = creation_request
    app = typer.Typer()
    target_cli.register(app)
    # Typer's single-command surface is intentionally exercised without root registration.
    values = config.model_dump(mode="json")
    values["output"] = "created"
    values["fasta"] = "query.fasta"
    del values["sequence"]
    (tmp_path / "query.fasta").write_text(">query\nAC\n")
    source = tmp_path / "request.yaml"
    source.write_text(yaml.safe_dump(values))
    result = CliRunner().invoke(app, ["sample", "--config", str(source)])
    assert result.exit_code == 0, result.output
    assert "running" in result.output
    assert (tmp_path / ".created.creation" / "target.fasta").read_text() == ">sample\nAC\n"
    del values["predictor"]
    values["output"] = "prompted"
    source.write_text(yaml.safe_dump(values))
    result = CliRunner().invoke(app, ["sample", "--config", str(source), "--interactive"],
                                input="boltz2\n3\n42\n25\n")
    assert result.exit_code == 0, result.output
    assert calls["submit"] == 2


def test_cli_registers_completed_target_and_refuses_name_conflict(creation_request, tmp_path, monkeypatch):
    config, calls = creation_request
    project = Project(project_dir=tmp_path / "library", images_dir=tmp_path)
    monkeypatch.setattr(target_cli, "load_project", lambda *args, **kwargs: (project, tmp_path / "global.yaml"))
    app = typer.Typer()
    target_cli.register(app)
    source = tmp_path / "creation.yaml"
    source.write_text(yaml.safe_dump(config.model_dump(mode="json")))
    arguments = ["sample", "--config", str(source), "--project", str(project.project_dir)]
    assert CliRunner().invoke(app, arguments).exit_code == 0
    prediction(config)
    calls["state"] = "COMPLETED"
    result = CliRunner().invoke(app, arguments)
    assert result.exit_code == 0, result.output
    assert load_target(project, "sample").sequence_fasta == config.output / "sample.fasta"
    assert CliRunner().invoke(app, arguments).exit_code == 0
    different = config.model_dump(mode="json")
    different["output"] = str(tmp_path / "another")
    source.write_text(yaml.safe_dump(different))
    result = CliRunner().invoke(app, arguments)
    assert result.exit_code != 0
    assert "refers to other inputs" in result.output
    assert calls["submit"] == 1


def test_cli_missing_msa_explains_configuration(creation_request, monkeypatch):
    config, calls = creation_request
    project = Project(project_dir=config.output.parent, images_dir=config.output.parent,
                      tools={"scorer": {"runtime": config.runtime.model_dump(mode="json")}})
    monkeypatch.setattr(target_cli, "load_project", lambda *args, **kwargs: (project, Path("config.yaml")))
    app = typer.Typer()
    target_cli.register(app)
    result = CliRunner().invoke(app, ["sample", "--sequence", "AC"])
    assert result.exit_code != 0
    assert "Missing MSA settings" in result.output
    assert calls["submit"] == 0
