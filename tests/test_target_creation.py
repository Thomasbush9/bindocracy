"""Mocked native scheduling regressions, not model/GPU qualification."""
import json
from pathlib import Path

import pytest
import typer
import yaml
from typer.testing import CliRunner

from bindocracy.campaign.control import CampaignError
from bindocracy.config.models import GeneralConfig
from bindocracy.onboarding import target_cli
from bindocracy.onboarding import target_creation as creation
from bindocracy.onboarding.project import Project
from bindocracy.onboarding.targets import add_target, load_target
from bindocracy.onboarding.templates import render_template
from bindocracy.runs.materialize import _digest, _identity, _read_structure, _structure
from bindocracy.tools.pxdesign.config import PXDesignConfig
from bindocracy.tools.pxdesign.preflight import preflight_pxdesign


@pytest.fixture
def creation_request(tmp_path, monkeypatch):
    container = tmp_path / "model.sif"
    container.write_bytes(b"test asset: no container execution")
    wrapper = tmp_path / "exec.sh"
    wrapper.write_text("#!/bin/sh\nexit 1\n")
    wrapper.chmod(0o700)
    weights = tmp_path / "weights"
    molecules = weights / "boltz" / "mols"
    molecules.mkdir(parents=True)
    for filename in ("boltz2_conf.ckpt", "ccd.pkl"):
        (weights / "boltz" / filename).write_bytes(b"fixture asset: never loaded")
    for residue in ("ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
                    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"):
        (molecules / f"{residue}.pkl").write_bytes(b"fixture asset: never loaded")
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


def prediction(config, *, sequence="AC", successful=True, missing_pose=False,
               residue_numbers=None, insertion_codes=None, chain="A", atom_names=("CA",)):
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
        atoms = struc.AtomArray(len(sequence) * len(atom_names))
        atoms.chain_id = [chain] * len(atoms)
        numbers = np.arange(1, len(sequence) + 1) if residue_numbers is None else residue_numbers
        atoms.res_id = np.repeat(numbers, len(atom_names))
        if insertion_codes is not None:
            atoms.ins_code = np.repeat(insertion_codes, len(atom_names))
        atoms.res_name = np.repeat(
            [ProteinSequence.convert_letter_1to3(letter) for letter in sequence], len(atom_names),
        )
        atoms.atom_name = list(atom_names) * len(sequence)
        atoms.element = [name[0] for name in atom_names] * len(sequence)
        atoms.coord = np.arange(len(atoms) * 3, dtype=float).reshape((-1, 3)) / 8
        document = PDBFile()
        document.set_structure(atoms)
        document.write(directory / "monomer.pdb")
    return directory


@pytest.mark.parametrize("name", ["", "../sample", "/sample", "sample/name", "sample target"])
def test_invalid_target_name_precedes_any_work(creation_request, name):
    config, calls = creation_request
    config = config.model_copy(update={"output": config.output.parent / "uncreated" / "target"})
    with pytest.raises(ValueError, match="Target name"):
        creation.create_target(name, config)
    assert calls["msa"] == calls["submit"] == 0
    assert not config.output.parent.exists()


@pytest.mark.parametrize(("sequence", "expected"), [
    ("ac", "AC"),
    (" \na c\tD\r\ne f ", "ACDEF"),
    ("acdefghiklmnpqrstvwy \n" * 100, "ACDEFGHIKLMNPQRSTVWY" * 100),
    (" \n >query with descriptive text\r\n a c \r\n d\tE\n", "ACDE"),
])
def test_sequence_text_normalizes_without_filesystem_probes(creation_request, monkeypatch, sequence, expected):
    config, _ = creation_request
    config = config.model_copy(update={"sequence": sequence})

    def reject_probe(*args, **kwargs):
        pytest.fail("Literal protein/FASTA text must never be probed as a filesystem path")

    with monkeypatch.context() as probes:
        probes.setattr(Path, "stat", reject_probe)
        probes.setattr(Path, "open", reject_probe)
        observed = creation.target_sequence(config)
    assert observed == expected


@pytest.mark.parametrize(("sequence", "error"), [
    ("", "must not be empty"),
    (" \n\t ", "must not be empty"),
    (">header\n \n", "must not be empty"),
    ("ACX", "20 standard"),
    ("A*C", "20 standard"),
    ("123", "20 standard"),
    (">header\nacx\n", "20 standard"),
    (">one\nAC\n>two\nAC\n", "exactly one sequence record"),
    (">one\nAC\n  >two\n", "exactly one sequence record"),
    ("AC\n>header\nAC", "20 standard"),
])
def test_malformed_sequence_precedes_any_work(creation_request, sequence, error):
    config, calls = creation_request
    config = config.model_copy(update={
        "sequence": sequence, "output": config.output.parent / "uncreated" / "target",
    })
    with pytest.raises(ValueError, match=error):
        creation.create_target("sample", config)
    assert calls["msa"] == calls["submit"] == 0
    assert not config.output.parent.exists()


def test_single_record_fasta_and_sequence_agreement(creation_request, tmp_path):
    config, calls = creation_request
    path = tmp_path / "input.fasta"
    path.write_text(">one\n a \n c \n")
    config = config.model_copy(update={"sequence": None, "fasta": path})
    assert creation.target_sequence(config) == "AC"
    path.write_text(">one\nAC\n>two\nAC\n")
    with pytest.raises(ValueError, match="one sequence"):
        creation.create_target("sample", config)
    assert calls["msa"] == calls["submit"] == 0
    assert not (config.output.parent / f".{config.output.name}.creation").exists()


@pytest.mark.parametrize("field", ["predictor", "msa", "resources"])
def test_missing_scientific_settings_are_rejected(creation_request, field):
    config, calls = creation_request
    values = config.model_dump()
    del values[field]
    with pytest.raises(ValueError, match=field):
        creation.TargetCreationConfig.model_validate(values)
    assert calls["submit"] == 0


@pytest.mark.parametrize("use_target_msa", [None, True])
def test_promera_requires_explicit_no_target_msa(creation_request, use_target_msa):
    config, calls = creation_request
    values = config.model_dump()
    values["predictor"]["name"] = "promera"
    if use_target_msa is None:
        del values["predictor"]["use_target_msa"]
    else:
        values["predictor"]["use_target_msa"] = use_target_msa
    with pytest.raises(ValueError, match="use_target_msa"):
        creation.TargetCreationConfig.model_validate(values)
    assert calls["msa"] == calls["submit"] == 0


@pytest.mark.parametrize(("model", "variant", "use_target_msa"), [
    ("boltz2", None, True),
    ("esmfold2", None, True),
    ("esmfold2", None, False),
    ("protenix", "mini", True),
    ("protenix", "base", True),
    ("promera", None, False),
])
def test_complete_outputs_identity_import_and_replay(creation_request, tmp_path, model, variant, use_target_msa):
    import numpy as np

    config, calls = creation_request
    values = config.model_dump()
    values["sequence"] = " \n>pasted target with description\r\n a \r\n c\t\n"
    values["predictor"].update(name=model, variant=variant, use_target_msa=use_target_msa,
                               recycling_steps=7, sampling_steps=37, seed=137)
    config = creation.TargetCreationConfig.model_validate(values)
    first = creation.create_target("sample", config)
    assert first["state"] == "running"
    work = config.output.parent / f".{config.output.name}.creation"
    assert (work / "target.fasta").read_text() == ">sample\nAC\n"
    assert (work / "monomer.fasta").read_text() == ">0\nAC\n"
    prediction(config)
    calls["state"] = "COMPLETED"
    assert creation.create_target("sample", config)["state"] == "completed"
    expected = {"sample.fasta", "sample.a3m", "sample.pdb", "sample.cif", "sample.yaml", "creation.json"}
    assert {path.name for path in config.output.iterdir()} == expected
    assert (config.output / "sample.fasta").read_text() == ">sample\nAC\n"
    assert (config.output / "sample.a3m").read_text() == calls["align"]
    provenance = json.loads((config.output / "creation.json").read_text())
    assert provenance["request"]["sequence"] == "AC"
    assert provenance["request"]["config"]["predictor"] == config.predictor.model_dump(mode="json")
    assert provenance["msa"] == {"status": "completed", "job_id": "100"}
    command = provenance["prediction"]["command"]
    for flag, value in (("--model", model), ("--recycling", "7"), ("--sampling-steps", "37"),
                        ("--seed", "137"), ("--num-samples", "1"), ("--readers", "monomer")):
        assert command[command.index(flag) + 1] == value
    if variant is None:
        assert "--variant" not in command
    else:
        assert command[command.index("--variant") + 1] == variant
    if use_target_msa:
        assert command[command.index("--monomer-msa") + 1] == str(work / "target.a3m")
    else:
        assert "--monomer-msa" not in command
        assert str(work / "target.a3m") not in command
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
    assert imported.sequence_fasta.read_text() == ">sample\nAC\n"
    assert imported.msa.read_text() == calls["align"]
    assert imported.structure_pdb.is_file()
    assert imported.structure_cif.is_file()


def prepare_pxdesign_target(config, directory):
    """Exercise native authoring and preflight, not just the raw CIF validator."""
    directory.mkdir()
    container = directory / "pxdesign.sif"
    container.write_bytes(b"fixture: preflight only, never executed")
    project = Project(project_dir=directory / "library", images_dir=directory)
    add_target(project, "sample", config.output)
    target = load_target(project, "sample")
    run = directory / "run"
    model, files, _ = render_template(
        "pxdesign", target,
        {"runtime": {"container": str(container), "node_tmp_root": str(directory / "node-tmp")}},
        run, config.resources.model_dump(mode="json"), binder_length=40,
    )
    for relative, content in files.items():
        path = run / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content if isinstance(content, str) else yaml.safe_dump(content))
    general = GeneralConfig(
        schema_version=1, campaign={"name": "sample"}, target=target, cluster=config.cluster,
    )
    return preflight_pxdesign(general, PXDesignConfig.model_validate(model))


@pytest.mark.parametrize(("numbers", "insertions"), [
    ([0, 1], ["", ""]), ([-3, 7], ["", ""]), ([7, 7], ["", "A"]),
])
def test_generated_monomer_prepares_pxdesign_with_canonical_labels(
    creation_request, tmp_path, numbers, insertions,
):
    import numpy as np
    from biotite.structure.io import pdbx

    config, calls = creation_request
    creation.create_target("sample", config)
    source = prediction(config, residue_numbers=numbers, insertion_codes=insertions,
                        chain="Q", atom_names=("N", "CA", "C", "O")) / "monomer.pdb"
    original = source.read_bytes()
    calls["state"] = "COMPLETED"
    result = creation.create_target("sample", config)
    assert result["state"] == "completed", result.get("error")
    document, restored = _read_structure(config.output / "sample.cif", "cif")
    _, predicted = _read_structure(source, "pdb")
    assert (config.output / "sample.pdb").read_bytes() == original
    assert _identity(predicted) == _identity(restored)
    assert np.array_equal(predicted.coord, restored.coord)
    site = document.block["atom_site"]
    assert site["auth_seq_id"].as_array(int).tolist() == np.repeat(numbers, 4).tolist()
    assert site["label_seq_id"].as_array(int).tolist() == [1] * 4 + [2] * 4
    assert site["label_entity_id"].as_array(int).tolist() == [1] * 8
    assert set(site["auth_asym_id"].as_array(str)) == {"Q"}
    assert set(site["label_asym_id"].as_array(str)) == {"Q"}
    assert str(pdbx.get_sequence(document)["Q"]) == "AC"
    poly = document.block["entity_poly_seq"]
    assert poly["num"].as_array(int).tolist() == [1, 2]
    assert poly["mon_id"].as_array(str).tolist() == ["ALA", "CYS"]
    assert document.block["entity"]["type"].as_array(str).tolist() == ["polymer"]
    assert document.block["struct_asym"]["entity_id"].as_array(int).tolist() == [1]
    preflight = prepare_pxdesign_target(config, tmp_path / "consumer")
    assert preflight.target_sequence == "AC"
    assert preflight.spec["target"]["file"] == str(config.output / "sample.cif")
    assert preflight.input_files["msa_Q_non_pairing"].read_text() == calls["align"]
    assert calls["msa"] == calls["submit"] == 1


@pytest.fixture
def legacy_publication(creation_request):
    """A durable publication made by the pre-canonical-metadata writer."""
    config, calls = creation_request
    creation.create_target("sample", config)
    source = prediction(config, residue_numbers=[0, 1],
                        atom_names=("N", "CA", "C", "O")) / "monomer.pdb"
    calls["state"] = "COMPLETED"
    result = creation.create_target("sample", config)
    assert result["state"] == "completed", result.get("error")
    _structure(source, "pdb", config.output / "sample.cif", "cif", "AC", "A")
    provenance_path = config.output / "creation.json"
    provenance = json.loads(provenance_path.read_text())
    del provenance["cif_metadata_version"]
    creation._receipt(provenance_path, provenance)
    work = source.parent.parent
    record = json.loads((work / "creation.json").read_text())
    record["outputs"] = {path.name: _digest(path) for path in config.output.iterdir()}
    creation._receipt(work / "creation.json", record)
    return config, calls, work, source


def test_repeated_creation_command_repairs_only_generated_cif_metadata(legacy_publication, tmp_path):
    import numpy as np

    config, calls, work, source = legacy_publication
    before = {path.name: (path.read_bytes(), path.stat().st_mtime_ns)
              for path in config.output.iterdir()}
    request = tmp_path / "creation.yaml"
    request.write_text(yaml.safe_dump(config.model_dump(mode="json")))
    app = typer.Typer()
    target_cli.register(app)
    result = CliRunner().invoke(app, ["sample", "--config", str(request)])
    assert result.exit_code == 0, result.output
    assert "completed" in result.output
    for name in ("sample.pdb", "sample.fasta", "sample.a3m", "sample.yaml"):
        path = config.output / name
        assert (path.read_bytes(), path.stat().st_mtime_ns) == before[name]
    assert (config.output / "sample.cif").read_bytes() != before["sample.cif"][0]
    _, predicted = _read_structure(source, "pdb")
    document, repaired = _read_structure(config.output / "sample.cif", "cif")
    assert _identity(predicted) == _identity(repaired)
    assert np.array_equal(predicted.coord, repaired.coord)
    assert document.block["atom_site"]["label_seq_id"].as_array(int).tolist() == [1] * 4 + [2] * 4
    record = json.loads((work / "creation.json").read_text())
    creation._verify_published(config.output, record)
    provenance = json.loads((config.output / "creation.json").read_text())
    assert provenance["cif_metadata_version"] == 1
    assert provenance["structure_digest"] == _digest(source)
    assert prepare_pxdesign_target(config, tmp_path / "consumer").target_sequence == "AC"
    after = {path.name: (path.read_bytes(), path.stat().st_mtime_ns)
             for path in config.output.iterdir()}
    assert creation.create_target("sample", config)["state"] == "completed"
    assert after == {path.name: (path.read_bytes(), path.stat().st_mtime_ns)
                     for path in config.output.iterdir()}
    assert calls["msa"] == calls["submit"] == 1


def test_metadata_repair_does_not_require_predictor_installation(legacy_publication):
    config, calls, _, _ = legacy_publication
    config.runtime.container.unlink()
    config.runtime.exec_wrapper.unlink()
    assert creation.create_target("sample", config)["state"] == "completed"
    assert calls["msa"] == calls["submit"] == 1


@pytest.mark.parametrize("artifact", [
    "sample.cif", "sample.pdb", "sample.fasta", "sample.a3m", "sample.yaml", "creation.json", "prediction",
])
def test_metadata_repair_refuses_edited_artifacts(legacy_publication, artifact):
    config, calls, work, source = legacy_publication
    path = source if artifact == "prediction" else config.output / artifact
    path.write_text(path.read_text() + "\n# edited\n")
    before = {path.name: path.read_bytes() for path in config.output.iterdir()}
    receipt = (work / "creation.json").read_bytes()
    with pytest.raises(ValueError, match="changed"):
        creation.create_target("sample", config)
    assert before == {path.name: path.read_bytes() for path in config.output.iterdir()}
    assert (work / "creation.json").read_bytes() == receipt
    assert calls["msa"] == calls["submit"] == 1


def test_metadata_repair_refuses_nonlegacy_cif_even_with_matching_receipt(legacy_publication):
    from biotite.structure.io import pdbx

    config, calls, work, _ = legacy_publication
    path = config.output / "sample.cif"
    document = pdbx.CIFFile.read(path)
    document.block["struct"] = pdbx.CIFCategory({"title": ["independent user metadata"]})
    document.write(path)
    record = json.loads((work / "creation.json").read_text())
    record["outputs"][path.name] = _digest(path)
    creation._receipt(work / "creation.json", record)
    before = {path.name: path.read_bytes() for path in config.output.iterdir()}
    receipt = (work / "creation.json").read_bytes()
    with pytest.raises(ValueError, match="legacy generated"):
        creation.create_target("sample", config)
    assert before == {path.name: path.read_bytes() for path in config.output.iterdir()}
    assert (work / "creation.json").read_bytes() == receipt
    assert calls["msa"] == calls["submit"] == 1


@pytest.mark.parametrize("replaced", [0, 1, 2])
def test_metadata_repair_resumes_interrupted_replacements(legacy_publication, monkeypatch, replaced):
    config, calls, work, _ = legacy_publication
    unchanged = {name: (config.output / name).read_bytes()
                 for name in ("sample.pdb", "sample.fasta", "sample.a3m", "sample.yaml")}
    replace = creation.os.replace
    count = 0

    def interrupted(source, destination):
        nonlocal count
        if Path(destination).parent != config.output:
            return replace(source, destination)
        if replaced == 0:
            raise OSError("interrupted metadata replacement")
        replace(source, destination)
        count += 1
        if count == replaced:
            raise OSError("interrupted metadata replacement")

    with monkeypatch.context() as patch:
        patch.setattr(creation.os, "replace", interrupted)
        with pytest.raises(OSError, match="interrupted metadata"):
            creation.create_target("sample", config)
    record = json.loads((work / "creation.json").read_text())
    assert "cif_repair" in record
    assert creation.create_target("sample", config)["state"] == "completed"
    record = json.loads((work / "creation.json").read_text())
    assert "cif_repair" not in record
    creation._verify_published(config.output, record)
    assert unchanged == {name: (config.output / name).read_bytes() for name in unchanged}
    assert json.loads((config.output / "creation.json").read_text())["cif_metadata_version"] == 1
    assert calls["msa"] == calls["submit"] == 1


def test_interrupted_metadata_repair_still_refuses_edits(legacy_publication, monkeypatch):
    config, calls, work, _ = legacy_publication
    replace = creation.os.replace

    def interrupted(source, destination):
        result = replace(source, destination)
        if Path(destination).parent == config.output:
            raise OSError("interrupted metadata replacement")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(creation.os, "replace", interrupted)
        with pytest.raises(OSError, match="interrupted metadata"):
            creation.create_target("sample", config)
    path = config.output / "sample.cif"
    path.write_text(path.read_text() + "\n# user edit\n")
    before = {path.name: path.read_bytes() for path in config.output.iterdir()}
    receipt = (work / "creation.json").read_bytes()
    with pytest.raises(ValueError, match="changed"):
        creation.create_target("sample", config)
    assert before == {path.name: path.read_bytes() for path in config.output.iterdir()}
    assert (work / "creation.json").read_bytes() == receipt
    assert calls["msa"] == calls["submit"] == 1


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


@pytest.mark.parametrize(("model", "use_target_msa"), [("boltz2", True), ("promera", False)])
@pytest.mark.parametrize("align", [">query\nAC\n", ">query\nAC\n>duplicate\nAC\n", ">query\nAG\n>hit\nA-\n"])
def test_missing_or_wrong_homolog_alignment_never_predicts(creation_request, align, model, use_target_msa):
    config, calls = creation_request
    values = config.model_dump()
    values["predictor"].update(name=model, use_target_msa=use_target_msa)
    config = creation.TargetCreationConfig.model_validate(values)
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
