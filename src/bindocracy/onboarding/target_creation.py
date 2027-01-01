"""Monomer targets through the installed native MSA search and scorer driver.

Each invocation advances durable work once. It never retries an uncertain or
failed allocation, downloads a model, or substitutes an alignment or structure.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shlex
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import yaml
from pydantic import model_validator

from bindocracy.campaign.control import CampaignError
from bindocracy.config.models import ClusterConfig, ConfigModel, ResourceConfig, TargetConfig
from bindocracy.config.preflight import read_single_fasta
from bindocracy.publication import publish_directory
from bindocracy.runs import msa as native_msa
from bindocracy.runs.materialize import _digest, _structure
from bindocracy.runs.status import HarnessError, read_task_status
from bindocracy.tools.scorer.adapter import _read_metrics
from bindocracy.tools.scorer.config import (
    DEPRECATED_MODELS,
    ScorerConfig,
    ScorerDriver,
    ScorerRuntime,
    ScoringModel,
)
from bindocracy.tools.scorer.launch import _environment
from bindocracy.tools.scorer.preflight import source_tree_digest, validate_runtime_paths

from .targets import _chains, _sequence


class TargetCreationConfig(ConfigModel):
    sequence: str | None = None
    fasta: Path | None = None
    output: Path
    predictor: ScoringModel
    resources: ResourceConfig
    runtime: ScorerRuntime
    msa: native_msa.MsaConfig
    cluster: ClusterConfig

    @model_validator(mode="after")
    def scientific_contract(self):
        if (self.sequence is None) == (self.fasta is None):
            raise ValueError("Supply exactly one sequence or single-record FASTA")
        if self.predictor.num_samples != 1:
            raise ValueError("Target creation predicts one monomer; num_samples must be 1")
        if self.predictor.name in DEPRECATED_MODELS:
            raise ValueError(f"Predictor {self.predictor.name} is deprecated: {DEPRECATED_MODELS[self.predictor.name]}")
        if self.predictor.name in {"of3", "esmfold2"} and self.predictor.recycling_steps < 2:
            raise ValueError("This predictor needs at least two normalized recycling steps")
        if self.resources.gpus != 1:
            raise ValueError("Monomer prediction uses exactly one GPU")
        return self


def validate_target_name(name: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError("Target name must use letters, digits, underscores, and hyphens")


def target_sequence(config: TargetCreationConfig) -> str:
    """Normalize a FASTA file or literal sequence/FASTA text before writing state."""
    if config.fasta is not None:
        return _sequence(config.fasta)
    text = (config.sequence or "").strip()
    if text.startswith(">"):
        lines = text.splitlines()
        if any(line.lstrip().startswith(">") for line in lines[1:]):
            raise ValueError("Target FASTA text must contain exactly one sequence record")
        text = "".join(lines[1:])
    sequence = "".join(text.split()).upper()
    if not sequence:
        raise ValueError("Sequence must not be empty; supply protein residues after any FASTA header")
    if set(sequence) - set("ACDEFGHIKLMNPQRSTVWY"):
        raise ValueError("Sequence must contain only the 20 standard protein amino acids")
    return sequence


def _asset_identity(config: TargetCreationConfig) -> dict:
    runtime = config.runtime
    paths = {"container": runtime.container, "weights": runtime.weights,
             "wrapper": runtime.exec_wrapper, "driver": ScorerDriver().script}
    result = {key: native_msa._identity(path) for key, path in paths.items()}
    for key in ("wrapper", "driver"):
        result[key].update(_digest(paths[key]))
    if runtime.dev_source is not None:
        result["source"] = source_tree_digest(runtime.dev_source)
    return result


def _receipt(path: Path, record: dict) -> None:
    native_msa._write_record(path, record)


def _result(record: dict, work: Path) -> dict:
    return {"name": record["request"]["name"], "state": record["state"],
            "output": record["request"]["config"]["output"],
            "receipt": str(work / "creation.json"),
            "stage": record.get("stage"), "job_id": record.get("prediction", {}).get("job_id"),
            "error": record.get("error")}


def _verify_published(destination: Path, record: dict) -> None:
    expected = record.get("outputs")
    if not expected or destination.is_symlink() or not destination.is_dir():
        raise ValueError(f"Refusing unrelated or incomplete target destination: {destination}")
    paths = list(destination.rglob("*"))
    if any(path.is_symlink() for path in paths) or {str(path.relative_to(destination)) for path in paths} != set(expected):
        raise ValueError("Published target has missing, extra, or symlinked files")
    pending = record.get("cif_repair", {}).get("outputs", {})
    if any(_digest(destination / name) not in (digest, pending.get(name))
           for name, digest in expected.items()):
        raise ValueError("Published target changed since creation; refusing replay")


def _finish_cif_repair(destination: Path, work: Path, record: dict) -> None:
    """Finish the two-file metadata transaction after either replacement."""
    repair = record["cif_repair"]
    directory = work / repair["directory"]
    if directory.parent != work or directory.is_symlink():
        raise ValueError("Invalid target CIF repair staging directory")
    for name, digest in repair["outputs"].items():
        current = _digest(destination / name)
        if current == digest:
            continue
        if current != record["outputs"][name]:
            raise ValueError("Published target changed during CIF repair; refusing replay")
        source = directory / name
        if source.is_symlink() or _digest(source) != digest:
            raise ValueError("Staged target CIF repair changed; refusing replay")
        os.replace(source, destination / name)
        native_msa._sync_directory(destination)
        native_msa._sync_directory(directory)
    record["outputs"].update(repair["outputs"])
    del record["cif_repair"]
    _receipt(work / "creation.json", record)
    directory.rmdir()


def _upgrade_published_cif(config: TargetCreationConfig, work: Path, record: dict, sequence: str) -> None:
    """Repair only an unchanged legacy publication from its recorded prediction."""
    destination = config.output
    if "cif_repair" in record:
        _finish_cif_repair(destination, work, record)
        return
    provenance = json.loads((destination / "creation.json").read_text())
    if provenance.get("cif_metadata_version") == 1:
        return
    if (provenance.get("identity") != record["identity"]
            or provenance.get("request") != record["request"]
            or provenance.get("conversion") != "Native predicted PDB; lossless PDB-to-mmCIF conversion"):
        raise ValueError("Published target has no matching generated CIF provenance")
    name = record["request"]["name"]
    source = Path(provenance["structure_source"])
    if (source.is_symlink() or not source.resolve().is_relative_to((work / "prediction").resolve())
            or source.suffix != ".pdb" or not source.is_file()
            or provenance["structure_digest"] != record["outputs"][f"{name}.pdb"]
            or _digest(source) != provenance["structure_digest"]):
        raise ValueError("Recorded target prediction changed or is missing; refusing CIF repair")
    _, chains = _chains(source)
    if len(chains) != 1 or next(iter(chains.values()))[0] != sequence:
        raise ValueError("Recorded target prediction does not match its monomer sequence")
    chain = next(iter(chains))
    directory = Path(tempfile.mkdtemp(prefix=".cif-repair-", dir=work))
    try:
        cif = directory / f"{name}.cif"
        # Reproduce the old writer before changing anything: the receipt alone
        # must not authorize normalizing an arbitrary, independently supplied CIF.
        _structure(source, "pdb", cif, "cif", sequence, chain)
        if _digest(cif) != record["outputs"][cif.name]:
            raise ValueError("Published CIF does not match the legacy generated output; refusing repair")
        _structure(source, "pdb", cif, "cif", sequence, chain, generated_monomer=True)
        if _digest(source) != provenance["structure_digest"]:
            raise ValueError("Recorded target prediction changed during CIF repair")
        with cif.open("rb") as handle:
            os.fsync(handle.fileno())
        provenance["cif_metadata_version"] = 1
        _receipt(directory / "creation.json", provenance)
        native_msa._sync_directory(directory)
        # Both old and new hashes remain acceptable only while this intent is
        # durable, so replay can finish without accepting edits or resubmitting.
        record["cif_repair"] = {
            "directory": directory.name,
            "outputs": {path.name: _digest(path) for path in directory.iterdir()},
        }
        _receipt(work / "creation.json", record)
    finally:
        if "cif_repair" not in record:
            shutil.rmtree(directory)
    _verify_published(destination, record)
    _finish_cif_repair(destination, work, record)


def _prediction_command(config: TargetCreationConfig, work: Path) -> list[str]:
    model = config.predictor
    command = [str(config.runtime.exec_wrapper), "python", str(work / "score_designs.py"),
               "--design-set", str(work / "monomer.fasta"), "--target-fasta", str(work / "target.fasta"),
               "--model", model.name, "--recycling", str(model.recycling_steps), "--num-samples", "1",
               "--seed", str(model.seed), "--readers", "monomer", "--save-structures",
               "--save-dir", str(work / "prediction")]
    if model.use_target_msa:
        command.extend(("--monomer-msa", str(work / "target.a3m")))
    if model.sampling_steps is not None:
        command.extend(("--sampling-steps", str(model.sampling_steps)))
    if model.variant is not None:
        command.extend(("--variant", model.variant))
    return command


def _advance_prediction(config: TargetCreationConfig, work: Path, record: dict) -> str:
    journal = work / "creation.json"
    if "prediction" not in record:
        if _asset_identity(config) != record["request"]["assets"]:
            raise ValueError("Predictor installation changed during target preparation")
        command = _prediction_command(config, work)
        scorer = ScorerConfig(schema_version=1, name=record["request"]["name"], tool="scorer",
                              design_set=work / "monomer.fasta", model=config.predictor,
                              resources=config.resources, runtime=config.runtime,
                              readers={"complex": False, "monomer": True})
        script = work / "predict.sbatch"
        script.write_text("#!/bin/bash\nset -euo pipefail\nexec " + shlex.join(
            ["env", *(f"{key}={value}" for key, value in sorted(_environment(scorer).items())), *command]
        ) + "\n")
        marker = "bindocracy-target-" + hashlib.sha256(f"{os.getuid()}:{work}".encode()).hexdigest()
        resources, cluster = config.resources, config.cluster
        args = ["--parsable", "--export=ALL", "--job-name=bindocracy-target", f"--comment={marker}",
                f"--account={cluster.account}", f"--partition={cluster.default_partition}",
                "--gres=gpu:1", f"--cpus-per-task={resources.cpus}", f"--mem={resources.memory_gb}G",
                f"--time={resources.walltime}", f"--output={work / 'prediction.log'}",
                f"--error={work / 'prediction.log'}", f"--chdir={work}", str(script)]
        record["prediction"] = {"job_id": None, "marker": marker, "command": command,
                                "submission": args, "submitted_at": datetime.now(UTC).isoformat()}
        record.update(state="submitting", stage="prediction")
        _receipt(journal, record)  # No scheduler call may precede durable intent.
        try:
            record["prediction"]["job_id"] = native_msa._scheduler().submit(args)
        except CampaignError as error:
            record.update(state="unknown", error=str(error))
            _receipt(journal, record)
            return "unknown"
        _receipt(journal, record)
    prediction = record["prediction"]
    try:
        if prediction["job_id"] is None:
            matches = [row for row in native_msa._scheduler().snapshot(prediction["submitted_at"])
                       if row["tag"] == prediction["marker"]]
            if len(matches) != 1:
                record["error"] = f"Prediction submission uncertain: found {len(matches)} owned jobs; never resubmitting"
                return "unknown"
            prediction["job_id"] = matches[0]["id"]
            _receipt(journal, record)
        status = native_msa._job_result(prediction["job_id"])
        prediction["scheduler"] = status
        if status["state"] in native_msa._ACTIVE:
            record.pop("error", None)
            return "running"
        if status == {"state": "COMPLETED", "exit_code": "0:0"}:
            return "completed"
        if status["state"] in native_msa._FAILED or status["state"] == "COMPLETED" and status["exit_code"] not in {None, "", "0:0"}:
            record["error"] = f"Prediction failed: Slurm {status}"
            return "failed"
        record["error"] = f"Prediction completion unconfirmed: Slurm {status}"
        return "unknown"
    except CampaignError as error:
        record["error"] = str(error)
        return "unknown"


def _publish(config: TargetCreationConfig, work: Path, record: dict, sequence: str) -> None:
    prediction = work / "prediction"
    status = read_task_status(prediction / "status.json")
    if status is None or status.status != "succeeded" or status.n_produced != 1:
        raise ValueError(f"Predictor did not produce one successful monomer: {status}")
    metrics, evidence = _read_metrics(prediction / "metrics.jsonl", index_to_design={0: "target"},
                                      prefix=config.predictor.name, run_id=record["identity"],
                                      fallback_time=status.finished_at or datetime.now(UTC))
    if evidence["failures"] or evidence["n_lines"] != 1 or len(evidence["structures"]) != 1:
        raise ValueError("Predictor output must contain exactly one successful monomer with a saved structure")
    if not any(metric.value is not None and metric.details.get("condition") == "monomer" for metric in metrics):
        raise ValueError("Predictor returned no finite monomer metrics")
    relative, _, condition, replicate = evidence["structures"][0]
    source = (prediction / relative).resolve()
    if condition != "monomer" or replicate != 0 or not source.is_relative_to(prediction.resolve()) or source.suffix != ".pdb":
        raise ValueError("Predictor returned an unexpected monomer structure identity/path")
    _, chains = _chains(source)
    if len(chains) != 1 or next(iter(chains.values()))[0] != sequence:
        raise ValueError("Predicted monomer chain does not exactly match the target sequence")
    chain = next(iter(chains))
    name, destination = record["request"]["name"], config.output
    with tempfile.TemporaryDirectory(prefix=".publish-", dir=work) as temporary:
        stage = Path(temporary) / "target"
        stage.mkdir()
        (stage / f"{name}.fasta").write_text(f">{name}\n{sequence}\n")
        shutil.copyfile(work / "target.a3m", stage / f"{name}.a3m")
        for kind in ("pdb", "cif"):
            _structure(source, "pdb", stage / f"{name}.{kind}", kind, sequence, chain,
                       generated_monomer=kind == "cif")
        target = TargetConfig(name=name, sequence_fasta=Path(f"{name}.fasta"), chain_id=chain,
                              msa=Path(f"{name}.a3m"), structure_pdb=Path(f"{name}.pdb"),
                              structure_cif=Path(f"{name}.cif"))
        (stage / f"{name}.yaml").write_text(yaml.safe_dump(target.model_dump(mode="json"), sort_keys=False))
        provenance = {"schema_version": 1, "cif_metadata_version": 1,
                      "identity": record["identity"], "request": record["request"],
                      "msa": record["msa_result"], "prediction": record["prediction"],
                      "task_status": status.model_dump(mode="json"),
                      "metrics": [metric.model_dump(mode="json") for metric in metrics],
                      "structure_source": str(source), "structure_digest": _digest(source),
                      "conversion": "Native predicted PDB; lossless PDB-to-mmCIF conversion"}
        (stage / "creation.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
        record["outputs"] = {path.name: _digest(path) for path in stage.iterdir()}
        record.update(state="publishing", stage="publication")
        _receipt(work / "creation.json", record)
        publish_directory(stage, destination)
        native_msa._sync_directory(destination.parent)
    record.update(state="completed", stage="publication")
    record.pop("error", None)
    _receipt(work / "creation.json", record)


def create_target(name: str, config: TargetCreationConfig) -> dict:
    """Advance one explicit target request, attaching to existing work on replay."""
    validate_target_name(name)
    sequence = target_sequence(config)
    destination = config.output.expanduser().absolute()
    config = config.model_copy(update={"output": destination})
    if destination.is_symlink():
        raise ValueError("Target destination must not be a symlink")
    work = destination.parent / f".{destination.name}.creation"
    if work.is_symlink():
        raise ValueError("Target work directory must not be a symlink")
    request = {"name": name, "sequence": sequence, "config": config.model_dump(mode="json")}
    destination.parent.mkdir(parents=True, exist_ok=True)
    work.mkdir(mode=0o700, exist_ok=True)
    if work.stat().st_uid != os.getuid():
        raise ValueError("Cannot advance another user's target creation")
    with (work / "creation.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"name": name, "state": "running", "output": str(destination),
                    "receipt": str(work / "creation.json"), "stage": "locked"}
        journal = work / "creation.json"
        if journal.exists():
            record = json.loads(journal.read_text())
            identity = hashlib.sha256(json.dumps(record["request"], sort_keys=True).encode()).hexdigest()
            if record.get("identity") != identity:
                raise ValueError("Frozen target request identity changed")
            if record.get("owner_uid") != os.getuid() or any(record["request"].get(key) != value for key, value in request.items()):
                raise ValueError("Target request changed; choose a new output directory for new science")
            if destination.exists():
                _verify_published(destination, record)
                _upgrade_published_cif(config, work, record, sequence)
                record.update(state="completed", stage="publication")
                _receipt(journal, record)
                return _result(record, work)
            if record["state"] == "completed":
                raise ValueError("Published target is missing; refusing to replay scientific execution")
            if record["state"] == "failed":
                return _result(record, work)
        else:
            if destination.exists():
                raise FileExistsError(f"Refusing occupied target destination: {destination}")
            validate_runtime_paths(config.runtime)
            native_msa.validate_msa_installation(config.msa)
            if not os.access(config.runtime.exec_wrapper, os.X_OK):
                raise ValueError(f"Scorer wrapper is not executable: {config.runtime.exec_wrapper}")
            request["assets"] = _asset_identity(config)
            record = {"schema_version": 1, "owner_uid": os.getuid(), "request": request,
                      "identity": hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest(),
                      "state": "prepared", "stage": "msa"}
            (work / "target.fasta").write_text(f">{name}\n{sequence}\n")
            (work / "monomer.fasta").write_text(f">0\n{sequence}\n")
            shutil.copyfile(ScorerDriver().script, work / "score_designs.py")
            _receipt(journal, record)
        try:
            if read_single_fasta(work / "target.fasta") != sequence or read_single_fasta(work / "monomer.fasta") != sequence:
                raise ValueError("Frozen target sequence changed")
            if _digest(work / "score_designs.py") != {key: record["request"]["assets"]["driver"][key] for key in ("sha256", "size_bytes")}:
                raise ValueError("Frozen prediction driver changed")
            if "msa_plan" not in record:
                target = TargetConfig(name=name, sequence_fasta=work / "target.fasta", chain_id="A")
                record["msa_plan"] = native_msa.plan_target_msa(target, config=config.msa, cluster=config.cluster,
                                                              output=work / "target.a3m")
                _receipt(journal, record)
            if "msa_result" not in record:
                outcome = native_msa.advance_target_msa(record["msa_plan"])
                if outcome["state"] != "completed":
                    record.update(state=outcome["state"], msa_evidence=outcome["result"])
                    if outcome["result"].get("error"):
                        record["error"] = outcome["result"]["error"]
                    _receipt(journal, record)
                    return _result(record, work)
                record["msa_result"] = outcome["result"]
                record["msa_digest"] = _digest(work / "target.a3m")
                _receipt(journal, record)
            if _digest(work / "target.a3m") != record["msa_digest"]:
                raise ValueError("Prepared target alignment changed")
            info = native_msa._alignment_info(work / "target.a3m", sequence)
            if info["sequences"] < 2 or info["unique_sequences"] < 2:
                raise ValueError("MSA search returned no homologous alignment; refusing a single-sequence substitute")
            state = _advance_prediction(config, work, record)
            if state == "completed":
                _publish(config, work, record, sequence)
            else:
                record["state"] = state
                _receipt(journal, record)
        except (ValueError, OSError, HarnessError) as error:
            record.update(state="failed", error=str(error))
            _receipt(journal, record)
        return _result(record, work)
