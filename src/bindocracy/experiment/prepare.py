"""Prepare one CPU function run in a new directory; never launch or submit it."""

import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import yaml

from bindocracy.campaign.models import Site
from bindocracy.config.models import GeneralConfig
from bindocracy.functions.run import FunctionRunConfig
from bindocracy.runs.designset import build_design_set, write_design_set
from bindocracy.runs.index import WorkflowIndex
from bindocracy.runs.selection import select
from bindocracy.store.query import DesignQuery
from bindocracy.store.records import CollectedRun, ConfigRecord, DesignRecord, RunRecord
from bindocracy.store.store import CampaignStore


def write_config(path, model):
    path.write_text(yaml.safe_dump(model.model_dump(mode="json", exclude_none=True)), encoding="utf-8")
    return path


def seed(database, general):
    # The managed function API needs an existing row. Import one literal token;
    # neither the token nor the dummy target represents the file being counted.
    token = "A"
    config = ConfigRecord(
        general_name=general.campaign.name, general_schema_version=1,
        general_config_json=general.model_dump(mode="json"), model_name="literal-token",
        tool="import", model_schema_version=1, model_config_json={"literal": token},
    )
    run = RunRecord(name="literal-token", tool="import", kind="import", status="succeeded",
                    model_config_id=config.model_config_id, n_produced=1)
    row = DesignRecord(run_id=run.run_id, native_id="token", candidate_type="sequence", sequence=token)
    # Initialize the tiny starter database in node-local temporary storage. Login
    # nodes need not acquire a DuckDB/flock lock on the shared campaign directory.
    with tempfile.TemporaryDirectory() as directory:
        staged = Path(directory) / database.name
        with CampaignStore.create(staged) as store:
            store.ingest(CollectedRun(run=run, designs=(row,)), configs=(config,))
        rows, query = select(staged, DesignQuery(run_names=(run.name,)))
        selection = build_design_set(rows, database=database, query=query)
        shutil.copyfile(staged, database)
    _, manifest = write_design_set(selection, database.parent / "sets")
    return manifest


def prepare(work: Path, source: Path | None = None, site_file: Path | None = None,
            *, account: str | None = None, partition: str | None = None) -> Path:
    # Do not resolve the final component until mkdir has refused any existing
    # entry (including a dangling symlink).
    if site_file is not None and (account is not None or partition is not None):
        raise ValueError("use --site or --account and --partition, not both")
    if site_file is None and not (account and partition):
        raise ValueError("provide --site or both --account and --partition")
    site = Site.model_validate(yaml.safe_load(site_file.read_text()) if site_file else {
        "controller": {"account": account, "partition": partition, "cpus": 1, "memory_gb": 2,
                       "walltime": "00:10:00", "gpus": 0},
        "max_workers": 1, "max_total_gpus": 0,
    })
    if site.controller.gpus or site.max_total_gpus:
        raise ValueError("this CPU example requires a zero-GPU site policy")
    if source is not None:
        source = source.resolve(strict=True)
        if not source.is_file():
            raise ValueError(f"not a regular input file: {source}")
    work.mkdir(parents=True, exist_ok=False)
    work = work.resolve()
    script = work / "count.py"
    shutil.copyfile(Path(__file__).with_name("count.py"), script)
    if source is None:
        source = work / "sample.txt"
        source.write_bytes(b"alpha\nbeta\ngamma\n")
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    # Independent reference: wc -l counts newline bytes, not logical records.
    with source.open("rb") as stream:
        expected = int(subprocess.check_output(["wc", "-l"], stdin=stream))
    (work / "expected.json").write_text(json.dumps({"file_lf": expected, "sha256": digest}) + "\n")
    fasta = work / "token.fasta"
    fasta.write_text(">synthetic_token\nA\n")
    general = GeneralConfig.model_validate({
        "schema_version": 1, "campaign": {"name": "manual-cpu"},
        "target": {"name": "synthetic-token", "chain_id": "A", "sequence_fasta": fasta},
        "cluster": {"executor": "slurm", "account": site.controller.account,
                    "default_partition": site.controller.partition},
    })
    database = work / "campaign.duckdb"
    model = FunctionRunConfig.model_validate({
        "name": "count-lf", "database": database, "design_set": seed(database, general),
        "resources": {"cpus": 1, "gpus": 0, "memory_gb": 1, "walltime": "00:05:00"},
        "function": {"name": "file", "script": script,
                     "args": ["--file", str(source), "--sha256", digest],
                     "metrics": {"lf": {"direction": "none", "unit": "count",
                                       "description": "Number of LF bytes in the input file"}}},
    })
    index = WorkflowIndex.model_validate({
        "database": database, "run_root": work / "runs",
        "general_config": write_config(work / "general.yaml", general),
        "runs": [{"name": model.name, "config": write_config(work / "function.yaml", model)}],
    })
    write_config(work / "site.yaml", site)
    return write_config(work / "index.yaml", index)
