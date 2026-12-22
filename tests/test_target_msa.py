from __future__ import annotations

import json
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from bindocracy.config.models import ClusterConfig, TargetConfig
from bindocracy.runs.msa import (
    MsaConfig,
    advance_target_msa,
    plan_target_msa,
    prepare_target_msa,
    validate_msa_installation,
)


def msa_environment(tmp_path, monkeypatch):
    assets = tmp_path / "shared assets"
    assets.mkdir()
    image = assets / "msa.sif"
    image.write_bytes(b"\0" * 32 + b"SIF_MAGIC\0")
    database = assets / "database"
    database.mkdir()
    for prefix in ("uniref30_2302_db", "colabfold_envdb_202108_db"):
        for suffix in ("", ".dbtype", ".index", ".GPU_READY", "_seq", "_seq.dbtype", "_seq.index",
                       "_seq_h", "_seq_h.dbtype", "_seq_h.index", "_aln", "_aln.dbtype", "_aln.index"):
            (database / (prefix + suffix)).write_bytes(b"fixture")
    cache = assets / "cache"
    cache.mkdir()
    fasta = tmp_path / "target.fasta"
    fasta.write_text(">target\nACDEFG\n")
    config = MsaConfig(container=image, database=database, cache=cache)
    target = TargetConfig(name="target", sequence_fasta=fasta, chain_id="A")
    cluster = ClusterConfig(executor="slurm", account="account", default_partition="gpu")
    monkeypatch.setattr("bindocracy.runs.msa.shutil.which", lambda name: f"/usr/bin/{name}")
    calls = []

    def search(argv, **kwargs):
        if argv[0] == "sacct":
            return subprocess.CompletedProcess(argv, 0, "1234|COMPLETED|0:0\n", "")
        if argv[0] == "squeue":
            return subprocess.CompletedProcess(argv, 0, "", "")
        calls.append(argv)
        script = Path(argv[-1]).read_text().splitlines()[-1]
        command = shlex.split(script.removeprefix("exec "))
        start = command.index("colabfold_search")
        source, _, output = map(Path, command[start + 1:start + 4])
        query = source.read_text().splitlines()[1]
        (output / "0.a3m").write_text(f">query\n{query}\n>homolog\n{query[:-1]}A\n")
        (output / "uniref.a3m").write_bytes(b"MMseqs intermediate\0")
        (output / "uniref.a3m.dbtype").write_bytes(b"fixture")
        Path(argv[-1]).with_name("search.log").write_text("search completed\n")
        return subprocess.CompletedProcess(argv, 0, "1234\n", "")

    monkeypatch.setattr("bindocracy.runs.msa.subprocess.run", search)
    return target, config, cluster, calls, search


@pytest.fixture
def preparation(tmp_path, monkeypatch):
    return msa_environment(tmp_path, monkeypatch)


def run(preparation, output, **kwargs):
    target, config, cluster, _, _ = preparation
    return prepare_target_msa(target, config=config, cluster=cluster, output=output, **kwargs)


def test_generation_and_cross_target_cache_reuse(preparation, tmp_path):
    target, config, cluster, calls, _ = preparation
    first = run(preparation, tmp_path / "first.a3m")
    assert first["status"] == "completed" and first["sequences"] == 2
    assert first["job_id"] == "1234" and Path(first["log"]).is_file()
    other = prepare_target_msa(target.model_copy(update={"name": "alias"}), config=config,
                               cluster=cluster, output=tmp_path / "other.a3m")
    assert other["status"] == "reused" and other["reuse"] == "shared cache"
    assert Path(other["output"]).read_bytes() == Path(first["output"]).read_bytes()
    assert other["cache_key"] == first["cache_key"] and len(calls) == 1
    again = run(preparation, tmp_path / "first.a3m")
    assert again["status"] == "reused" and again["provenance"] == first["provenance"]
    assert len(calls) == 1
    record = json.loads(Path(first["provenance"]).read_text())
    assert "--account=account" in record["submission"]
    assert "--partition=gpu" in record["submission"]
    assert "--gres=gpu:1" in record["submission"]
    assert f"{config.database}:{config.database}:ro" in record["command"]
    assert record["command"][record["command"].index("--thread") + 1] == "8"
    assert "--use-templates" in record["command"]


def test_dry_run_makes_no_files_or_jobs(preparation, tmp_path):
    before = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    result = run(preparation, tmp_path / "new" / "msa.a3m", dry_run=True)
    assert result["status"] == "planned" and not preparation[3]
    assert {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == before
    assert not (tmp_path / "new").exists()


@pytest.mark.parametrize("missing", ["container", "database", "cache", "GPU_READY", "sequence_index"])
def test_missing_prerequisites_do_not_submit_or_create_cache(preparation, tmp_path, missing):
    _, config, _, calls, _ = preparation
    if missing in {"container", "database", "cache"}:
        config = config.model_copy(update={missing: tmp_path / "absent"})
    else:
        suffix = ".GPU_READY" if missing == "GPU_READY" else "_seq.index"
        (config.database / f"uniref30_2302_db{suffix}").unlink()
    with pytest.raises(ValueError, match="MSA|GPU-prepared"):
        validate_msa_installation(config)
    assert calls == [] and not (tmp_path / "absent").exists()


@pytest.mark.parametrize("outcome", ["failed", "missing", "multiple", "wrong_query", "wrong_width", "changed_fasta", "changed_image"])
def test_failed_or_changed_search_never_publishes(preparation, tmp_path, monkeypatch, outcome):
    target, config, _, _, normal = preparation

    def search(argv, **kwargs):
        if argv[0] == "sacct":
            return normal(argv, **kwargs)
        result = normal(argv, **kwargs)
        alignment = Path(argv[-1]).parent / "search" / "0.a3m"
        if outcome == "missing":
            alignment.unlink()
        elif outcome == "multiple":
            alignment.with_name("1.a3m").write_text(alignment.read_text())
        elif outcome == "wrong_query":
            alignment.write_text(">wrong\nWWWWWW\n")
        elif outcome == "wrong_width":
            alignment.write_text(">target\nACDEFG\n>bad\nAC\n")
        elif outcome == "changed_fasta":
            target.sequence_fasta.write_text(">changed\nWWWWWW\n")
        elif outcome == "changed_image":
            config.container.write_bytes(config.container.read_bytes() + b"changed")
        return subprocess.CompletedProcess(argv, 1, "1234", "failure") if outcome == "failed" else result

    monkeypatch.setattr("bindocracy.runs.msa.subprocess.run", search)
    output = tmp_path / "target.a3m"
    with pytest.raises(ValueError):
        run(preparation, output)
    assert not output.exists()
    records = list(config.cache.glob("bindocracy-msa-v1/.*-*/preparation.json"))
    assert len(records) == 1
    assert json.loads(records[0].read_text())["status"] == ("unknown" if outcome == "failed" else "failed")


def test_wrong_existing_alignment_and_external_publication_preserved(preparation, tmp_path, monkeypatch):
    output = tmp_path / "msa.a3m"
    output.write_text(">wrong\nWWWWWW\n")
    with pytest.raises(ValueError, match="not an alignment"):
        run(preparation, output)
    assert preparation[3] == [] and output.read_text() == ">wrong\nWWWWWW\n"
    output.unlink()
    normal = preparation[4]

    def search(argv, **kwargs):
        if argv[0] == "sacct":
            return normal(argv, **kwargs)
        result = normal(argv, **kwargs)
        output.write_text(">external\nACDEFG\n")
        return result

    monkeypatch.setattr("bindocracy.runs.msa.subprocess.run", search)
    with pytest.raises(ValueError, match="Another process"):
        run(preparation, output)
    assert output.read_text() == ">external\nACDEFG\n"


def test_corrupted_shared_cache_is_refused_without_resubmission(preparation, tmp_path):
    result = run(preparation, tmp_path / "first.a3m")
    cached = Path(result["provenance"]).parent / "target.a3m"
    cached.write_text(">target\nACDEFG\n>changed\nACDEFW\n")
    with pytest.raises(ValueError, match="digest changed"):
        run(preparation, tmp_path / "second.a3m")
    assert len(preparation[3]) == 1


def test_parameters_and_sequence_change_cache_key(preparation, tmp_path):
    target, config, cluster, calls, _ = preparation
    original = run(preparation, tmp_path / "first.a3m")
    changed = prepare_target_msa(target, config=config.model_copy(update={"use_env": False}),
                                 cluster=cluster, output=tmp_path / "no_env.a3m")
    assert changed["cache_key"] != original["cache_key"]
    with pytest.raises(ValueError, match="different search"):
        prepare_target_msa(target, config=config.model_copy(update={"use_env": False}),
                           cluster=cluster, output=tmp_path / "first.a3m")
    target.sequence_fasta.write_text(">new\nWWWWWW\n")
    other = run(preparation, tmp_path / "other.a3m")
    assert other["cache_key"] not in {original["cache_key"], changed["cache_key"]}
    assert len(calls) == 3


def test_multiline_insertions_and_query_only_depth(preparation, tmp_path, monkeypatch):
    normal = preparation[4]

    def search(argv, **kwargs):
        if argv[0] == "sacct":
            return normal(argv, **kwargs)
        result = normal(argv, **kwargs)
        (Path(argv[-1]).parent / "search" / "0.a3m").write_text(">query\nACD\nEFG\n>duplicate\nACDEFG\n")
        return result

    monkeypatch.setattr("bindocracy.runs.msa.subprocess.run", search)
    result = run(preparation, tmp_path / "msa.a3m")
    assert result["sequences"] == 2 and result["unique_sequences"] == 1
    from bindocracy.runs.msa import _alignment_info
    inserted = tmp_path / "inserted.a3m"
    inserted.write_text(">query\nACDEFG\n>homolog\nACqqDE-G\n")
    assert _alignment_info(inserted, "ACDEFG")["unique_sequences"] == 2


def test_simultaneous_aliases_submit_one_search(preparation, tmp_path, monkeypatch):
    entered, release = Event(), Event()
    normal = preparation[4]

    def search(argv, **kwargs):
        if argv[0] == "sacct":
            return normal(argv, **kwargs)
        entered.set()
        assert release.wait(5)
        return normal(argv, **kwargs)

    monkeypatch.setattr("bindocracy.runs.msa.subprocess.run", search)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(run, preparation, tmp_path / "first.a3m")
        assert entered.wait(5)
        second = pool.submit(run, preparation, tmp_path / "second.a3m")
        release.set()
        results = [first.result(timeout=5), second.result(timeout=5)]
    assert sorted(value["status"] for value in results) == ["completed", "reused"]
    assert len(preparation[3]) == 1


def test_cache_hit_does_not_require_cache_write_permission(preparation, tmp_path, monkeypatch):
    result = run(preparation, tmp_path / "first.a3m")
    import os
    access = os.access
    monkeypatch.setattr("bindocracy.runs.msa.os.access", lambda path, mode: False if mode & os.W_OK else access(path, mode))
    repeated = run(preparation, tmp_path / "other.a3m")
    assert repeated["cache_key"] == result["cache_key"] and len(preparation[3]) == 1


@pytest.mark.parametrize(("accounting", "state"), [
    ("1234|TIMEOUT|0:0\n", "failed"), ("1234|FAILED|1:0\n", "failed"),
    ("1234|COMPLETED|1:0\n", "failed"), ("1234|RUNNING|0:0\n", "running"), ("", "unknown"),
])
def test_zero_sbatch_exit_does_not_override_scheduler_failure(preparation, tmp_path, monkeypatch, accounting, state):
    normal = preparation[4]

    def search(argv, **kwargs):
        if argv[0] == "sacct":
            return subprocess.CompletedProcess(argv, 0, accounting, "")
        return normal(argv, **kwargs)

    monkeypatch.setattr("bindocracy.runs.msa.subprocess.run", search)
    output = tmp_path / "target.a3m"
    target, config, cluster, _, _ = preparation
    plan = plan_target_msa(target, config=config, cluster=cluster, output=output)
    outcome = advance_target_msa(plan)
    assert outcome["state"] == state
    assert not output.exists()


@pytest.mark.parametrize("value", ["bad,name", "bad:name", "bad\nname"])
def test_unrepresentable_container_bind_paths_are_rejected(preparation, tmp_path, value):
    with pytest.raises(ValueError, match="bind paths"):
        MsaConfig.model_validate({**preparation[1].model_dump(), "cache": tmp_path / value})
