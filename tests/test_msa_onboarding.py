"""Public-command acceptance; actual search execution is qualified separately on Slurm."""
import json
import subprocess
from pathlib import Path

import pytest
import yaml
from test_target_msa import msa_environment
from typer.testing import CliRunner

from bindocracy.cli import app
from bindocracy.maintenance.install import _configuration
from bindocracy.onboarding.project import load_project


def invoke(*args):
    return CliRunner().invoke(app, ["--json", *map(str, args)])


def result_of(result):
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)["result"]


@pytest.fixture
def msa_preparation(tmp_path, monkeypatch):
    return msa_environment(tmp_path, monkeypatch)


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "new user"
    result_of(invoke("setup", "--project-dir", root, "--account", "account",
                     "--gpu-partition", "gpu", "--cpu-partition", "cpu", "--non-interactive"))
    return root


def configure(project, preparation, *args):
    target, config, _, _, _ = preparation
    result_of(invoke("msa-setup", "--project", project, "--container", config.container,
                     "--database", config.database, "--cache", config.cache, *args))
    result_of(invoke("target-add", "target", "--project", project,
                     "--directory", target.sequence_fasta.parent, "--fasta", target.sequence_fasta,
                     "--chain", "A", "--non-interactive"))


def test_msa_setup_waits_for_registration_and_preserves_new_tool(project, msa_preparation, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import contextmanager
    from threading import Event

    from bindocracy.onboarding.project import setup
    from bindocracy.provisioning import install

    config = msa_preparation[1]
    attempted = Event()
    lock = install._lock

    @contextmanager
    def observed_lock(*args, **kwargs):
        attempted.set()
        with lock(*args, **kwargs):
            yield

    monkeypatch.setattr(install, "_lock", observed_lock)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with lock(project, ".tools-install.lock"):
            pending = pool.submit(
                invoke, "msa-setup", "--project", project, "--container", config.container,
                "--database", config.database, "--cache", config.cache,
            )
            assert attempted.wait(3), "MSA setup did not coordinate with the active registration"
            assert not pending.done()
            setup(config=project / "bindocracy.yaml", overrides={
                "tools.boltzgen.runtime.container": str(config.container),
            })
        result_of(pending.result(timeout=5))
    saved, _ = load_project(project)
    assert saved.msa == config
    assert saved.tools["boltzgen"]["runtime"]["container"] == str(config.container)


def test_user_msa_configuration_persists_without_scheduler(tmp_path, monkeypatch, msa_preparation):
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("BINDOCRACY_CONFIG", raising=False)
    monkeypatch.delenv("BINDOCRACY_CACHE", raising=False)
    monkeypatch.chdir(tmp_path)
    result_of(invoke("tools", "init", "--cache", tmp_path / "tool-cache"))
    target, config, _, submitted, _ = msa_preparation
    result_of(invoke("msa-setup", "--container", config.container,
                     "--database", config.database, "--cache", config.cache))
    settings, path = load_project(validate_installation=False)
    assert path == home / ".bindocracy/config.yaml"
    assert settings.msa == config
    assert settings.cluster is None and settings.site is None
    assert not (path.parent / "bindocracy.yaml").exists()
    result_of(invoke("target-add", "target", "--directory", target.sequence_fasta.parent,
                     "--fasta", target.sequence_fasta, "--chain", "A", "--non-interactive"))
    missing = invoke("target-msa", "target", "--dry-run")
    assert missing.exit_code != 0 and "--account and --partition" in missing.output
    planned = result_of(invoke("target-msa", "target", "--dry-run",
                              "--account", "explicit-account", "--partition", "explicit-gpu"))
    assert planned["cluster"]["account"] == "explicit-account"
    assert planned["cluster"]["default_partition"] == "explicit-gpu"
    assert submitted == []


def test_fresh_setup_prepare_reuse_and_campaign_inheritance(project, msa_preparation):
    configure(project, msa_preparation)
    settings, _ = load_project(project)
    assert settings.msa.database == msa_preparation[1].database and not settings.tools
    report = _configuration(project)
    assert report["msa"] == {"status": "ready", "runtime_tested": False}
    frozen = result_of(invoke("new-campaign", project / "before", "--project", project, "--target", "target"))
    assert frozen
    before = (project / "before" / "campaign.yaml").read_bytes()
    result = result_of(invoke("target-msa", "target", "--project", project))
    assert result["registered"] and result["status"] == "completed"
    target = yaml.safe_load((project / "targets/target.yaml").read_text())
    assert target["msa"] == result["output"] and Path(result["output"]).is_file()
    assert (project / "before/campaign.yaml").read_bytes() == before
    result_of(invoke("new-campaign", project / "after", "--project", project, "--target", "target"))
    campaign = yaml.safe_load((project / "after/campaign.yaml").read_text())
    assert campaign["target"]["msa"] == result["output"]
    repeated = result_of(invoke("target-msa", "target", "--project", project))
    assert repeated["status"] == "reused" and len(msa_preparation[3]) == 1


def test_msa_yaml_paths_resolve_from_config_file(project, msa_preparation, tmp_path):
    config = msa_preparation[1]
    document = tmp_path / "msa-settings.yaml"
    document.write_text(yaml.safe_dump({"msa": {
        "container": str(config.container.relative_to(tmp_path)),
        "database": str(config.database.relative_to(tmp_path)),
        "cache": str(config.cache.relative_to(tmp_path)),
    }}))
    result_of(invoke("setup", "--project-dir", project, "--config", document, "--non-interactive"))
    saved, _ = load_project(project)
    assert saved.msa == config


def test_missing_config_or_cache_produces_actionable_failure(project, msa_preparation):
    absent = invoke("target-msa", "target", "--project", project)
    assert absent.exit_code == 2 and "msa-setup" in absent.stderr
    config = msa_preparation[1]
    failed = invoke("msa-setup", "--project", project, "--container", config.container,
                    "--database", config.database, "--cache", project / "not-existing")
    assert failed.exit_code == 2 and "existing readable directory" in failed.stderr
    assert not (project / "not-existing").exists()
    assert load_project(project)[0].msa is None


def test_dry_run_preserves_registered_target_and_cache(project, msa_preparation):
    configure(project, msa_preparation)
    roots = (project, msa_preparation[1].cache)
    before = {path: path.read_bytes() for root in roots for path in root.rglob("*") if path.is_file()}
    result = result_of(invoke("target-msa", "target", "--project", project, "--dry-run"))
    assert result["status"] == "planned" and result["registered"] is False
    assert {path: path.read_bytes() for root in roots for path in root.rglob("*") if path.is_file()} == before
    assert not msa_preparation[3]


def test_saved_resources_and_explicit_overrides_are_used(project, msa_preparation):
    configure(project, msa_preparation, "--cpus", "2", "--memory-gb", "32", "--walltime", "00:05:00")
    result = result_of(invoke("target-msa", "target", "--project", project,
                             "--cpus", "3", "--account", "other", "--partition", "other-gpu"))
    args = msa_preparation[3][0]
    assert {"--cpus-per-task=3", "--mem=32G", "--time=00:05:00",
            "--account=other", "--partition=other-gpu"} <= set(args)
    assert result["resources"]["cpus"] == 3
    assert load_project(project)[0].msa.resources.cpus == 2


@pytest.mark.parametrize("outcome", ["failed", "changed_manifest"])
def test_failed_preparation_does_not_overwrite_registration(project, msa_preparation, monkeypatch, outcome):
    configure(project, msa_preparation)
    manifest = project / "targets/target.yaml"
    original = manifest.read_bytes()
    normal = msa_preparation[4]

    def search(argv, **kwargs):
        if argv[0] == "sacct":
            return normal(argv, **kwargs)
        if outcome == "failed":
            return subprocess.CompletedProcess(argv, 1, "1234", "allocation failed")
        result = normal(argv, **kwargs)
        data = yaml.safe_load(manifest.read_text())
        data["hotspots"] = ["A2"]
        manifest.write_text(yaml.safe_dump(data))
        return result

    monkeypatch.setattr("bindocracy.runs.msa.subprocess.run", search)
    result = invoke("target-msa", "target", "--project", project)
    assert result.exit_code == 2
    saved = yaml.safe_load(manifest.read_text())
    assert saved["msa"] is None
    if outcome == "failed":
        assert manifest.read_bytes() == original and "allocation failed" in result.stderr
    else:
        assert saved["hotspots"] == ["A2"] and "registration changed" in result.stderr


def test_durable_prepare_poll_and_idempotent_registration(project, msa_preparation, monkeypatch):
    from bindocracy.onboarding.msa import advance_project_msa, prepare_project_msa

    configure(project, msa_preparation)
    manifest = project / "targets/target.yaml"
    original = manifest.read_bytes()
    before = {path: path.read_bytes() for path in project.rglob("*") if path.is_file()}
    plan = prepare_project_msa("target", project=project)
    assert plan["costs"] == {"gpu_hours": 8.0, "cpu_hours": 64.0}
    assert {path: path.read_bytes() for path in project.rglob("*") if path.is_file()} == before
    assert not msa_preparation[3]
    normal = msa_preparation[4]
    state = "RUNNING"

    def scheduler(argv, **kwargs):
        if argv[0] == "sacct":
            return subprocess.CompletedProcess(argv, 0, f"1234|{state}|0:0\n", "")
        return normal(argv, **kwargs)

    monkeypatch.setattr("bindocracy.runs.msa.subprocess.run", scheduler)
    first = advance_project_msa(plan)
    assert first["state"] == "running" and not first["result"]["registered"]
    assert manifest.read_bytes() == original
    plan = json.loads(json.dumps(plan))
    state = "COMPLETED"
    completed = advance_project_msa(plan)
    assert completed["state"] == "completed" and completed["result"]["registered"]
    published = manifest.stat().st_mtime_ns
    assert yaml.safe_load(manifest.read_text())["msa"] == completed["result"]["output"]
    assert advance_project_msa(plan)["result"]["registered"]
    assert manifest.stat().st_mtime_ns == published and len(msa_preparation[3]) == 1


def test_busy_registration_lock_resumes_without_resubmission(project, msa_preparation):
    import fcntl

    from bindocracy.onboarding.msa import advance_project_msa, prepare_project_msa

    configure(project, msa_preparation)
    plan = prepare_project_msa("target", project=project)
    manifest = project / "targets/target.yaml"
    before = manifest.read_bytes()
    with manifest.with_suffix(".yaml.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        outcome = advance_project_msa(plan)
        assert outcome["state"] == "running" and not outcome["result"]["registered"]
        assert manifest.read_bytes() == before
    completed = advance_project_msa(json.loads(json.dumps(plan)))
    assert completed["state"] == "completed" and completed["result"]["registered"]
    assert len(msa_preparation[3]) == 1


def test_registration_mutation_before_submission_is_rejected(project, msa_preparation):
    from bindocracy.onboarding.msa import advance_project_msa, prepare_project_msa

    configure(project, msa_preparation)
    plan = prepare_project_msa("target", project=project)
    manifest = project / "targets/target.yaml"
    document = yaml.safe_load(manifest.read_text())
    document["hotspots"] = ["A2"]
    manifest.write_text(yaml.safe_dump(document))
    changed = manifest.read_bytes()
    with pytest.raises(ValueError, match="registration changed"):
        advance_project_msa(plan)
    assert manifest.read_bytes() == changed and not msa_preparation[3]


def test_existing_project_without_msa_remains_valid(project):
    result_of(invoke("setup", "--project-dir", project, "--non-interactive"))
    assert load_project(project)[0].msa is None


def test_changed_asset_is_reported_by_check_install(project, msa_preparation):
    configure(project, msa_preparation)
    (msa_preparation[1].database / "uniref30_2302_db.GPU_READY").unlink()
    report = _configuration(project)
    assert report["status"] == "attention" and report["msa"]["status"] == "attention"
    assert any("GPU-prepared" in value for value in report["errors"])


def test_human_output_is_readable_and_reports_query_only(project, msa_preparation, monkeypatch):
    configure(project, msa_preparation)
    normal = msa_preparation[4]

    def search(argv, **kwargs):
        if argv[0] == "sacct":
            return normal(argv, **kwargs)
        result = normal(argv, **kwargs)
        (Path(argv[-1]).parent / "search" / "0.a3m").write_text(">query\nACDEFG\n")
        return result

    monkeypatch.setattr("bindocracy.runs.msa.subprocess.run", search)
    result = CliRunner().invoke(app, ["target-msa", "target", "--project", str(project)])
    assert result.exit_code == 0, result.output
    assert "Depth: 1 records; 1 unique sequences" in result.stdout
    assert "query-only alignment" in result.stdout
    assert "Provenance:" in result.stdout and not result.stdout.startswith("{")
