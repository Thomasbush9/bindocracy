"""Offline scheduler/filesystem boundary tests for durable MSA ownership."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from test_target_msa import msa_environment

from bindocracy.config.models import ResourceConfig
from bindocracy.runs.msa import advance_target_msa, plan_target_msa


class InterruptedProcess(BaseException):
    pass


class Scheduler:
    def __init__(self, normal):
        self.normal = normal
        self.state = "RUNNING"
        self.exit_code = "0:0"
        self.marker = None
        self.journal = None
        self.submissions = 0
        self.reply = "normal"
        self.visible = True
        self.duplicate = False
        self.transport_error = False
        self.accounting_missing = False

    def __call__(self, argv, **kwargs):
        executable = Path(argv[0]).name
        if executable == "sbatch":
            self.submissions += 1
            assert "--wait" not in argv and kwargs["timeout"] == 30
            self.journal = Path(argv[-1]).with_name("preparation.json")
            intent = json.loads(self.journal.read_text())
            self.marker = next(value.split("=", 1)[1] for value in argv if value.startswith("--comment="))
            assert intent["status"] == "submitting" and intent["marker"] == self.marker
            assert intent["job_id"] is None
            result = self.normal(argv, **kwargs)
            if self.reply == "lost":
                raise subprocess.TimeoutExpired(argv, 30)
            if self.reply == "crash":
                raise InterruptedProcess()
            if self.reply == "malformed":
                return subprocess.CompletedProcess(argv, 0, "1234;foreign-cluster\n", "")
            return result
        if self.transport_error:
            raise subprocess.TimeoutExpired(argv, 30)
        if executable == "sacct" and "--jobs" in argv:
            # The acceptance ID must have reached durable storage before polling.
            assert json.loads(self.journal.read_text())["job_id"] == "1234"
            output = "" if self.accounting_missing else f"1234|{self.state}|{self.exit_code}\n"
        elif executable in {"sacct", "squeue"}:
            output = f"1234|{self.state}|{self.marker}|None|00:01\n" if self.visible else ""
            if self.duplicate and self.visible:
                output += f"1235|{self.state}|{self.marker}|None|00:01\n"
        else:
            raise AssertionError(f"Unexpected external command: {argv}")
        return subprocess.CompletedProcess(argv, 0, output, "")


@pytest.fixture
def durable(tmp_path, monkeypatch):
    environment = msa_environment(tmp_path, monkeypatch)
    target, config, cluster, _, normal = environment
    scheduler = Scheduler(normal)
    monkeypatch.setattr("bindocracy.runs.msa.subprocess.run", scheduler)
    plan = plan_target_msa(target, config=config, cluster=cluster, output=tmp_path / "target.a3m")
    return plan, scheduler, environment


def restart(plan):
    return json.loads(json.dumps(plan))


def test_running_restart_and_validated_publication(durable):
    plan, scheduler, _ = durable
    assert plan["costs"] == {"gpu_hours": 8.0, "cpu_hours": 64.0}
    assert advance_target_msa(plan)["state"] == "running"
    assert advance_target_msa(restart(plan))["state"] == "running"
    assert not Path(plan["output"]).exists()
    scheduler.state = "COMPLETED"
    outcome = advance_target_msa(restart(plan))
    assert outcome["state"] == "completed"
    assert outcome["result"]["scheduler"] == {"state": "COMPLETED", "exit_code": "0:0"}
    assert Path(plan["output"]).read_text().startswith(">query\nACDEFG\n")
    assert advance_target_msa(restart(plan))["state"] == "completed"
    assert scheduler.submissions == 1


@pytest.mark.parametrize("reply", ["lost", "crash", "malformed"])
def test_accepted_submission_with_lost_reply_reconciles(durable, reply):
    plan, scheduler, _ = durable
    scheduler.reply = reply
    if reply == "crash":
        with pytest.raises(InterruptedProcess):
            advance_target_msa(plan)
    else:
        assert advance_target_msa(plan)["state"] == "unknown"
    scheduler.state = "COMPLETED"
    completed = advance_target_msa(restart(plan))
    assert completed["state"] == "completed" and completed["result"]["job_id"] == "1234"
    assert scheduler.submissions == 1


@pytest.mark.parametrize("problem", ["absent", "duplicate", "transport"])
def test_unknown_submission_never_resubmits(durable, problem):
    plan, scheduler, _ = durable
    scheduler.reply = "lost"
    assert advance_target_msa(plan)["state"] == "unknown"
    scheduler.visible = problem != "absent"
    scheduler.duplicate = problem == "duplicate"
    scheduler.transport_error = problem == "transport"
    for _ in range(3):
        assert advance_target_msa(restart(plan))["state"] == "unknown"
    assert scheduler.submissions == 1 and not Path(plan["output"]).exists()


def test_queue_running_with_accounting_lag(durable):
    plan, scheduler, _ = durable
    scheduler.accounting_missing = True
    assert advance_target_msa(plan)["state"] == "running"
    scheduler.state = "COMPLETED"
    # A completed queue row is not successful exit evidence.
    assert advance_target_msa(plan)["state"] == "unknown"
    scheduler.accounting_missing = False
    assert advance_target_msa(plan)["state"] == "completed"
    assert scheduler.submissions == 1


@pytest.mark.parametrize("state", ["FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "PREEMPTED"])
def test_terminal_failure_preserves_outputs_and_does_not_retry(durable, state):
    plan, scheduler, _ = durable
    scheduler.state = state
    failed = advance_target_msa(plan)
    assert failed["state"] == "failed" and failed["result"]["job_id"] == "1234"
    scheduler.state = "COMPLETED"
    assert advance_target_msa(restart(plan))["state"] == "failed"
    assert scheduler.submissions == 1 and not Path(plan["output"]).exists()


def test_known_job_transport_failure_is_recoverable(durable):
    plan, scheduler, _ = durable
    scheduler.transport_error = True
    first = advance_target_msa(plan)
    assert first["state"] == "unknown" and first["result"]["job_id"] == "1234"
    scheduler.transport_error = False
    scheduler.state = "COMPLETED"
    assert advance_target_msa(restart(plan))["state"] == "completed"
    assert scheduler.submissions == 1


def test_cache_hit_costs_zero_and_never_submits(durable, tmp_path):
    plan, scheduler, environment = durable
    scheduler.state = "COMPLETED"
    advance_target_msa(plan)
    target, config, cluster, _, _ = environment
    cached = plan_target_msa(target, config=config, cluster=cluster, output=tmp_path / "alias.a3m")
    assert cached["costs"] == {"gpu_hours": 0.0, "cpu_hours": 0.0}
    assert advance_target_msa(cached)["result"]["reuse"] == "shared cache"
    assert scheduler.submissions == 1


def test_zero_cost_cache_plan_does_not_submit_if_cache_disappears(durable, tmp_path):
    plan, scheduler, environment = durable
    scheduler.state = "COMPLETED"
    completed = advance_target_msa(plan)
    target, config, cluster, _, _ = environment
    cached = plan_target_msa(target, config=config, cluster=cluster, output=tmp_path / "alias.a3m")
    entry = Path(completed["result"]["provenance"]).parent
    entry.rename(entry.with_name(entry.name + "-removed"))
    with pytest.raises(ValueError, match="unbudgeted"):
        advance_target_msa(cached)
    assert scheduler.submissions == 1


@pytest.mark.parametrize("mutation", ["source", "image", "config", "costs"])
def test_frozen_request_mutation_cannot_submit(durable, mutation):
    plan, scheduler, environment = durable
    target, config, _, _, _ = environment
    if mutation == "source":
        target.sequence_fasta.write_text(">renamed\nACDEFG\n")
    elif mutation == "image":
        config.container.write_bytes(config.container.read_bytes() + b"changed")
    elif mutation == "config":
        plan["config"]["resources"]["cpus"] = 32
    else:
        plan["costs"]["gpu_hours"] = 0
    with pytest.raises(ValueError, match="changed"):
        advance_target_msa(plan)
    assert scheduler.submissions == 0 and not Path(plan["output"]).exists()


def test_pending_allocation_prices_actual_resources(durable, tmp_path):
    plan, scheduler, environment = durable
    advance_target_msa(plan)
    target, config, cluster, _, _ = environment
    smaller = config.model_copy(update={"resources": ResourceConfig(
        gpus=1, cpus=1, memory_gb=8, walltime="00:01:00")})
    alias = plan_target_msa(target, config=smaller, cluster=cluster, output=tmp_path / "alias.a3m")
    assert alias["costs"] == plan["costs"]
    assert advance_target_msa(alias)["state"] == "running"
    assert scheduler.submissions == 1


def test_concurrent_larger_owner_requires_repriced_reservation(durable, tmp_path):
    plan, scheduler, environment = durable
    target, config, cluster, _, _ = environment
    smaller = config.model_copy(update={"resources": ResourceConfig(
        gpus=1, cpus=1, memory_gb=8, walltime="00:01:00")})
    alias = plan_target_msa(target, config=smaller, cluster=cluster, output=tmp_path / "alias.a3m")
    advance_target_msa(plan)
    with pytest.raises(ValueError, match="larger resources"):
        advance_target_msa(alias)
    assert scheduler.submissions == 1


def test_busy_output_lock_returns_running_without_resubmission(durable):
    import fcntl

    plan, scheduler, _ = durable
    scheduler.state = "COMPLETED"
    lock_path = Path(plan["output"] + ".json.lock")
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        outcome = advance_target_msa(plan)
        assert outcome["state"] == "running" and not Path(plan["output"]).exists()
    assert advance_target_msa(plan)["state"] == "completed"
    assert scheduler.submissions == 1


def test_crash_after_output_link_recovers_publication(durable, monkeypatch):
    import os

    plan, scheduler, _ = durable
    scheduler.state = "COMPLETED"
    link = os.link
    output = Path(plan["output"])

    def interrupted_link(source, destination, *args, **kwargs):
        link(source, destination, *args, **kwargs)
        if Path(destination) == output:
            raise InterruptedProcess()

    monkeypatch.setattr("bindocracy.runs.msa.os.link", interrupted_link)
    with pytest.raises(InterruptedProcess):
        advance_target_msa(plan)
    assert output.exists()
    monkeypatch.setattr("bindocracy.runs.msa.os.link", link)
    assert advance_target_msa(restart(plan))["state"] == "completed"
    receipt = json.loads(output.with_suffix(".a3m.json").read_text())
    assert receipt["status"] == "completed" and scheduler.submissions == 1
