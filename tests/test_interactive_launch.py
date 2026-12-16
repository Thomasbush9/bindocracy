from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from bindocracy.campaign import run_cli
from bindocracy.cli import app


def test_missing_campaign_points_to_hyphenated_creation_command(tmp_path, monkeypatch):
    monkeypatch.setattr(run_cli, "can_prompt", lambda: True)
    result = CliRunner().invoke(app, ["campaign", "run", str(tmp_path)])
    assert result.exit_code == 2
    assert "bindocracy new-campaign" in result.stderr
    assert not list(tmp_path.iterdir())


def test_machine_mode_never_requests_an_allocation(tmp_path):
    result = CliRunner().invoke(app, ["--json", "campaign", "run", str(tmp_path)], input="y\n")
    assert result.exit_code == 2
    assert '"code": "validation_error"' in result.stderr
    assert "interactive terminal" in result.stderr
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("answer,approved", [("\n", []), ("y\n", ["reviewed"])])
def test_confirmation_binds_to_displayed_plan(tmp_path, monkeypatch, answer, approved):
    for name in ("index.yaml", "site.yaml"):
        (tmp_path / name).touch()
    site = SimpleNamespace(controller=SimpleNamespace(account="lab", partition="test"), latency_wait=0)
    monkeypatch.setattr(run_cli, "can_prompt", lambda: True)
    monkeypatch.setattr(run_cli, "load_yaml", lambda *_: site)
    def publish(*_, **__):
        (tmp_path / "plan").mkdir()
        (tmp_path / "plan/plan.json").touch()

    monkeypatch.setattr(run_cli, "_compute", publish)
    monkeypatch.setattr(run_cli, "load_plan", lambda _: {"digest": "reviewed"})
    monkeypatch.setattr(run_cli, "workload_summary", lambda _: "Worker: lab/test")
    approvals = []

    def submit(_, digest):
        approvals.append(digest)
        return {"state": "active"}

    monkeypatch.setattr(run_cli.control, "submit", submit)
    result = CliRunner().invoke(app, ["campaign", "run", str(tmp_path)], input=answer)
    assert result.exit_code == 0, result.output
    assert result.output.index("Worker: lab/test") < result.output.index("Submit this plan?")
    assert approvals == approved


def test_uncertain_previous_attempt_cannot_be_relaunched(tmp_path, monkeypatch):
    (tmp_path / "plan").mkdir()
    (tmp_path / "plan/plan.json").touch()
    monkeypatch.setattr(run_cli, "can_prompt", lambda: True)
    monkeypatch.setattr(run_cli.control, "status", lambda _: {"attempts": [1], "state": "unknown"})
    result = CliRunner().invoke(app, ["campaign", "run", str(tmp_path)], input="y\n")
    assert result.exit_code == 2
    assert "No new campaign job submitted" in result.output
    assert "campaign status" in result.output
    assert "Submit this plan?" not in result.output
