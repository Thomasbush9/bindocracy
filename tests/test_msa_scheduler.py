"""Allocation accounting and live-queue visibility without real scheduler calls."""
from types import SimpleNamespace

import pytest

from bindocracy.campaign.control import CampaignError
from bindocracy.runs import msa


def scheduler(monkeypatch, accounting, queue):
    def call(argv):
        response = accounting if argv[0] == "sacct" else queue
        if isinstance(response, Exception):
            raise response
        return response
    monkeypatch.setattr(msa, "_scheduler", lambda: SimpleNamespace(_call=call))


@pytest.mark.parametrize("accounting", ["", "200|UNKNOWN|\n", "200.batch|COMPLETED|0:0\n",
                                         CampaignError("accounting unavailable")])
@pytest.mark.parametrize("state", ["PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "SUSPENDED"])
def test_live_allocation_remains_active_during_accounting_gap(monkeypatch, accounting, state):
    scheduler(monkeypatch, accounting, f"200|{state}\n")
    assert msa._job_result("200") == {"state": state, "exit_code": None}


@pytest.mark.parametrize("queue", ["", "201|RUNNING\n", "200.batch|RUNNING\n",
                                   "200|COMPLETED\n", "200|FAILED\n", "200|UNKNOWN\n", "200|\n"])
def test_absent_or_terminal_queue_row_is_not_completion_evidence(monkeypatch, queue):
    scheduler(monkeypatch, "", queue)
    assert msa._job_result("200") == {"state": "UNKNOWN", "exit_code": None}


def test_accounting_completion_without_exit_code_stays_unconfirmed(monkeypatch):
    scheduler(monkeypatch, "200|COMPLETED|\n", "200|COMPLETED\n")
    assert msa._job_result("200") == {"state": "COMPLETED", "exit_code": ""}


@pytest.mark.parametrize("state,exit_code", [("COMPLETED", "0:0"), ("COMPLETED", "1:0"),
                                             ("FAILED", "1:0"), ("CANCELLED by 123", "0:15"),
                                             ("RUNNING", "0:0")])
def test_accounting_evidence_survives_queue_disappearance(monkeypatch, state, exit_code):
    scheduler(monkeypatch, f"200|{state}|{exit_code}\n", CampaignError("queue unavailable"))
    assert msa._job_result("200") == {"state": state.split()[0], "exit_code": exit_code}


@pytest.mark.parametrize("accounting,queue,error", [
    (CampaignError("accounting unavailable"), "", "accounting unavailable"),
    ("", CampaignError("queue unavailable"), "queue unavailable"),
])
def test_transport_failure_without_live_evidence_remains_an_error(monkeypatch, accounting, queue, error):
    scheduler(monkeypatch, accounting, queue)
    with pytest.raises(CampaignError, match=error):
        msa._job_result("200")
