"""Public CLI acceptance with offline native-session and scientific-execution fixtures."""
from pathlib import Path
import json
from unittest.mock import patch
import uuid

import pytest
from typer.testing import CliRunner

from bindocracy.agentic import service
from bindocracy.agentic.bundle import roles
from bindocracy.agentic.campaign import orchestrator, planner
from bindocracy.agentic.document import settings
from bindocracy.agentic.execution import state as store, transcript
from bindocracy.cli import app
import test_agent_bundle as fixtures


def invoke(*args):
    return CliRunner().invoke(app, ['--json', 'agent', *map(str, args)])


def result_of(result):
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload['ok'] is True
    return payload['result']


@pytest.fixture
def relay():
    fixture = fixtures.BundleRelayTests()
    fixture.setUp()
    try:
        yield fixture
    finally:
        fixture.doCleanups()


@pytest.fixture
def adaptive():
    fixture = fixtures.BundleCampaignTests()
    fixture.setUp()
    child = fixture.fixture

    def record(area, text, status='exited'):
        session = str(uuid.uuid4())
        number = len(list((area / 'history/turns').iterdir())) + 1
        turn = area / 'history/turns' / f'{number:04d}'
        turn.mkdir()
        value = {'session_id': session, 'status': status, 'exit_code': 0 if status == 'exited' else 1}
        store.atomic_json(turn / 'invocation.json', value)
        messages = [
            {'type': 'session', 'id': session},
            {'type': 'message', 'id': 'public', 'message': {'role': 'assistant', 'content': text}},
        ]
        (area / 'history/sessions' / (session + '.jsonl')).write_text(
            ''.join(json.dumps(message) + '\n' for message in messages))
        transcript.export_conversation(area)
        return value

    child.record = record

    def charge(callback):
        # These execution fixtures replace the harness; retain real durable accounting
        # so the public resume test exercises spent reservations, not an empty ledger.
        def charged(area, metadata, *args, **kwargs):
            result = callback(area, metadata, *args, **kwargs)
            path = max((area / 'history/turns').glob('*/invocation.json'))
            record = store.load_json(path)
            with roles.reserve(area, metadata, path, record['session_id']) as (number, _):
                record.update(agent_call=number, agent_role=metadata['agent_role'],
                              agent_runtime=metadata['agent_runtime'])
                store.atomic_json(path, record)
            return result
        return charged

    try:
        with patch.object(planner.harness, 'invoke', side_effect=charge(child.invoke)), \
             patch.object(orchestrator.supervisor, 'run_loop', side_effect=charge(child.execute_round)), \
             patch.object(service.shutil, 'which', return_value='/offline/fixture'):
            yield fixture
    finally:
        fixture.doCleanups()


def files(work):
    return {path.relative_to(work): path.read_bytes() for path in work.rglob('*') if path.is_file()}


def test_public_run_preview_creates_nothing_and_does_not_probe_executables(relay):
    before = files(relay.fixture.root)
    preview = result_of(invoke('run', '--config', relay.path))
    assert preview['action'] == 'preview' and preview['writes'] is False
    assert preview['gpu_jobs'] == 0
    assert preview['roles']['researcher']['model'] == 'fixture-literature'
    assert Path(preview['work']).parent == relay.path.parent / 'runs'
    assert preview['tentative_run_path'] is True
    assert files(relay.fixture.root) == before
    assert not (relay.path.parent / 'runs').exists()
    relay.fixture.process.assert_not_called()
    relay.fixture.which.assert_not_called()


def test_public_run_status_and_offline_report_preserve_evidence(relay):
    outcome = result_of(invoke('run', '--config', relay.path, '--execute'))
    work = Path(outcome['run'])
    assert outcome['result']['status'] == 'passed'
    assert outcome['result']['agent_calls'] == 3
    assert work.stat().st_mode & 0o777 == 0o700
    assert 'REPORT.html' in outcome['deliverables']
    before = files(work)
    with settings.lock(work), roles._budget_lock(work):
        saved = result_of(invoke('status', '--run', work))
    assert saved['status'] == 'passed' and saved['agent_calls'] == 3
    assert saved['live_probe'] is False and saved['writes'] is False
    assert files(work) == before
    for name in ('conversation.md', 'conversation.jsonl', 'REPORT.html'):
        (work / name).unlink()
    reported = result_of(invoke('report', '--run', work))
    assert reported['model_calls'] == reported['jobs_submitted'] == 0
    for name in ('conversation.md', 'conversation.jsonl'):
        assert (work / name).read_bytes() == before[Path(name)]
    assert '<h2>PASSED</h2>' in (work / 'REPORT.html').read_text()
    assert 'PRIVATE_FIXTURE' not in (work / 'conversation.md').read_text()
    assert len(relay.fixture.calls) == 3
    refused = invoke('resume', '--run', work)
    assert refused.exit_code == 2
    assert 'cannot resume' in json.loads(refused.stderr)['error']['message']
    assert len(relay.fixture.calls) == 3


def test_repeated_runs_get_separate_directories_and_budgets(relay):
    first = result_of(invoke('run', '--config', relay.path, '--execute'))
    original = files(Path(first['run']))
    second = result_of(invoke('run', '--config', relay.path, '--execute'))
    assert first['run'] != second['run']
    assert files(Path(first['run'])) == original
    assert len(relay.fixture.calls) == 6
    assert len(roles.read_budget(Path(second['run']))['calls']) == 3


def test_malformed_config_is_a_structured_error_before_any_execution(relay):
    relay.spec['roles']['coordinator']['tools'] = ['bash']
    relay.save()
    refused = invoke('run', '--config', relay.path, '--execute')
    assert refused.exit_code == 2 and not refused.stdout
    error = json.loads(refused.stderr)
    assert error['ok'] is False and error['error']['code'] == 'agent_run_error'
    assert not (relay.path.parent / 'runs').exists()
    relay.fixture.process.assert_not_called()
    relay.fixture.which.assert_not_called()


def test_changed_frozen_input_blocks_public_report(relay):
    outcome = result_of(invoke('run', '--config', relay.path, '--execute'))
    work = Path(outcome['run'])
    prompt = work / 'bundle/roles/coordinator.md'
    prompt.chmod(0o600)
    prompt.write_text('An unreviewed replacement prompt')
    refused = invoke('report', '--run', work)
    assert refused.exit_code == 2
    assert 'snapshot changed' in json.loads(refused.stderr)['error']['message']
    assert len(relay.fixture.calls) == 3


def test_adaptive_resume_uses_frozen_inputs_and_original_reservations(adaptive):
    child = adaptive.fixture
    child.fail_round = True
    interrupted = invoke('run', '--config', adaptive.path, '--execute')
    assert interrupted.exit_code == 1, interrupted.output
    outcome = json.loads(interrupted.stdout)['result']
    work = Path(outcome['run'])
    assert outcome['result']['status'] == 'resumable'
    saved_budget = roles.read_budget(work)
    assert len(saved_budget['calls']) == 2
    original_deadline = outcome['result']['deadline_epoch']
    adaptive.path.unlink()
    child.config_path.write_text('{}')
    before = files(work)
    preview = result_of(invoke('resume', '--run', work))
    assert preview['resume'] is True and preview['agent_calls'] == 2
    assert preview['deadline_epoch'] == original_deadline
    assert files(work) == before
    child.fail_round = False
    child.round_scores = [0.8, 0.81]
    completed = result_of(invoke('resume', '--run', work, '--execute'))
    assert completed['result']['status'] == 'goal_reached'
    assert completed['result']['reserved_new_candidates'] == 20
    assert completed['result']['deadline_epoch'] == original_deadline
    assert child.executions[0][0] == child.executions[1][0]
    assert child.executions[1][1] is True
    assert roles.read_budget(work)['calls'][:2] == saved_budget['calls']
    calls = len(child.activations), len(child.executions)
    before = files(work)
    with patch.object(service.shutil, 'which', side_effect=AssertionError('Terminal resume must not probe tools')):
        finished = result_of(invoke('resume', '--run', work, '--execute'))
    assert finished['result'] == completed['result']
    assert (len(child.activations), len(child.executions)) == calls
    assert files(work) == before
    assert result_of(invoke('status', '--run', work))['reserved_new_candidates'] == 20
    assert result_of(invoke('report', '--run', work))['model_calls'] == 0
