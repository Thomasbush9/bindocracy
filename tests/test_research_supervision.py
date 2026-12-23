"""Offline supervisor safety tests: no provider, scheduler, or campaign execution."""
import fcntl
import json
import os
import subprocess
import time
from copy import deepcopy

import pytest

from bindocracy.agentic import service
from bindocracy.agentic.execution import state as store
from bindocracy.agentic.research import budget, report, runtime
from bindocracy.agentic.research import supervision as sup


@pytest.fixture
def stopped(tmp_path, monkeypatch):
    tmp_path.chmod(0o700)
    now = time.time()
    limits = {'max_agent_calls': 5, 'max_tokens': 100, 'tokens_per_call': 20,
              'max_elapsed_seconds': 1000, 'max_cpu_hours': 3, 'max_gpu_hours': 2}
    ledger = budget.create(limits, now)
    ledger['calls'] = [{'id': '000001', 'status': 'completed', 'usage_known': True,
                        'charged_tokens': 120, 'reserved_tokens': 20}]
    ledger['compute'] = [{'id': 'native', 'cpu_hours': 1, 'gpu_hours': 0}]
    budget.refresh(ledger)
    state = {'status': 'stopped', 'reason': next(r for r in sup.TOKEN_REASONS if r.startswith('Shared')),
             'deadline_epoch': ledger['deadline_epoch'], 'budgets': ledger,
             'turns': [{'id': '000001', 'session_id': 'session', 'status': 'recorded'}],
             'pending_action': None, 'actions': [], 'integrity': 'original'}
    area = tmp_path / 'history' / 'turns' / '000001'
    area.mkdir(parents=True)
    store.atomic_json(area / 'invocation.json', {'status': 'exited', 'exit_code': 0, 'session_id': 'session'})
    store.atomic_json(tmp_path / 'research-metadata.json', {'deadline_epoch': ledger['deadline_epoch']})
    monkeypatch.setattr(runtime, '_verify', lambda work: ({'limits': state['budgets']['limits']}, deepcopy(state)))
    monkeypatch.setattr(runtime, '_render', lambda *args: {'REPORT.html': 'offline-report'})
    monkeypatch.setattr(report, 'render', lambda work, config, state, *, output:
                        {'REPORT.html': str(output / 'REPORT.html')})
    return tmp_path, state


@pytest.mark.parametrize('spent,reason,expected', [
    (120, 'Shared token budget exhausted (in-flight provider overshoot is included)', 1140),
    (90, 'Insufficient shared tokens for another per-call reservation', 1110),
])
def test_allowance_covers_reservation_and_overshoot_without_mutation(stopped, spent, reason, expected):
    _, state = stopped
    state['reason'] = reason
    state['budgets']['calls'][0]['charged_tokens'] = spent
    before = deepcopy(state)
    assert sup.allowance(state, 1000, time.time()) == expected
    assert state == before  # Includes original deadline, compute, usage and every limit.


@pytest.mark.parametrize('initial', [True, False])
def test_allowance_covers_entire_unadmitted_batch_without_mutation(stopped, initial):
    _, state = stopped
    tasks = [{'role': role, 'task': 'Independent investigation.'}
             for role in ('target', 'methods', 'tools')]
    if initial:
        state['initial_tasks'] = tasks
    else:
        state['turns'][0]['decision'] = {'action': 'delegate_parallel', 'tasks': tasks}
    state['reason'] = 'Insufficient shared tokens for another per-call reservation'
    state['budgets']['calls'][0]['charged_tokens'] = 70
    before = deepcopy(state)
    assert sup.allowance(state, 10, time.time()) == 140
    assert state == before
    state['budgets']['limits']['max_agent_calls'] = 3
    with pytest.raises(sup.NeedsReview, match='model call budget'):
        sup.allowance(state, 10, time.time())


def test_applied_batch_is_not_reserved_again_by_supervision(stopped):
    _, state = stopped
    state['turns'][0].update(status='applied', decision={
        'action': 'delegate_parallel',
        'tasks': [{'role': 'methods', 'task': 'Already completed.'},
                  {'role': 'target', 'task': 'Already completed.'}],
    })
    assert sup.allowance(state, 10, time.time()) == 150


@pytest.mark.parametrize('change', [
    lambda s: s.update(status='blocked'),
    lambda s: s.update(reason='Provider failed'),
    lambda s: s.update(reason='Shared token budget exhausted'),
    lambda s: s['budgets']['calls'][0].update(usage_known=False),
    lambda s: s['budgets']['calls'][0].update(status='failed'),
    lambda s: s['turns'][0].update(status='failed'),
    lambda s: s['turns'][0].update(status='reserved'),
    lambda s: s.update(pending_action='submission'),
    lambda s: s['actions'].append({'status': 'unknown'}),
    lambda s: s['budgets']['limits'].update(max_agent_calls=1),
    lambda s: s['budgets']['limits'].update(max_cpu_hours=1),
    lambda s: s.update(deadline_epoch=0),
    lambda s: s['budgets']['calls'][0].update(charged_tokens=10),
])
def test_non_token_or_uncertain_work_is_never_resumed(stopped, monkeypatch, change):
    work, state = stopped
    change(state)
    monkeypatch.setattr(subprocess, 'Popen', lambda *a, **k: pytest.fail('must not launch continuation'))
    assert sup.supervise(work, time.time() + 5, 1000) == 2
    event = json.loads((work / 'supervision.json').read_text())
    assert event['event'] == 'needs_review'
    assert event['unfinished'] is True


def test_failed_receipt_blocks_even_known_ledger(stopped, monkeypatch):
    work, _ = stopped
    store.atomic_json(work / 'history/turns/000001/invocation.json',
                      {'status': 'exited', 'exit_code': 1, 'session_id': 'session'})
    monkeypatch.setattr(subprocess, 'Popen', lambda *a, **k: pytest.fail('failed receipt replay'))
    assert sup.supervise(work, time.time() + 5, 1000) == 2
    assert 'terminal receipt' in json.loads((work / 'supervision.json').read_text())['reason']


def test_duplicate_supervisor_does_not_touch_audit(stopped):
    work, _ = stopped
    with sup.supervisor_lock(work), pytest.raises(sup.NeedsReview, match='Another supervisor'):
        sup.supervise(work, time.time() + 1, 1000)
    assert not (work / 'supervision.json').exists()


def test_live_controller_wait_is_bounded_without_resume(stopped, monkeypatch):
    work, _ = stopped
    monkeypatch.setattr(subprocess, 'Popen', lambda *a, **k: pytest.fail('live controller replay'))
    fd = os.open(work, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        assert sup.supervise(work, time.time() + 0.03, 1000) == 0
        # Supervisor timeout must not unlock the controller's independent descriptor.
        with pytest.raises(store.RunnerError, match='Another runner'), runtime.lock(work):
            pass
    finally:
        os.close(fd)
    event = json.loads((work / 'supervision.json').read_text())
    assert (event['event'], event['reporting'], event['unfinished']) == ('window_expired', 'snapshot', True)
    assert not (work / 'REPORT.html').exists()
    assert event['checkpoint_reports']['REPORT.html'] == str(work / 'supervision-checkpoint/REPORT.html')


def test_already_expired_never_starts_model(stopped, monkeypatch):
    work, _ = stopped
    monkeypatch.setattr(subprocess, 'Popen', lambda *a, **k: pytest.fail('expired launch'))
    assert sup.supervise(work, time.time() - 1, 1000) == 0


def test_completed_renders_terminal_report(stopped, monkeypatch):
    work, state = stopped
    state['status'] = 'completed'
    monkeypatch.setattr(subprocess, 'Popen', lambda *a, **k: pytest.fail('completed launch'))
    assert sup.supervise(work, time.time() + 5, 1000) == 0
    event = json.loads((work / 'supervision.json').read_text())
    assert (event['event'], event['reporting'], event['unfinished']) == ('completed', 'terminal', False)


def test_active_continuation_is_not_cancelled_on_expiry(stopped, monkeypatch):
    work, _ = stopped
    class Child:
        pid = 123
        def wait(self, timeout):
            raise subprocess.TimeoutExpired('offline', timeout)
    monkeypatch.setattr(subprocess, 'Popen', lambda *a, **k: Child())
    assert sup.supervise(work, time.time() + 5, 1000) == 0
    event = json.loads((work / 'supervision.json').read_text())
    assert event['event'] == 'window_expired'
    assert event['child_pid'] == 123
    assert event['unfinished'] is True


def test_no_accounting_progress_has_finite_stop(stopped, monkeypatch):
    work, _ = stopped
    launches = []
    class Child:
        pid = 123
        def wait(self, timeout):
            return 0
    def launch(*args, **kwargs):
        launches.append(args)
        return Child()
    monkeypatch.setattr(subprocess, 'Popen', launch)
    assert sup.supervise(work, time.time() + 5, 1000) == 2
    assert len(launches) == 1
    assert 'No model-accounting progress' in json.loads((work / 'supervision.json').read_text())['reason']


@pytest.mark.parametrize('mode', ['expired', 'changed', 'locked', 'valid'])
def test_continuation_revalidates_under_runtime_lock(stopped, monkeypatch, mode):
    work, state = stopped
    original = runtime.lock
    admitted = []
    def resume(path, *, execute, max_tokens):
        assert execute
        with runtime.lock(path):
            admitted.append(max_tokens)
    monkeypatch.setattr(service, 'resume', resume)
    fd = None
    if mode == 'locked':
        fd = os.open(work, os.O_RDONLY | os.O_DIRECTORY)
        fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        args = (work, time.time() + (-1 if mode == 'expired' else 5),
                time.monotonic() + 5, 1000, 'changed' if mode == 'changed' else state['integrity'])
        if mode == 'valid':
            sup.continuation(*args)
            assert admitted == [1140]
        else:
            with pytest.raises((sup.NeedsReview, store.RunnerError)):
                sup.continuation(*args)
            assert admitted == []
        assert runtime.lock is original
    finally:
        if fd is not None:
            os.close(fd)


def test_monotonic_expiry_survives_wall_clock_rollback(monkeypatch):
    monkeypatch.setattr(time, 'time', lambda: 1)
    monkeypatch.setattr(time, 'monotonic', lambda: 100)
    assert sup._remaining(1000, 99) < 0


def test_report_failure_is_explicit_and_not_retried(stopped, monkeypatch):
    work, state = stopped
    state['reason'] = 'Provider failed'
    attempts = []
    def broken(*args):
        attempts.append(1)
        raise OSError('report unavailable')
    monkeypatch.setattr(runtime, '_render', broken)
    assert sup.supervise(work, time.time() + 5, 1000) == 2
    assert json.loads((work / 'supervision.json').read_text())['report_error'] == 'report unavailable'
    assert len(attempts) == 1


def test_original_deadline_bounds_controller_wait(stopped):
    work, state = stopped
    state['deadline_epoch'] = time.time() + 0.03
    state['budgets']['deadline_epoch'] = state['deadline_epoch']
    store.atomic_json(work / 'research-metadata.json', {'deadline_epoch': state['deadline_epoch']})
    fd = os.open(work, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        assert sup.supervise(work, time.time() + 1000, 1000) == 0
    finally:
        os.close(fd)
    assert json.loads((work / 'supervision.json').read_text())['event'] == 'window_expired'


def test_audited_resume_changes_only_token_allowance(stopped, monkeypatch):
    work, state = stopped
    before = deepcopy(state)
    monkeypatch.setattr(service, 'resume', runtime.resume)
    monkeypatch.setattr(runtime, '_drive', lambda work, config, state, fd: state)
    sup.continuation(work, time.time() + 5, time.monotonic() + 5, 1000, state['integrity'])
    after = store.load_json(work / 'state.json')
    assert after['budgets']['limits']['max_tokens'] == 1140
    assert after['budget_amendments'][0]['previous_max_tokens'] == 100
    assert after['budget_amendments'][0]['max_tokens'] == 1140
    assert after['deadline_epoch'] == before['deadline_epoch']
    expected = deepcopy(before['budgets'])
    expected['limits']['max_tokens'] = 1140
    assert after['budgets'] == expected
    for key in ('turns', 'actions', 'pending_action'):
        assert after[key] == before[key]
    event = json.loads((work / 'events.jsonl').read_text())
    assert event['kind'] == 'operator-budget-amendment'


def test_child_failure_is_never_retried(stopped, monkeypatch):
    work, _ = stopped
    launches = []
    class Child:
        pid = 123
        def wait(self, timeout):
            return 2
    def launch(*args, **kwargs):
        launches.append(1)
        return Child()
    monkeypatch.setattr(subprocess, 'Popen', launch)
    assert sup.supervise(work, time.time() + 5, 1000) == 2
    assert launches == [1]
    assert json.loads((work / 'supervision.json').read_text())['event'] == 'needs_review'
