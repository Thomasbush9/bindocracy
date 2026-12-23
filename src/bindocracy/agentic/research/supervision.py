"""Bounded, offline supervision of an existing research controller.

Only a verified token-only stop can authorize a fresh audited allowance increase.
The continuation is a separate process: expiry never cancels scientific work.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import logging
import math
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

from bindocracy.agentic.execution import state as store

from . import budget, runtime

logger = logging.getLogger(__name__)

TOKEN_REASONS = frozenset({
    'Shared token budget exhausted (in-flight provider overshoot is included)',
    'Insufficient shared tokens for another per-call reservation',
})


class NeedsReview(Exception):
    """No unattended continuation is safe."""


class WindowExpired(Exception):
    """The supervisor's bounded wait has ended, not necessarily the campaign."""


SUPERVISION_ERRORS = (NeedsReview, store.RunnerError, OSError, ValueError,
                      KeyError, TypeError, RuntimeError)


def allowance(state, increment, now):
    """Return the authorized total without changing the campaign or its ledger."""
    if type(increment) is not int or increment <= 0:
        raise ValueError('token increment must be a positive integer')
    if state['status'] != 'stopped' or state.get('reason') not in TOKEN_REASONS:
        raise NeedsReview('Stop is not an exact token-only budget stop')
    ledger = deepcopy(state['budgets'])
    totals = budget.refresh(ledger)
    limits = ledger['limits']
    if now >= state['deadline_epoch'] or now >= ledger['deadline_epoch']:
        raise NeedsReview('Original deadline reached')
    if totals['unknown_calls'] or any(c['status'] != 'completed' for c in ledger['calls']):
        raise NeedsReview('Model usage or terminal receipt is uncertain or failed')
    if any(t['status'] not in {'recorded', 'applied'} for t in state['turns']):
        raise NeedsReview('An activation is pending, uncertain, or failed')
    if state['pending_action'] is not None or any(
            a['status'] not in {'completed', 'failed', 'rejected'} for a in state['actions']):
        raise NeedsReview('Native work is pending or uncertain; never replay submissions')
    tasks = state.get('initial_tasks') or next(
        (turn['decision']['tasks'] for turn in state['turns']
         if turn['status'] == 'recorded'
         and turn.get('decision', {}).get('action') == 'delegate_parallel'), [])
    required_calls = len(tasks) if tasks else 1
    if totals['agent_calls'] + required_calls > limits['max_agent_calls']:
        raise NeedsReview('Shared model call budget cannot admit the next activation batch')
    if any(totals[key] >= limits['max_' + key] for key in ('cpu_hours', 'gpu_hours')
           if limits['max_' + key] > 0) or any(
               totals[key] > limits['max_' + key] for key in ('cpu_hours', 'gpu_hours')):
        raise NeedsReview('Shared compute budget exhausted')
    spent = totals['tokens']
    reservation = limits['tokens_per_call'] * required_calls
    previous = limits['max_tokens']
    if spent < previous and spent + reservation <= previous:
        raise NeedsReview('Ledger does not substantiate token exhaustion')
    return max(previous + increment, spent + reservation + increment)


def verify_receipts(work, state):
    calls = {call['id'] for call in state['budgets']['calls']}
    if calls != {turn['id'] for turn in state['turns']}:
        raise NeedsReview('Model ledger and activation history disagree')
    for turn in state['turns']:
        receipt = store.load_json(work / 'history' / 'turns' / turn['id'] / 'invocation.json')
        if (receipt.get('status') != 'exited' or receipt.get('exit_code') != 0
                or receipt.get('session_id') != turn['session_id']):
            raise NeedsReview('Activation has no successful matching terminal receipt')


def _remaining(until, monotonic_end):
    return min(until - time.time(), monotonic_end - time.monotonic())


@contextmanager
def idle_lock(work, until, monotonic_end):
    """Block on the actual workspace directory, interruptibly on Linux's main thread."""
    def expired(signum, frame):
        raise WindowExpired()

    descriptor = os.open(work, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    previous = signal.signal(signal.SIGALRM, expired)
    try:
        remaining = _remaining(until, monotonic_end)
        if remaining <= 0:
            raise WindowExpired()
        signal.setitimer(signal.ITIMER_REAL, remaining)
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        signal.setitimer(signal.ITIMER_REAL, 0)
        if _remaining(until, monotonic_end) <= 0:
            raise WindowExpired()
        yield descriptor
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        os.close(descriptor)


@contextmanager
def supervisor_lock(work):
    descriptor = os.open(work / 'supervision.lock', os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise NeedsReview('Another supervisor holds the supervision lock') from exc
        yield
    finally:
        os.close(descriptor)


def _snapshot(work):
    # Export only aggregate accounting and lifecycle, never native message content.
    _, state = runtime._verify(work)
    ledger = deepcopy(state['budgets'])
    return {'campaign_status': state['status'], 'campaign_reason': state.get('reason'),
            'original_deadline_epoch': state['deadline_epoch'],
            'limits': ledger['limits'], 'totals': budget.refresh(ledger)}


def emit(work, event, until, **fields):
    record = {'schema_version': 1, 'event': event, 'timestamp_epoch': time.time(),
              'supervisor_pid': os.getpid(), 'until_epoch': until, **fields}
    store.atomic_json(work / 'supervision.json', record)
    with (work / 'supervision-events.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(record, allow_nan=False, sort_keys=True) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    print('SUPERVISION_EVENT ' + json.dumps(record, allow_nan=False, sort_keys=True), flush=True)


def _checkpoint(work, event, until, **fields):
    try:
        fields['snapshot'] = _snapshot(work)
    except SUPERVISION_ERRORS as exc:
        fields['snapshot_error'] = str(exc)
    try:
        from . import report as reporting
        config, state = runtime._verify(work)
        output = work / 'supervision-checkpoint'
        output.mkdir(mode=0o700, exist_ok=True)
        fields['checkpoint_reports'] = reporting.render(work, config, state, output=output)
    except SUPERVISION_ERRORS as exc:
        fields['checkpoint_report_error'] = str(exc)
    emit(work, event, until, reporting='snapshot', unfinished=True, **fields)


def continuation(work, until, monotonic_end, increment, expected_integrity):
    """Revalidate inside runtime's own exclusive lock, closing the handoff race.

    This process-local lock decorator leaves the audited resume API untouched and
    ensures a competing controller cannot change the state between check and use.
    """
    from bindocracy.agentic import service

    original_lock = runtime.lock

    @contextmanager
    def guarded_lock(path):
        with original_lock(path) as descriptor:
            _, state = runtime._verify(path)
            if state['integrity'] != expected_integrity:
                raise NeedsReview('Campaign changed during continuation handoff')
            total = allowance(state, increment, time.time())
            verify_receipts(path, state)
            if total != requested or _remaining(until, monotonic_end) <= 0:
                raise NeedsReview('Continuation authorization expired or changed')
            yield descriptor

    _, state = runtime._verify(work)
    requested = allowance(state, increment, time.time())
    runtime.lock = guarded_lock
    try:
        service.resume(work, execute=True, max_tokens=requested)
    finally:
        runtime.lock = original_lock


def supervise(work, until, increment):
    if not math.isfinite(until) or type(increment) is not int or increment <= 0:
        raise ValueError('A finite end epoch and positive token increment are required')
    work = store.workspace_path(Path(work))
    # Match the runtime's safety requirements before creating supervisor artifacts.
    info = work.stat()
    if work.is_symlink() or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise NeedsReview('Workspace must be owned by this user and private (0700)')
    with supervisor_lock(work):
        started = time.monotonic()
        end = started + max(0, until - time.time())
        child = None
        last_progress = None
        report_attempted = False
        emit(work, 'started', until, reporting='snapshot', unfinished=True)
        try:
            metadata = store.load_json(work / 'research-metadata.json')
            bound = min(until, metadata['deadline_epoch'])
            end = min(end, started + max(0, bound - time.time()))
            while True:
                emit(work, 'waiting_for_controller', until, reporting='snapshot', unfinished=True)
                with idle_lock(work, bound, end):
                    config, state = runtime._verify(work)
                    if state['status'] == 'completed':
                        report_attempted = True
                        reports = runtime._render(work, config, state)
                        emit(work, 'completed', until, reporting='terminal', unfinished=False,
                             reports=reports, snapshot=_snapshot(work))
                        return 0
                    try:
                        total = allowance(state, increment, time.time())
                        verify_receipts(work, state)
                        progress = (len(state['budgets']['calls']),
                                    sum(c['charged_tokens'] for c in state['budgets']['calls']))
                        if progress == last_progress:
                            raise NeedsReview('No model-accounting progress after continuation')
                    except NeedsReview as exc:
                        report_attempted = True
                        reports = runtime._render(work, config, state)
                        emit(work, 'needs_review', until, reason=str(exc), reporting='terminal',
                             unfinished=True, reports=reports, snapshot=_snapshot(work))
                        return 2
                    if _remaining(bound, end) <= 0:
                        raise WindowExpired()
                    integrity = state['integrity']
                    last_progress = progress
                    emit(work, 'continuation_authorized', until, reporting='snapshot', unfinished=True,
                         previous_max_tokens=state['budgets']['limits']['max_tokens'], max_tokens=total)
                # The child rechecks the exact state and authorization under runtime.lock.
                child = subprocess.Popen([
                    sys.executable, '-m', 'bindocracy.agentic.research.supervision', '--run', str(work),
                    '--until-epoch', str(bound), '--token-increment', str(increment),
                    '--continuation-integrity', integrity, '--monotonic-end', str(end),
                ], close_fds=True, start_new_session=True)
                emit(work, 'continuation_started', until, child_pid=child.pid,
                     reporting='snapshot', unfinished=True)
                remaining = _remaining(bound, end)
                if remaining <= 0:
                    raise WindowExpired()
                try:
                    code = child.wait(timeout=remaining)
                except subprocess.TimeoutExpired:
                    raise WindowExpired() from None
                child = None
                if code:
                    raise NeedsReview('Continuation rejected or failed; no automatic retry')
        except WindowExpired:
            _checkpoint(work, 'window_expired', until,
                        child_pid=child.pid if child is not None else None,
                        reason='Supervision bound reached; controllers and native work were not cancelled')
            return 0
        except SUPERVISION_ERRORS as exc:
            logger.exception('Supervision stopped; no automatic retry')
            # A fresh runtime.report lock is nonblocking: never wait or race a live controller.
            reports = None
            report_error = str(exc) if report_attempted else None
            if not report_attempted:
                try:
                    reports = runtime.report(work).get('reports')
                except SUPERVISION_ERRORS as report_exc:
                    report_error = str(report_exc)
            _checkpoint(work, 'needs_review', until, reason=str(exc), reports=reports,
                        report_error=report_error)
            return 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--until-epoch', required=True, type=float)
    parser.add_argument('--token-increment', type=int, default=5_000_000)
    parser.add_argument('--continuation-integrity', help=argparse.SUPPRESS)
    parser.add_argument('--monotonic-end', type=float, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        if args.continuation_integrity:
            if args.monotonic_end is None:
                parser.error('Continuation requires a monotonic end')
            continuation(args.run, args.until_epoch, args.monotonic_end,
                         args.token_increment, args.continuation_integrity)
            return 0
        return supervise(args.run, args.until_epoch, args.token_increment)
    except SUPERVISION_ERRORS as exc:
        print('SUPERVISION_EVENT ' + json.dumps({'schema_version': 1, 'event': 'needs_review',
              'reason': str(exc), 'reporting': 'snapshot', 'unfinished': True}), flush=True)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
