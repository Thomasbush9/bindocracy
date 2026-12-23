"""Controller-owned atomic admission, bounded fan-out and receipt-only recovery.

Workers receive private state snapshots and write only their own turn/session/artifacts.
The controller waits for every invocation, then settles all receipts before any effects.
A saved admission is never a license to launch on resume: uncertain calls stay reserved.
"""
from __future__ import annotations

import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

from bindocracy.agentic.execution import state as store
from bindocracy.agentic.execution import transcript

from . import budget, harness
from . import config as settings

ERRORS = (ValueError, OSError, RuntimeError, store.RunnerError)
INTERRUPTIONS = (*ERRORS, KeyboardInterrupt)


def _protected(work, config):
    """Detect immutable input and shared scientific-setting changes, not sandbox access."""
    metadata = store.load_json(work / 'research-metadata.json')
    paths = {Path(source) for source in config['input_hashes']}
    paths.update(work / name for name in metadata['hashes'])
    paths.add(work / 'research-metadata.json')
    # Campaign/experiment authoring stores scientific settings in YAML. Exclude this
    # workspace if it lives inside the campaign: its own scoped artifacts are writable.
    paths.update(path for path in Path(config['campaign']).rglob('*')
                 if path.suffix in {'.yaml', '.yml'} and not path.is_relative_to(work))
    result = {}
    for path in sorted(paths):
        if path.is_symlink() or not path.is_file():
            raise store.RunnerError(f'Protected parallel input is not a regular file: {path}')
        result[str(path)] = store.digest(path)
    return result


def _members(state, batch):
    turns = {turn['id']: turn for turn in state['turns'] if turn.get('batch_id') == batch['id']}
    if set(turns) != set(batch['turns']) or len(turns) != len(batch['turns']):
        raise store.RunnerError('Parallel batch membership is inconsistent')
    return [turns[identifier] for identifier in batch['turns']]


def admit(work, config, state, tasks, *, request_turn=None):
    """Persist the complete batch and all reservations before any invocation can start."""
    from . import runtime
    if state.get('pending_batch') is not None or state['pending_action'] is not None:
        raise store.RunnerError('Cannot admit a parallel batch while model/native work is pending')
    requester = state['active_role']
    settings.parallel_tasks(tasks, state['roles'], config['workflow']['coordinator'],
                            config['workflow'].get('max_parallel_roles', 1), requester=requester)
    protected = _protected(work, config)
    batch_id = f'{len(state.get("batches", [])) + 1:06d}'
    turns = []
    for index, task in enumerate(tasks, len(state['turns']) + 1):
        identifier = f'{index:06d}'
        artifacts = work / 'artifacts' / identifier
        event = {'kind': 'parallel-request', 'batch_id': batch_id,
                 'from': requester, 'task': task['task']}
        if request_turn is not None:
            event.update({key: request_turn['decision'][key] for key in ('rationale', 'evidence')})
        turns.append({'id': identifier, 'role': task['role'], 'event': event,
                      'session_id': str(uuid.uuid4()), 'status': 'reserved', 'batch_id': batch_id,
                      'artifact_dir': str(artifacts), 'cwd': str(artifacts)})
    budget.reserve_calls(state['budgets'], [(turn['id'], turn['role']) for turn in turns], time.time())
    batch = {'id': batch_id, 'requester': requester,
             'request_turn': request_turn['id'] if request_turn is not None else None,
             'status': 'reserved', 'turns': [turn['id'] for turn in turns],
             'protected_inputs': protected, 'guard_checked': False}
    state.setdefault('batches', []).append(batch)
    state['turns'].extend(turns)
    state.update(pending_batch=batch_id, next_event=None)
    if request_turn is None:
        state['initial_tasks'] = []
    else:
        request_turn['status'] = 'applied'
    runtime._save(work, state)
    return batch


def launch(work, config, state, batch, lock_fd):
    """Launch only a just-admitted batch, never a recovered admission."""
    from . import runtime
    members = _members(state, batch)
    before = runtime._guard(work)
    futures = {}
    interruption = None
    try:
        for turn in members:
            Path(turn['artifact_dir']).mkdir(mode=0o700, parents=True)
        with ThreadPoolExecutor(max_workers=len(members), thread_name_prefix='research-role') as executor:
            for turn in members:
                # No mutable controller state or ledger is shared with an invocation.
                snapshot = deepcopy(state)
                selected = next(item for item in snapshot['turns'] if item['id'] == turn['id'])
                future = executor.submit(harness.invoke, work, deepcopy(config), snapshot, selected, lock_fd)
                futures[future] = turn['id']
            # Executor shutdown waits on completion, not model-generated polling.
    except INTERRUPTIONS as exc:
        # Deliberately retain every admitted receipt even when invocation code fails.
        interruption = exc
    launch_errors = {}
    for future, identifier in futures.items():
        try:
            future.result()
        except INTERRUPTIONS as exc:
            launch_errors[identifier] = str(exc) or 'Invocation interrupted'
    if launch_errors:
        batch['launch_errors'] = launch_errors
    try:
        runtime._check_guard(work, before)
    except ERRORS as exc:
        batch['integrity_error'] = str(exc)
    # Even a failed/unknown member or integrity violation cannot skip another receipt.
    recover(work, config, state)
    if interruption is not None:
        raise store.RunnerError(str(interruption) or 'Parallel activation interrupted') from interruption


def _publish(work, state, batch):
    """Idempotently deliver the durable fan-in to the append-only public event log."""
    from . import runtime
    if batch.get('fan_in_logged'):
        return
    found = False
    with (work / 'events.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if (isinstance(event, dict) and event.get('kind') == 'parallel-results'
                    and event.get('batch_id') == batch['id']):
                found = True
                break
    if not found:
        runtime._event(work, 'parallel-results', **{key: value for key, value in batch['result'].items()
                                                   if key != 'kind'})
    batch['fan_in_logged'] = True
    runtime._save(work, state)


def recover(work, config, state):
    """Reconcile every member from existing receipts only; never replay provider calls."""
    from . import runtime
    for batch in state.get('batches', []):
        if batch['status'] == 'applied':
            _publish(work, state, batch)
    identifier = state.get('pending_batch')
    if identifier is None:
        return
    batch = next(batch for batch in state['batches'] if batch['id'] == identifier)
    members = _members(state, batch)
    if not batch['guard_checked']:
        try:
            if _protected(work, config) != batch['protected_inputs']:
                raise store.RunnerError('Protected shared input modified during parallel batch')
        except ERRORS as exc:
            batch['integrity_error'] = str(exc)
        batch['guard_checked'] = True
        runtime._save(work, state)
    errors = []
    for turn in members:
        if turn['status'] in {'reserved', 'unknown'} or (
                turn['status'] == 'failed' and not turn.get('usage', {}).get('known', False)):
            try:
                runtime._record_turn(work, config, state, turn, history_warnings=[])
            except ERRORS as exc:
                # Receipt/decoder failures are explicit unknowns, never a reason
                # to abandon accounting/history for the remaining batch members.
                if turn['status'] not in {'failed', 'unknown'}:
                    usage = {**turn.get('usage', {}), 'known': False, 'reason': str(exc)}
                    budget.settle_call(state['budgets'], turn['id'], usage, 'unknown')
                    turn.update(status='unknown', usage=usage, error=str(exc))
        if turn['status'] == 'recorded' and turn['decision']['action'] != 'finish':
            turn.update(status='failed', error='Parallel specialists may only finish findings; '
                        'native, delegation, role mutation and campaign-stop decisions are forbidden')
        if turn['status'] != 'recorded':
            errors.append(f'{turn["role"]} ({turn["id"]}): {turn.get("error", "incomplete receipt")}')
    try:
        warnings = transcript.export_conversation(work)
    except ERRORS as exc:
        warnings = [str(exc)]
    batch['history_warnings'] = warnings
    if warnings:
        errors.append('Public history incomplete: ' + '; '.join(warnings))
    if batch.get('integrity_error'):
        errors.append(batch['integrity_error'])
    batch['status'] = 'failed' if errors else 'recorded'
    batch['errors'] = errors
    runtime._save(work, state)
    if errors:
        raise store.RunnerError('Parallel batch incomplete; no fan-in or new effects: ' + '; '.join(errors))


def fan_in(work, config, state):
    """Apply exactly one complete batch result to its requester after shared-cap checks."""
    from . import runtime
    batch = next(batch for batch in state['batches'] if batch['id'] == state['pending_batch'])
    if batch['status'] != 'recorded':
        raise store.RunnerError('Parallel batch has no complete, safe findings')
    budget.check_time(state['budgets'], time.time())
    budget.check_tokens(state['budgets'])
    results = []
    for turn in _members(state, batch):
        value = turn['decision']
        results.append({'role': turn['role'], 'task': turn['event']['task'], 'turn': turn['id'],
                        'summary': value['summary'], 'rationale': value['rationale'],
                        'evidence': value['evidence'], 'artifact_dir': turn['artifact_dir'],
                        'decision_path': str(work / 'history' / 'turns' / turn['id'] / 'decision.json')})
        turn['status'] = 'applied'
    event = {'kind': 'parallel-results', 'batch_id': batch['id'],
             'requester': batch['requester'], 'results': results}
    batch.update(status='applied', result=event)
    state.update(pending_batch=None, active_role=batch['requester'], next_event=event,
                 status='running', reason=None)
    runtime._save(work, state)
    _publish(work, state, batch)
