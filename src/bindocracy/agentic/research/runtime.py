"""Durable role handoffs and event-driven native scientific execution."""
from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from copy import deepcopy
from pathlib import Path

from bindocracy.agentic.campaign.workspace import lock
from bindocracy.agentic.execution import state as store
from bindocracy.agentic.execution import transcript

from . import budget, harness, parallel
from . import config as settings

STATE_VERSION = 2
MAX_EARLY_FINISHES = 3


def _digest(value):
    return hashlib.sha256(store.json_text(value).encode('utf-8')).hexdigest()


def _save(work: Path, state: dict):
    state['updated_at'] = store.stamp()
    budget.refresh(state['budgets'])
    state.pop('integrity', None)
    state['integrity'] = _digest(state)
    store.atomic_json(work / 'state.json', state)


def _event(work: Path, kind: str, **fields):
    with (work / 'events.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps({'timestamp': store.stamp(), 'kind': kind, **fields},
                                ensure_ascii=False, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def _verify(work: Path) -> tuple[dict, dict]:
    metadata = store.load_json(work / 'research-metadata.json')
    if metadata.get('workflow') != 'research-campaign' or metadata.get('schema_version') != STATE_VERSION:
        raise store.RunnerError('Not a research v2 workspace')
    hashes = metadata.get('hashes')
    if not isinstance(hashes, dict) or 'config.json' not in hashes:
        raise store.RunnerError('Missing immutable research snapshot manifest')
    for name, expected in hashes.items():
        path = store.contained(work, name)
        if not path.is_file() or path.is_symlink() or store.digest(path) != expected:
            raise store.RunnerError(f'Immutable research input changed: {name}')
    config = store.load_json(work / 'config.json')
    state = store.load_json(work / 'state.json')
    content = {k: v for k, v in state.items() if k != 'integrity'}
    if state.get('integrity') != _digest(content):
        raise store.RunnerError('Research state integrity mismatch; no work admitted')
    limits = deepcopy(config['limits'])
    amendments = state.get('budget_amendments', [])
    if not isinstance(amendments, list):
        raise store.RunnerError('Invalid operator budget amendment history')
    for amendment in amendments:
        fields = ('timestamp', 'previous_max_tokens', 'max_tokens')
        settings.keys(amendment, fields, 'budget amendment', required=fields)
        settings.text(amendment['timestamp'], 'budget amendment timestamp')
        for field in fields[1:]:
            settings.number(amendment[field], field, integer=True)
        if (amendment['previous_max_tokens'] != limits['max_tokens']
                or amendment['max_tokens'] <= limits['max_tokens']):
            raise store.RunnerError('Operator budget amendment chain is inconsistent')
        limits['max_tokens'] = amendment['max_tokens']
    if (state.get('schema_version') != STATE_VERSION
            or state['deadline_epoch'] != metadata['deadline_epoch']
            or state['budgets']['deadline_epoch'] != metadata['deadline_epoch']
            or state['budgets']['started_epoch'] != metadata['started_epoch']
            or state['budgets']['limits'] != limits):
        raise store.RunnerError('Research original deadline or shared limits changed')
    # Only the effective in-memory view changes; original inputs stay immutable.
    config['limits'] = limits
    for source, expected in config['input_hashes'].items():
        if source == config['project']:
            continue
        path = Path(source)
        if not path.is_file() or store.digest(path) != expected:
            raise store.RunnerError(f'Original research input changed: {source}')
    if _project_identity(config) != metadata['project_identity']:
        raise store.RunnerError('Original research project identity changed')
    for revision in state['input_updates']:
        path = store.contained(work, revision['snapshot'])
        if not path.is_file() or store.digest(path) != revision['after_sha256']:
            raise store.RunnerError('Recorded project revision snapshot changed')
    return config, state


def _project_identity(config):
    project, _ = settings.load_project(Path(config['project']), validate_installation=False)
    return str(project.project_dir.resolve())


def _sync_project(work, config, state, updates=()):
    """Allow all valid native scientific settings; record every accepted project revision."""
    identity = _project_identity(config)
    metadata = store.load_json(work / 'research-metadata.json')
    if identity != metadata['project_identity']:
        raise store.RunnerError('Original research project identity changed')
    source = config['project']
    data = Path(source).read_bytes()
    observed = hashlib.sha256(data).hexdigest()
    revision = None
    if updates:
        if (not isinstance(updates, list) or len(updates) != 1
                or not isinstance(updates[0], dict)):
            raise store.RunnerError('Ambiguous native project update receipts')
        receipt = updates[0]
        if (receipt.get('path') != source
                or receipt.get('before_sha256') != state['input_hashes'][source]
                or receipt.get('after_sha256') != observed):
            raise store.RunnerError('Native project update receipt does not match sealed before/current after')
        revision = dict(receipt, action_id=state['pending_action'])
    elif observed != state['input_hashes'][source]:
        revision = {'path': source, 'before_sha256': state['input_hashes'][source],
                    'after_sha256': observed, 'kind': 'scientific-settings-revision'}
    if revision is not None:
        relative = f'history/project-revisions/{observed}.yaml'
        destination = work / relative
        if destination.exists():
            if store.digest(destination) != observed:
                raise store.RunnerError('Recorded project revision snapshot changed')
        else:
            with destination.open('xb') as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
        state['input_updates'].append(dict(revision, snapshot=relative))
    state['input_hashes'][source] = observed


def _guard(work: Path) -> dict:
    names = ['config.json', 'state.json', 'research-metadata.json', 'events.jsonl']
    return {name: store.digest(work / name) for name in names if (work / name).exists()}


def _check_guard(work: Path, before: dict):
    for name, expected in before.items():
        if not (work / name).is_file() or store.digest(work / name) != expected:
            raise store.RunnerError(f'Controller input modified during activation: {name}')
    _verify(work)


def _render(work, config, state):
    from . import report as reporting
    return reporting.render(work, config, state)


def _result(work, state, reports=None):
    result = deepcopy(state)
    result.update(work=str(work), state_path=str(work / 'state.json'),
                  events_path=str(work / 'events.jsonl'),
                  conversation_path=str(work / 'conversation.md'))
    if reports is not None:
        result['reports'] = reports
    return result


def _stop(work, config, state, status, reason):
    state.update(status=status, reason=reason)
    _save(work, state)
    _event(work, 'workflow-stop', status=status, reason=reason,
           pending_action=state['pending_action'])
    return _result(work, state, _render(work, config, state))


def _initialize(work: Path, config: dict) -> dict:
    work.mkdir(mode=0o700, parents=True, exist_ok=False)
    for relative in ('inputs', 'history', 'history/turns', 'history/sessions',
                     'history/project-revisions', 'actions', 'artifacts'):
        (work / relative).mkdir(mode=0o700)
    store.atomic_json(work / 'config.json', config)
    hashes = {'config.json': store.digest(work / 'config.json')}
    sources = {}
    for index, (source, expected) in enumerate(config['input_hashes'].items()):
        original = Path(source)
        data = original.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise store.RunnerError(f'Input changed while snapshotting: {source}')
        relative = f'inputs/{index:04d}-{original.name}'
        (work / relative).write_bytes(data)
        hashes[relative] = expected
        sources[source] = relative
    project_identity = _project_identity(config)
    now = time.time()
    ledger = budget.create(config['limits'], now)
    state = {'schema_version': STATE_VERSION, 'status': 'running', 'reason': None,
             'created_at': store.stamp(now), 'deadline_epoch': ledger['deadline_epoch'],
             'active_role': config['workflow']['coordinator'], 'roles': deepcopy(config['roles']),
             'handoffs': [], 'turns': [], 'actions': [], 'pending_action': None,
             'batches': [], 'pending_batch': None,
             'initial_tasks': deepcopy(config['workflow'].get('initial_tasks', [])),
             'next_event': {'kind': 'initial-request', 'task': config['goal']},
             'summary': None, 'budgets': ledger, 'limitations': list(harness.LIMITATIONS),
             'input_hashes': dict(config['input_hashes']), 'input_updates': []}
    store.atomic_json(work / 'research-metadata.json', {
        'workflow': 'research-campaign', 'schema_version': STATE_VERSION,
        'started_epoch': now, 'deadline_epoch': ledger['deadline_epoch'],
        'hashes': hashes, 'sources': sources, 'project_identity': project_identity,
        'runtime': store.runtime_provenance()})
    _save(work, state)
    _event(work, 'workflow-start', coordinator=state['active_role'])
    return state


def _json_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Duplicate decision key: {key}')
        result[key] = value
    return result


def decision(path: Path) -> dict:
    if path.is_symlink() or not path.is_file():
        raise ValueError('Missing regular decision.json file')
    with path.open(encoding='utf-8') as stream:
        value = json.load(stream, object_pairs_hook=_json_pairs,
                          parse_constant=lambda v: (_ for _ in ()).throw(ValueError(f'Invalid JSON {v}')))
    base = {'action', 'rationale', 'evidence'}
    additions = {'delegate': {'role', 'task'}, 'delegate_parallel': {'tasks'},
                 'create_role': {'name', 'prompt', 'documents', 'model'},
                 'native': {'command'}, 'finish': {'summary'}, 'blocked': {'summary'}}
    if not isinstance(value, dict) or not isinstance(value.get('action'), str) or value['action'] not in additions:
        raise ValueError('Decision action must be delegate, delegate_parallel, create_role, native, finish or blocked')
    fields = additions[value['action']]
    settings.keys(value, base | fields, 'decision', base | (fields - {'model'}))
    settings.text(value['rationale'], 'public rationale')
    evidence = value['evidence']
    if not isinstance(evidence, list) or any(not isinstance(v, str) or not v.strip() for v in evidence):
        raise ValueError('Decision evidence must be a list of citations/artifact paths')
    action = value['action']
    if action == 'delegate':
        settings.name(value['role'], 'delegate role')
        settings.text(value['task'], 'delegated task')
    elif action == 'delegate_parallel':
        tasks = value['tasks']
        if not isinstance(tasks, list) or not tasks:
            raise ValueError('delegate_parallel requires nonempty tasks')
        for task in tasks:
            settings.keys(task, {'role', 'task'}, 'parallel task', {'role', 'task'})
            settings.name(task['role'], 'parallel role')
            settings.text(task['task'], 'parallel task')
    elif action == 'create_role':
        settings.name(value['name'], 'new role name')
        settings.text(value['prompt'], 'new role prompt')
    elif action == 'native':
        command = value['command']
        if (not isinstance(command, list) or not command or not command[0]
                or any(not isinstance(v, str) or '\x00' in v for v in command)):
            raise ValueError('Native command must be a nonempty argv list without executable')
    else:
        settings.text(value['summary'], f'{action} summary')
        if action == 'blocked' and not evidence:
            raise ValueError('Blocked decisions require evidence of the inability to continue')
    return value


def _record_turn(work, config, state, turn, *, history_warnings=None):
    """Recover a completed receipt; never re-invoke an uncertain activation."""
    area = work / 'history' / 'turns' / turn['id']
    record_path = area / 'invocation.json'
    usage = harness.usage(work, turn['session_id'])
    turn['usage'] = usage
    if not record_path.is_file():
        usage['known'] = False
        budget.settle_call(state['budgets'], turn['id'], usage, 'unknown')
        turn.update(status='unknown', usage=usage,
                    error='Model admission has no durable terminal invocation receipt')
        _save(work, state)
        raise store.RunnerError(turn['error'])
    try:
        record = store.load_json(record_path)
        if not isinstance(record, dict):
            raise ValueError('Invocation receipt must be a mapping')  # noqa: TRY004 - invalid serialized receipt
    except (ValueError, OSError, store.RunnerError) as exc:
        usage['known'] = False
        budget.settle_call(state['budgets'], turn['id'], usage, 'unknown')
        turn.update(status='unknown', error=str(exc))
        _save(work, state)
        raise store.RunnerError(str(exc)) from exc
    warnings = transcript.export_conversation(work) if history_warnings is None else history_warnings
    if warnings:
        turn['history_warnings'] = warnings
    if record.get('session_id') != turn['session_id'] or record.get('status') != 'exited' or record.get('exit_code') != 0:
        usage['known'] = False
        budget.settle_call(state['budgets'], turn['id'], usage, 'unknown' if record.get('status') in {'reserved', 'running'} else 'failed')
        turn.update(status='failed', usage=usage, error=record.get('error', 'No successful terminal model receipt; not retrying'))
        _save(work, state)
        raise store.RunnerError(turn['error'])
    budget.settle_call(state['budgets'], turn['id'], usage, 'completed')
    turn['usage'] = usage
    try:
        turn['decision'] = decision(area / 'decision.json')
        if warnings:
            raise ValueError('Public history incomplete: ' + '; '.join(warnings))
        if not usage['known']:
            raise ValueError('Unknown native token usage; reservation retained and further activation blocked')
    except (ValueError, OSError) as exc:
        turn.update(status='failed', error=str(exc))
        _save(work, state)
        raise store.RunnerError(str(exc)) from exc
    turn['status'] = 'recorded'
    turn.pop('error', None)
    _save(work, state)
    _event(work, 'role-decision', turn=turn['id'], role=turn['role'], decision=turn['decision'], usage=usage)


def _activate(work, config, state, lock_fd):
    identifier = f'{len(state["turns"]) + 1:06d}'
    budget.reserve_call(state['budgets'], identifier, state['active_role'], time.time())
    artifacts = work / 'artifacts' / identifier
    turn = {'id': identifier, 'role': state['active_role'], 'event': deepcopy(state['next_event']),
            'session_id': str(uuid.uuid4()), 'status': 'reserved',
            'artifact_dir': str(artifacts), 'cwd': str(artifacts)}
    state['turns'].append(turn)
    state['next_event'] = None
    _save(work, state)
    artifacts.mkdir(mode=0o700, parents=True)
    before = _guard(work)
    harness.invoke(work, config, state, turn, lock_fd)
    try:
        _check_guard(work, before)
    except (ValueError, OSError, store.RunnerError) as exc:
        turn.update(status='failed', error=str(exc))
        budget.settle_call(state['budgets'], turn['id'],
                           {'known': False, 'tokens': 0, 'reason': 'Activation input integrity failed'},
                           'failed')
        _save(work, state)
        raise
    _record_turn(work, config, state, turn)


def _apply(work, config, state, turn):
    from . import actions
    value = turn['decision']
    role = turn['role']
    action = value['action']
    # A completed activation can overshoot a soft token reservation or the deadline.
    # Preserve its decision but admit no further effects after either shared limit.
    budget.check_time(state['budgets'], time.time())
    budget.check_tokens(state['budgets'])
    _sync_project(work, config, state)
    if action == 'delegate_parallel':
        return parallel.admit(work, config, state, value['tasks'], request_turn=turn)
    if action == 'blocked':
        if role != config['workflow']['coordinator'] or state['handoffs']:
            raise ValueError('Only the top-level coordinator may declare the campaign blocked; '
                             'specialists must return findings with finish')
        state.update(status='blocked', reason=value['summary'], next_event=None,
                     blocker={'turn': turn['id'], 'role': role, **value})
    elif action == 'delegate':
        target = value['role']
        if target not in state['roles'] or target == role:
            raise ValueError('Delegate must name another existing role')
        state['handoffs'].append({'from': role, 'to': target, 'task': value['task'], 'turn': turn['id']})
        state['active_role'] = target
        state['next_event'] = {'kind': 'role-request', 'from': role, 'task': value['task'],
                               'rationale': value['rationale'], 'evidence': value['evidence']}
    elif action == 'create_role':
        if not config['permissions']['create_roles']:
            raise ValueError('Role creation is not explicitly permitted')
        name = value['name']
        if name in state['roles'] or len(state['roles']) >= config['limits']['max_roles']:
            raise ValueError('Role already exists or shared max_roles limit reached')
        selected = {key: value[key] for key in ('prompt', 'documents', 'model') if key in value}
        state['roles'][name] = settings.role(selected, config['documents'], 'created role',
                                              dynamic=True, inherited=state['roles'][role])
        state['next_event'] = {'kind': 'role-created', 'name': name, 'requested_by': role}
    elif action == 'native':
        identifier = f'{len(state["actions"]) + 1:06d}'
        try:
            prepared = actions.prepare(dict(value, id=identifier), config, work)
        except actions.PreflightRejected as exc:
            rejection = {'id': identifier, 'role': role, 'turn': turn['id'],
                         'status': 'rejected', 'command': value['command'],
                         'rationale': value['rationale'], 'evidence': value['evidence'],
                         'result': {'error': str(exc), 'stage': 'preflight', 'submitted': False}}
            directory = work / 'actions' / identifier
            directory.mkdir(mode=0o700, exist_ok=True)
            store.atomic_json(directory / 'rejection.json', rejection)
            state['actions'].append(rejection)
            state['next_event'] = {'kind': 'native-rejected', 'action_id': identifier,
                                   'command': value['command'], 'result': rejection['result'],
                                   'evidence_path': str(directory / 'rejection.json')}
        else:
            if not isinstance(prepared, dict) or prepared.get('id') != identifier:
                raise ValueError('Native adapter returned inconsistent prepared identity')
            budget.reserve_compute(state['budgets'], identifier, prepared['costs'], time.time())
            state['actions'].append({'id': identifier, 'role': role, 'turn': turn['id'],
                                     'status': 'admitted', 'prepared': prepared,
                                     'rationale': value['rationale'], 'evidence': value['evidence']})
            state['pending_action'] = identifier
            state['next_event'] = None
    elif state['handoffs']:
        frame = state['handoffs'].pop()
        if frame['to'] != role:
            raise store.RunnerError('Role handoff stack is inconsistent')
        state['active_role'] = frame['from']
        state['next_event'] = {'kind': 'role-result', 'from': role, 'task': frame['task'],
                               'summary': value['summary'], 'rationale': value['rationale'],
                               'evidence': value['evidence']}
    else:
        if role != config['workflow']['coordinator']:
            raise ValueError('Only the coordinator can finish without a requesting role')
        if config['workflow'].get('completion_policy', 'agent') == 'deadline':
            rejected = state.get('early_finish_rejections', 0) + 1
            state['early_finish_rejections'] = rejected
            remaining = max(0, state['deadline_epoch'] - time.time())
            state['next_event'] = {
                'kind': 'continuation-required', 'remaining_seconds': remaining,
                'rejected_summary': value['summary'], 'rejection_count': rejected,
                'instruction': 'Time remains. Explore evidence-backed alternatives, diagnostics or useful '
                               'comparisons within the shared budgets. Use blocked with evidence if none '
                               'can proceed; do not invent success or repeat finish.',
                'rationale': value['rationale'], 'evidence': value['evidence']}
            _event(work, 'continuation-required', turn=turn['id'],
                   **{key: value for key, value in state['next_event'].items() if key != 'kind'})
            if rejected >= MAX_EARLY_FINISHES:
                state.update(status='blocked', reason='Repeated premature finish under deadline policy; '
                             'operator review required', next_event=None,
                             blocker={'turn': turn['id'], 'kind': 'premature-finish-limit'})
        else:
            state.update(status='completed', summary=value['summary'], next_event=None)
    turn['status'] = 'applied'
    _save(work, state)


def _advance(work, config, state):
    from . import actions
    pending = next(a for a in state['actions'] if a['id'] == state['pending_action'])
    budget.check_time(state['budgets'], time.time())
    pending['status'] = 'advancing'
    state['status'] = 'monitoring'
    _save(work, state)
    result = actions.advance(pending['prepared'], config, work)
    if not isinstance(result, dict) or result.get('state') not in {'running', 'completed', 'failed', 'unknown'}:
        raise store.RunnerError('Native action returned ambiguous state')
    pending.update(status=result['state'], result=result.get('result'), observation=result)
    if result.get('input_updates') and result['state'] != 'completed':
        raise store.RunnerError('Only a completed audited native action can update input registrations')
    if result['state'] in {'completed', 'failed'}:
        _sync_project(work, config, state, result.get('input_updates', ()))
        state['pending_action'] = None
        state['active_role'] = pending['role']
        state['next_event'] = {'kind': 'native-' + result['state'], 'action_id': pending['id'],
                               'result': result.get('result'), 'observation': result}
        state['status'] = 'running'
    _save(work, state)
    if result['state'] != 'running':
        _event(work, 'native-observation', action_id=pending['id'], observation=result)
    if result['state'] == 'unknown':
        raise store.RunnerError('Native action is ambiguous; ownership preserved, no new model calls or submissions')
    return result['state']


def _drive(work, config, state, lock_fd):
    try:
        # Recovery settles every member before considering another effect or budget stop.
        parallel.recover(work, config, state)
        # A durable call intent is never replayed, even if the process died before launch.
        for turn in state['turns']:
            if 'batch_id' in turn:
                continue
            # Reconcile usage or revalidate a charged decision rejected before admission.
            # This rereads the terminal receipt, never re-invokes the model or retries
            # an already admitted action. Integrity failures have no known usage.
            usage_known = turn.get('usage', {}).get('known')
            if (turn['status'] == 'reserved'
                    or (turn['status'] == 'failed'
                        and (usage_known is False
                             or (usage_known is True and 'decision' not in turn)))):
                _record_turn(work, config, state, turn)
            if turn['status'] in {'failed', 'unknown'}:
                raise store.RunnerError(turn.get('error', 'Previous activation failed; automatic retries disabled'))
        if state['status'] == 'completed':
            return _result(work, state, _render(work, config, state))
        if state.get('blocker') is not None:
            return _result(work, state, _render(work, config, state))
        while True:
            budget.check_time(state['budgets'], time.time())
            if state['pending_action'] is not None:
                native_status = _advance(work, config, state)
                if native_status == 'running':
                    time.sleep(min(config['poll_seconds'], max(0, state['deadline_epoch'] - time.time())))
                continue
            if state.get('pending_batch') is not None:
                parallel.fan_in(work, config, state)
                continue
            recorded = next((t for t in state['turns']
                             if t['status'] == 'recorded' and 'batch_id' not in t), None)
            if recorded is not None:
                try:
                    batch = _apply(work, config, state, recorded)
                    if batch is not None:
                        parallel.launch(work, config, state, batch, lock_fd)
                except ValueError as exc:
                    recorded.update(status='failed', error=str(exc))
                    _save(work, state)
                    raise
                if state['status'] == 'completed':
                    return _stop(work, config, state, 'completed', 'Coordinator finished with recorded evidence; native failures remain visible')
                if state.get('blocker') is not None:
                    return _stop(work, config, state, 'blocked', state['reason'])
                continue
            if state.get('initial_tasks'):
                _verify(work)
                _sync_project(work, config, state)
                batch = parallel.admit(work, config, state, state['initial_tasks'])
                parallel.launch(work, config, state, batch, lock_fd)
                continue
            if state['next_event'] is None:
                raise store.RunnerError('No actionable role or native terminal event; refusing a model polling call')
            _verify(work)
            _sync_project(work, config, state)
            state.update(status='running', reason=None)
            _activate(work, config, state, lock_fd)
    except budget.Exhausted as exc:
        return _stop(work, config, state, 'stopped', str(exc))
    except (ValueError, OSError, RuntimeError, store.RunnerError, KeyboardInterrupt) as exc:
        return _stop(work, config, state, 'blocked', str(exc) or 'Workflow interrupted; uncertain work is not replayed')


def run(config_path: Path, *, execute=False, work=None, on_started=None) -> dict:
    config = settings.load(Path(config_path))
    if not execute:
        return {'schema_version': STATE_VERSION, 'workflow': 'research-campaign', 'status': 'preview',
                'execute': False, 'config': config, 'limitations': list(harness.LIMITATIONS)}
    if work is None:
        work = Path(config['source_path']).parent / 'runs' / (time.strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:12])
    work = store.workspace_path(Path(work))
    state = _initialize(work, config)
    with lock(work) as lock_fd:
        _verify(work)
        if on_started is not None:
            on_started(work)
        return _drive(work, config, state, lock_fd)


def resume(work: Path, *, execute=False, max_tokens: int | None = None) -> dict:
    work = store.workspace_path(Path(work))
    with lock(work) as lock_fd:
        config, state = _verify(work)
        previous = config['limits']['max_tokens']
        if max_tokens is not None:
            settings.number(max_tokens, 'max_tokens', integer=True)
            if max_tokens < previous:
                raise ValueError('Resume can only increase the total token allowance')
        if not execute:
            result = dict(_result(work, state), execute=False, preview=True)
            if max_tokens is not None:
                result['proposed_max_tokens'] = max_tokens
            return result
        if max_tokens is not None and max_tokens > previous:
            budget.check_time(state['budgets'], time.time())
            if state['status'] == 'completed':
                raise ValueError('Completed campaigns cannot receive additional token allowance')
            amendment = {'timestamp': store.stamp(), 'previous_max_tokens': previous,
                         'max_tokens': max_tokens}
            state.setdefault('budget_amendments', []).append(amendment)
            state['budgets']['limits']['max_tokens'] = max_tokens
            config['limits']['max_tokens'] = max_tokens
            _save(work, state)
            _event(work, 'operator-budget-amendment', **amendment)
        return _drive(work, config, state, lock_fd)


def status(work: Path) -> dict:
    work = store.workspace_path(Path(work))
    # Atomic state allows read-only inspection even while another runner holds the lock.
    _, state = _verify(work)
    return _result(work, state)


def report(work: Path) -> dict:
    work = store.workspace_path(Path(work))
    with lock(work):
        config, state = _verify(work)
        return _result(work, state, _render(work, config, state))
