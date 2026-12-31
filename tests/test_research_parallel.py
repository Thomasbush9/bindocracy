"""Deterministic offline parallel research tests; no model, executable or scheduler calls."""
import json
import threading
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from test_research_runtime import bundle as bundle  # noqa: PLC0414 - shared pytest fixture
from test_research_runtime import fake_model, native, response, update

from bindocracy.agentic.execution import state as store
from bindocracy.agentic.execution import transcript
from bindocracy.agentic.research import actions, budget, config, harness, parallel, runtime


@pytest.fixture
def discovery(bundle):
    path, data = bundle
    data['roles']['methods'] = {'prompt': 'role.txt', 'documents': ['reference']}
    update(bundle, workflow=data['workflow'] | {
        'max_parallel_roles': 2,
        'initial_tasks': [{'role': 'methods', 'task': 'Use reference to propose a controlled comparison.'},
                          {'role': 'statistician', 'task': 'Assess uncertainty independently.'}]})
    return path, data


def receipt(work, turn, value=None, *, tokens=20, known=True, status='exited', terminal=True):
    area = work / 'history' / 'turns' / turn['id']
    area.mkdir(exist_ok=True)
    store.atomic_json(area / 'decision.json', response() if value is None else value)
    if terminal:
        store.atomic_json(area / 'invocation.json', {
            'session_id': turn['session_id'], 'status': status,
            'exit_code': 0 if status == 'exited' else 1})
    message = {'role': 'assistant', 'content': [
        {'type': 'thinking', 'thinking': 'PRIVATE PARALLEL SENTINEL'},
        {'type': 'text', 'text': f'Public findings from {turn["role"]}.'}], 'stopReason': 'stop'}
    if known:
        message['usage'] = {'input': tokens // 2, 'output': tokens - tokens // 2,
                            'cacheRead': 0, 'cacheWrite': 0, 'totalTokens': tokens}
    entries = [{'type': 'session', 'id': turn['session_id']},
               {'type': 'message', 'id': 'message-' + turn['id'], 'message': message}]
    (work / 'history' / 'sessions' / (turn['session_id'] + '.jsonl')).write_text(
        ''.join(json.dumps(entry) + '\n' for entry in entries))


def model(monkeypatch, handler=None):
    calls = []
    mutex = threading.Lock()

    def invoke(work, settings, state, turn, lock_fd):
        with mutex:
            calls.append(deepcopy(turn))
        value = response() if handler is None else handler(work, settings, state, turn)
        if value is not None:
            receipt(work, turn, value)
        return {'status': 'exited'}

    monkeypatch.setattr(harness, 'invoke', invoke)
    return calls


def events(work, kind):
    return [value for line in (work / 'events.jsonl').read_text().splitlines()
            if (value := json.loads(line))['kind'] == kind]


def admitted(discovery, directory='recover-batch'):
    loaded = config.load(discovery[0])
    work = discovery[0].parent / directory
    state = runtime._initialize(work, loaded)
    batch = parallel.admit(work, loaded, state, state['initial_tasks'])
    for turn in state['turns']:
        Path(turn['artifact_dir']).mkdir(parents=True)
    return work, loaded, state, batch


@pytest.mark.parametrize('cap', [True, False, 0, -1, 1.5, 9, 33])
def test_parallel_cap_requires_bounded_integer(discovery, cap):
    path, data = discovery
    update(discovery, workflow=data['workflow'] | {'max_parallel_roles': cap})
    with pytest.raises(ValueError, match='max_parallel_roles'):
        config.load(path)


@pytest.mark.parametrize('tasks', [None, {}, ['methods'], [{'role': 'methods', 'task': ''}],
    [{'role': 'methods', 'task': ' '}], [{'role': 'missing', 'task': 'Review'}],
    [{'role': 'principal', 'task': 'Review'}],
    [{'role': 'methods', 'task': 'First'}, {'role': 'methods', 'task': 'Second'}],
    [{'role': 'methods', 'task': 'Review', 'extra': 1}],
    [{'role': 'methods', 'task': 'One'}, {'role': 'statistician', 'task': 'Two'},
     {'role': 'principal', 'task': 'Three'}],
])
def test_initial_tasks_validate_explicit_unique_scoped_work(discovery, tasks):
    path, data = discovery
    update(discovery, workflow=data['workflow'] | {'initial_tasks': tasks})
    with pytest.raises(ValueError):
        config.load(path)


def test_parallel_preview_is_offline_and_legacy_defaults_are_unchanged(bundle, monkeypatch):
    monkeypatch.setattr(harness.shutil, 'which', lambda *a, **k: pytest.fail('Executable probe'))
    monkeypatch.setattr(harness.subprocess, 'Popen', lambda *a, **k: pytest.fail('Model launch'))
    preview = runtime.run(bundle[0])
    workflow = preview['config']['workflow']
    assert workflow['max_parallel_roles'] == 1
    assert workflow['initial_tasks'] == []
    assert workflow['completion_policy'] == 'agent'
    assert not (bundle[0].parent / 'runs').exists()
    update(bundle, workflow=workflow | {'completion_policy': 'success-only'})
    with pytest.raises(ValueError, match='completion_policy'):
        config.load(bundle[0])


def test_initial_batch_overlaps_with_scoped_sources_and_complete_handoff(discovery, monkeypatch):
    barrier = threading.Barrier(2, timeout=5)
    controller_thread = threading.get_ident()
    saver, settler = runtime._save, budget.settle_call
    worker_threads = set()
    shared_before = (discovery[0].parent / 'project.yaml').read_bytes()

    def save(*args):
        assert threading.get_ident() == controller_thread
        return saver(*args)

    def settle(*args):
        assert threading.get_ident() == controller_thread
        return settler(*args)

    monkeypatch.setattr(runtime, '_save', save)
    monkeypatch.setattr(budget, 'settle_call', settle)
    monkeypatch.setattr(actions, 'prepare', lambda *a: pytest.fail('Discovery submitted native work'))

    def handler(work, settings, state, turn):
        if 'batch_id' not in turn:
            assert turn['role'] == 'principal'
            event = turn['event']
            assert event['kind'] == 'parallel-results'
            findings = {item['role']: item for item in event['results']}
            methods = findings['methods']
            assert methods['task'] == 'Use reference to propose a controlled comparison.'
            assert methods['summary'] == 'Compare a matched control using the assigned source.'
            assert methods['evidence'][0] == 'reference'
            assert Path(methods['evidence'][1]).read_text() == 'proposed_control: matched\n'
            assert methods['evidence'][2] == str(discovery[0].parent / 'reference.txt')
            assert Path(methods['evidence'][2]).read_text() == 'A shared reference.'
            assert methods['artifact_dir'] != findings['statistician']['artifact_dir']
            assert store.load_json(Path(methods['decision_path']))['evidence'] == methods['evidence']
            return response(summary='Both independent findings considered.')
        worker_threads.add(threading.get_ident())
        on_disk = store.load_json(work / 'state.json')
        assert len(on_disk['budgets']['calls']) == len(on_disk['turns']) == 2
        assert all(call['status'] == 'reserved' for call in on_disk['budgets']['calls'])
        prompt = harness.prompt(settings, state, turn, work / 'history' / 'turns' / turn['id'] / 'decision.json')
        context = json.loads(prompt.split('\nActivation context:\n', 1)[1])
        assert context['parallel_specialist'] is True
        assert context['workflow']['max_parallel_roles'] == 2
        assert context['artifact_dir'] == context['cwd'] == turn['artifact_dir']
        assert context['work_dir'] == str(work)
        if turn['role'] == 'methods':
            assert context['documents'] == {'reference': 'A shared reference.'}
        else:
            assert context['documents'] == {} and 'A shared reference.' not in prompt
        barrier.wait()  # Neither worker can finish unless both invocations are active.
        artifact = Path(turn['artifact_dir']) / 'proposal.yaml'
        artifact.write_text('proposed_control: matched\n')
        # Mutating a worker-local ledger cannot race or corrupt the controller ledger.
        state['budgets']['calls'].clear()
        return response(summary='Compare a matched control using the assigned source.',
                        evidence=['reference', str(artifact),
                                  str(Path(settings['source_path']).parent / 'reference.txt')])

    calls = model(monkeypatch, handler)
    result = runtime.run(discovery[0], execute=True)
    assert result['status'] == 'completed'
    assert len(worker_threads) == 2 and controller_thread not in worker_threads
    assert {turn['role'] for turn in calls[:2]} == {'methods', 'statistician'}
    assert calls[2]['role'] == 'principal'
    assert len({turn['session_id'] for turn in result['turns']}) == 3
    assert len({turn['artifact_dir'] for turn in result['turns']}) == 3
    assert result['budgets']['totals']['agent_calls'] == 3
    assert result['budgets']['totals']['tokens'] == 60
    assert result['budgets']['totals']['unknown_calls'] == 0
    assert result['input_updates'] == []
    assert (discovery[0].parent / 'project.yaml').read_bytes() == shared_before
    work = Path(result['work'])
    assert len(events(work, 'parallel-results')) == 1
    public = Path(result['conversation_path']).read_text()
    assert all(f'Public findings from {role}.' in public for role in ('methods', 'statistician', 'principal'))
    assert 'PRIVATE PARALLEL SENTINEL' not in public
    runtime.resume(work, execute=True)
    assert len(calls) == 3 and len(events(work, 'parallel-results')) == 1


@pytest.mark.parametrize('limits', [{'max_tokens': 150}, {'max_agent_calls': 1}])
def test_atomic_initial_admission_rejects_entire_batch_before_any_launch(discovery, monkeypatch, limits):
    path, data = discovery
    update(discovery, limits=data['limits'] | limits)
    calls = model(monkeypatch)
    result = runtime.run(path, execute=True)
    assert result['status'] == 'stopped' and calls == []
    assert result['turns'] == result['budgets']['calls'] == result['batches'] == []
    assert result['initial_tasks'] == data['workflow']['initial_tasks']


@pytest.mark.parametrize('initial', [False, True])
def test_atomic_token_rejection_can_resume_without_replaying_requester(discovery, monkeypatch, initial):
    path, data = discovery
    tasks = deepcopy(data['workflow']['initial_tasks'])
    update(discovery, workflow=data['workflow'] | {'initial_tasks': tasks if initial else []},
           limits=data['limits'] | {'max_tokens': 150 if initial else 200})
    calls = fake_model(monkeypatch, ([] if initial else [response('delegate_parallel', tasks=tasks)])
                       + [response(), response(), response()])
    stopped = runtime.run(path, execute=True)
    assert stopped['status'] == 'stopped' and len(calls) == (0 if initial else 1)
    assert stopped['batches'] == [] and stopped['pending_batch'] is None
    if not initial:
        assert stopped['turns'][0]['status'] == 'recorded'
    resumed = runtime.resume(Path(stopped['work']), execute=True, max_tokens=1000)
    assert resumed['status'] == 'completed'
    assert len(calls) == resumed['budgets']['totals']['agent_calls'] == (3 if initial else 4)
    assert len(resumed['batches']) == 1
    assert calls[-1]['event']['kind'] == 'parallel-results'


def test_batch_admission_keeps_global_unknown_and_time_safety(bundle):
    ledger = budget.create(config.load(bundle[0])['limits'], 0)
    budget.reserve_call(ledger, 'previous', 'principal', 1)
    before = deepcopy(ledger)
    with pytest.raises(budget.Exhausted, match='Unknown'):
        budget.reserve_calls(ledger, [('one', 'methods'), ('two', 'statistician')], 2)
    assert ledger == before
    budget.settle_call(ledger, 'previous', {'known': True, 'tokens': 20}, 'completed')
    before = deepcopy(ledger)
    with pytest.raises(budget.Exhausted, match='deadline'):
        budget.reserve_calls(ledger, [('one', 'methods'), ('two', 'statistician')], ledger['deadline_epoch'])
    assert ledger == before
    with pytest.raises(store.RunnerError, match='Duplicate|duplicate'):
        budget.reserve_calls(ledger, [('previous', 'methods')], 2)
    assert ledger == before


def test_delegate_parallel_uses_dynamically_created_role(discovery, monkeypatch):
    path, data = discovery
    update(discovery, workflow=data['workflow'] | {'initial_tasks': []})
    calls = fake_model(monkeypatch, [
        response('create_role', name='new-reviewer', prompt='Evaluate independent controls.', documents=['reference']),
        response('delegate_parallel', tasks=[{'role': 'new-reviewer', 'task': 'Review controls.'},
                                             {'role': 'methods', 'task': 'Review methods.'}]),
        response(), response(), response()])
    result = runtime.run(path, execute=True)
    assert result['status'] == 'completed'
    assert {turn['role'] for turn in calls[2:4]} == {'new-reviewer', 'methods'}
    assert calls[-1]['event']['requester'] == 'principal'
    assert [item['task'] for item in calls[-1]['event']['results']] == ['Review controls.', 'Review methods.']
    assert result['roles']['new-reviewer']['tools'] == result['roles']['principal']['tools']
    assert result['budgets']['totals']['agent_calls'] == 5


@pytest.mark.parametrize('tasks', [
    [{'role': 'principal', 'task': 'Self delegation'}],
    [{'role': 'unknown', 'task': 'Unknown role'}],
    [{'role': 'methods', 'task': 'One'}, {'role': 'methods', 'task': 'Two'}],
])
def test_invalid_parallel_request_is_blocked_before_worker_reservations(discovery, monkeypatch, tasks):
    path, data = discovery
    update(discovery, workflow=data['workflow'] | {'initial_tasks': []})
    calls = fake_model(monkeypatch, [response('delegate_parallel', tasks=tasks)])
    result = runtime.run(path, execute=True)
    assert result['status'] == 'blocked' and len(calls) == 1
    assert result['batches'] == [] and result['budgets']['totals']['agent_calls'] == 1


def test_batch_returns_to_noncoordinator_requester_without_popping_handoff(discovery, monkeypatch):
    path, data = discovery
    update(discovery, workflow=data['workflow'] | {'initial_tasks': []})
    calls = fake_model(monkeypatch, [
        response('delegate', role='statistician', task='Synthesize controls.'),
        response('delegate_parallel', tasks=[{'role': 'methods', 'task': 'Inspect methods.'}]),
        response(summary='Methods findings.'), response(summary='Statistical synthesis.'), response()])
    result = runtime.run(path, execute=True)
    assert result['status'] == 'completed' and result['handoffs'] == []
    assert [turn['role'] for turn in calls] == ['principal', 'statistician', 'methods', 'statistician', 'principal']
    assert calls[3]['event']['requester'] == 'statistician'
    assert calls[-1]['event']['summary'] == 'Statistical synthesis.'


def test_native_monitoring_after_batch_never_invokes_models_while_running(discovery, monkeypatch):
    def handler(work, settings, state, turn):
        if turn['event']['kind'] == 'parallel-results':
            return response('native', command=['pipeline-run', 'comparison'])
        return response()
    calls = model(monkeypatch, handler)
    observations = native(monkeypatch, [
        {'state': 'running', 'result': {'job': 'owned'}},
        {'state': 'running', 'result': {'job': 'owned'}},
        {'state': 'completed', 'result': {'database_run_id': 'retained'}}])
    advance = actions.advance
    def advancing(*args):
        assert len(calls) == 3
        return advance(*args)
    monkeypatch.setattr(actions, 'advance', advancing)
    monkeypatch.setattr(runtime.time, 'sleep', lambda seconds: None)
    result = runtime.run(discovery[0], execute=True)
    assert result['status'] == 'completed' and len(calls) == 4
    assert observations == ['000001'] * 3
    assert calls[-1]['event']['kind'] == 'native-completed'
    assert len(result['batches']) == 1


@pytest.mark.parametrize('problem', ['unknown-usage', 'failed-receipt', 'missing-receipt', 'malformed-receipt', 'exception'])
def test_partial_failure_settles_every_worker_preserves_history_and_never_replays(discovery, monkeypatch, problem):
    failed = threading.Event()

    def handler(work, settings, state, turn):
        if turn['role'] == 'statistician':
            assert failed.wait(5)
            return response(summary='Independent good findings survive the other worker.')
        assert turn['role'] == 'methods'
        try:
            if problem == 'exception':
                raise RuntimeError('Offline worker failed before writing its receipt')
            receipt(work, turn, known=problem != 'unknown-usage',
                    status='failed' if problem == 'failed-receipt' else 'exited',
                    terminal=problem != 'missing-receipt', tokens=150 if problem == 'malformed-receipt' else 20)
            if problem == 'malformed-receipt':
                (work / 'history' / 'turns' / turn['id'] / 'invocation.json').write_text('{broken')
            return None
        finally:
            failed.set()

    calls = model(monkeypatch, handler)
    result = runtime.run(discovery[0], execute=True)
    assert result['status'] == 'blocked' and len(calls) == 2
    assert result['pending_batch'] == '000001' and result['batches'][0]['status'] == 'failed'
    assert all(call['status'] != 'reserved' for call in result['budgets']['calls'])
    assert result['budgets']['totals']['tokens'] == (170 if problem == 'malformed-receipt' else 120)
    assert result['budgets']['totals']['unknown_calls'] == 1
    good = next(turn for turn in result['turns'] if turn['role'] == 'statistician')
    assert good['status'] == 'recorded' and good['usage']['known']
    public = Path(result['conversation_path']).read_text()
    assert 'Public findings from statistician.' in public
    if problem != 'exception':
        assert 'Public findings from methods.' in public
    assert 'PRIVATE PARALLEL SENTINEL' not in public
    work = Path(result['work'])
    assert not events(work, 'parallel-results')
    resumed = runtime.resume(work, execute=True)
    assert resumed['status'] == 'blocked' and len(calls) == 2
    assert resumed['budgets']['totals']['agent_calls'] == 2
    assert not events(work, 'parallel-results')


def test_unknown_usage_can_reconcile_same_completed_batch_without_relaunch(discovery, monkeypatch):
    def handler(work, settings, state, turn):
        receipt(work, turn, known=turn['role'] != 'methods')
    calls = model(monkeypatch, handler)
    blocked = runtime.run(discovery[0], execute=True)
    work = Path(blocked['work'])
    unknown = next(turn for turn in blocked['turns'] if turn['role'] == 'methods')
    receipt(work, unknown, tokens=30)
    # Only the coordinator can be newly invoked after recovering original evidence.
    monkeypatch.setattr(harness, 'invoke', lambda work, settings, state, turn, fd:
                        (calls.append(deepcopy(turn)), receipt(work, turn)))
    resumed = runtime.resume(work, execute=True)
    assert resumed['status'] == 'completed'
    assert [turn['role'] for turn in calls].count('methods') == 1
    assert len(calls) == resumed['budgets']['totals']['agent_calls'] == 3
    assert resumed['budgets']['totals']['tokens'] == 70
    assert len(events(work, 'parallel-results')) == 1


def test_observed_overshoot_settles_all_receipts_before_cap_and_recovers_without_replay(discovery, monkeypatch):
    path, data = discovery
    update(discovery, limits=data['limits'] | {'max_tokens': 250})
    def handler(work, settings, state, turn):
        receipt(work, turn, tokens=200 if 'batch_id' in turn else 20)
    calls = model(monkeypatch, handler)
    stopped = runtime.run(path, execute=True)
    assert stopped['status'] == 'stopped' and len(calls) == 2
    assert stopped['budgets']['totals']['tokens'] == 400
    assert stopped['budgets']['totals']['unknown_calls'] == 0
    assert all(turn['status'] == 'recorded' for turn in stopped['turns'])
    assert stopped['batches'][0]['status'] == 'recorded'
    work = Path(stopped['work'])
    assert not events(work, 'parallel-results')
    resumed = runtime.resume(work, execute=True, max_tokens=1000)
    assert resumed['status'] == 'completed' and len(calls) == 3
    assert resumed['budgets']['totals']['tokens'] == 420
    assert resumed['deadline_epoch'] == stopped['deadline_epoch']
    assert len(events(work, 'parallel-results')) == 1


@pytest.mark.parametrize('already_recorded', [False, True])
def test_completed_batch_receipts_recover_after_interruption(discovery, monkeypatch, already_recorded):
    work, loaded, state, batch = admitted(discovery)
    for turn in state['turns']:
        receipt(work, turn, response(summary='Durable ' + turn['role']))
    if already_recorded:
        runtime._record_turn(work, loaded, state, state['turns'][0], history_warnings=[])
    original_ids = [(turn['id'], turn['session_id']) for turn in state['turns']]
    calls = model(monkeypatch)
    result = runtime.resume(work, execute=True)
    assert result['status'] == 'completed'
    assert [turn['role'] for turn in calls] == ['principal']
    assert [(turn['id'], turn['session_id']) for turn in result['turns'][:2]] == original_ids
    assert result['budgets']['totals']['agent_calls'] == 3
    assert result['batches'][0]['turns'] == batch['turns']
    assert len(events(work, 'parallel-results')) == 1


@pytest.mark.parametrize('completed_members', [0, 1])
def test_interrupted_batch_never_replays_uncertain_admissions(discovery, monkeypatch, completed_members):
    work, _loaded, state, batch = admitted(discovery)
    for turn in state['turns'][:completed_members]:
        receipt(work, turn)
    calls = model(monkeypatch)
    result = runtime.resume(work, execute=True)
    assert result['status'] == 'blocked' and calls == []
    assert result['budgets']['totals']['agent_calls'] == 2
    assert result['budgets']['totals']['unknown_calls'] == 2 - completed_members
    assert result['budgets']['totals']['tokens'] == (120 if completed_members else 200)
    assert result['pending_batch'] == batch['id']
    assert not events(work, 'parallel-results')


def test_fanin_publication_is_idempotent_after_interrupt(discovery, monkeypatch):
    work, _loaded, state, _batch = admitted(discovery)
    for turn in state['turns']:
        receipt(work, turn)
    publish = parallel._publish
    def interrupted(work, state, batch):
        runtime._event(work, 'parallel-results', **{key: value for key, value in batch['result'].items()
                                                   if key != 'kind'})
        raise KeyboardInterrupt
    monkeypatch.setattr(parallel, '_publish', interrupted)
    calls = model(monkeypatch)
    blocked = runtime.resume(work, execute=True)
    assert blocked['status'] == 'blocked' and not calls
    assert len(events(work, 'parallel-results')) == 1
    monkeypatch.setattr(parallel, '_publish', publish)
    result = runtime.resume(work, execute=True)
    assert result['status'] == 'completed' and len(calls) == 1
    assert len(events(work, 'parallel-results')) == 1


@pytest.mark.parametrize('value', [
    response('native', command=['tools', 'list']),
    response('delegate', role='principal', task='Escape batch.'),
    response('delegate_parallel', tasks=[{'role': 'statistician', 'task': 'Escape batch.'}]),
    response('create_role', name='escape', prompt='Escape batch.', documents=[]),
    response('blocked', summary='Stop the campaign from a concurrent worker.'),
])
def test_parallel_specialist_decisions_cannot_create_effects(discovery, monkeypatch, value):
    calls = model(monkeypatch, lambda work, settings, state, turn:
                  value if turn['role'] == 'methods' else response())
    monkeypatch.setattr(actions, 'prepare', lambda *a: pytest.fail('Unsafe native decision was applied'))
    result = runtime.run(discovery[0], execute=True)
    assert result['status'] == 'blocked' and len(calls) == 2
    assert 'only finish' in result['reason']
    assert result['actions'] == result['handoffs'] == [] and 'escape' not in result['roles']
    assert result['budgets']['totals']['unknown_calls'] == 0
    assert result['summary'] is None
    runtime.resume(Path(result['work']), execute=True)
    assert len(calls) == 2


@pytest.mark.parametrize('target', ['project', 'campaign', 'controller', 'goal'])
def test_parallel_shared_settings_and_controller_tampering_block_all_effects(discovery, monkeypatch, target):
    originals = {}
    def handler(work, settings, state, turn):
        if turn['role'] == 'methods':
            path = {'project': Path(settings['project']),
                    'campaign': Path(settings['campaign']) / 'campaign.yaml',
                    'controller': work / 'state.json',
                    'goal': Path(settings['source_path']).parent / 'goal.txt'}[target]
            originals[path] = path.read_bytes()
            if target in {'controller', 'goal'}:
                path.write_bytes(originals[path] + b' ')
            else:
                value = yaml.safe_load(originals[path])
                if target == 'project':
                    value['resources'] = {'gpus': 0, 'cpus': 4, 'memory_gb': 8, 'walltime': '00:03:00'}
                else:
                    value['name'] = 'unauthorized-concurrent-edit'
                path.write_text(yaml.safe_dump(value))
        return response()
    calls = model(monkeypatch, handler)
    result = runtime.run(discovery[0], execute=True)
    assert result['status'] == 'blocked' and len(calls) == 2
    assert result['batches'][0]['integrity_error']
    assert result['budgets']['totals']['tokens'] == 40
    assert result['budgets']['totals']['unknown_calls'] == 0
    assert result['input_updates'] == [] and result['actions'] == []
    for path, content in originals.items():
        if target != 'controller':
            path.write_bytes(content)
    resumed = runtime.resume(Path(result['work']), execute=True)
    assert resumed['status'] == 'blocked' and len(calls) == 2


def deadline(bundle):
    _path, data = bundle
    return update(bundle, workflow=data['workflow'] | {'completion_policy': 'deadline'})


def test_deadline_policy_rejects_early_finish_and_bounds_repetition(bundle, monkeypatch):
    path = deadline(bundle)
    clock = [1000.0]
    monkeypatch.setattr(runtime.time, 'time', lambda: clock[0])
    calls = fake_model(monkeypatch, [response()] * 3)
    result = runtime.run(path, execute=True)
    assert result['status'] == 'blocked' and len(calls) == runtime.MAX_EARLY_FINISHES == 3
    assert result['early_finish_rejections'] == 3 and result['summary'] is None
    assert 'operator review' in result['reason']
    assert calls[1]['event']['kind'] == 'continuation-required'
    assert calls[1]['event']['remaining_seconds'] == 120
    assert 'alternatives' in calls[1]['event']['instruction']
    work = Path(result['work'])
    assert len(events(work, 'continuation-required')) == 3
    runtime.resume(work, execute=True)
    assert len(calls) == 3


def test_deadline_continuation_uses_code_only_native_monitoring_and_preserves_work(bundle, monkeypatch):
    path = deadline(bundle)
    clock = [1000.0]
    monkeypatch.setattr(runtime.time, 'time', lambda: clock[0])
    monkeypatch.setattr(runtime.time, 'sleep', lambda seconds: clock.__setitem__(0, 1121.0))
    calls = fake_model(monkeypatch, [response(), response('native', command=['pipeline-run', 'controlled-comparison'])])
    observations = native(monkeypatch, [{'state': 'running', 'result': {'job': 'retained-native-identity'}}])
    result = runtime.run(path, execute=True)
    assert result['status'] == 'stopped' and result['summary'] is None
    assert result['pending_action'] == '000001' and observations == ['000001']
    assert result['actions'][0]['result']['job'] == 'retained-native-identity'
    assert len(calls) == 2 and calls[1]['event']['kind'] == 'continuation-required'
    assert Path(result['reports']['REPORT.html']).is_file()
    runtime.resume(Path(result['work']), execute=True)
    assert len(calls) == 2 and observations == ['000001']


def test_deadline_can_stop_honestly_for_evidence_backed_blocker(bundle, monkeypatch):
    calls = fake_model(monkeypatch, [response('blocked', summary='Required input is unavailable; alternatives need the same input.',
                                             evidence=['reference'])])
    result = runtime.run(deadline(bundle), execute=True)
    assert result['status'] == 'blocked' and result['summary'] is None
    assert result['blocker']['evidence'] == ['reference']
    assert 'Required input is unavailable' in result['reason']
    runtime.resume(Path(result['work']), execute=True)
    assert len(calls) == 1


@pytest.mark.parametrize('borrowed_coordinator', [False, True])
def test_delegated_roles_cannot_declare_campaign_blocker(bundle, monkeypatch, borrowed_coordinator):
    decisions = [response('delegate', role='statistician', task='Assess available alternatives.')]
    if borrowed_coordinator:
        decisions.append(response('delegate', role='principal', task='Review one specialist question.'))
    decisions.append(response('blocked', summary='This branch cannot continue.', evidence=['reference']))
    calls = fake_model(monkeypatch, decisions)
    result = runtime.run(deadline(bundle), execute=True)
    assert result['status'] == 'blocked' and 'blocker' not in result
    assert 'Only the top-level coordinator' in result['reason']
    assert len(calls) == 2 + borrowed_coordinator
    assert result['handoffs'] and result['summary'] is None


def test_empty_blocker_evidence_is_not_accepted(bundle, monkeypatch):
    fake_model(monkeypatch, [response('blocked', summary='No justification', evidence=[])])
    result = runtime.run(deadline(bundle), execute=True)
    assert result['status'] == 'blocked'
    assert 'require evidence' in result['reason'] and 'blocker' not in result


def test_batch_deadline_settles_every_completed_receipt_without_claiming_success(discovery, monkeypatch):
    clock = [1000.0]
    barrier = threading.Barrier(2, timeout=5)
    monkeypatch.setattr(runtime.time, 'time', lambda: clock[0])
    def handler(work, settings, state, turn):
        barrier.wait()
        clock[0] = 1121.0
        return response()
    calls = model(monkeypatch, handler)
    result = runtime.run(discovery[0], execute=True)
    assert result['status'] == 'stopped' and len(calls) == 2
    assert result['budgets']['totals']['tokens'] == 40
    assert result['budgets']['totals']['unknown_calls'] == 0
    assert result['summary'] is None and result['batches'][0]['status'] == 'recorded'
    assert not events(Path(result['work']), 'parallel-results')


def test_harness_uses_scoped_cwd_and_original_flat_session_directory(discovery, monkeypatch):
    work, loaded, state, _batch = admitted(discovery)
    turn = state['turns'][0]
    monkeypatch.setattr(harness.shutil, 'which', lambda *a, **k: '/offline/omp')
    help_text = ('--no-tools --no-extensions --no-context-files --no-rules --no-skills --session-id '
                 '--max-time --no-title --no-prewalk Allow only the built-in tools named in --tools')
    monkeypatch.setattr(harness.subprocess, 'run', lambda *a, **k:
                        SimpleNamespace(returncode=0, stdout=help_text))
    launched = []
    class Process:
        pid = 123
        def __init__(self, args, **kwargs):
            launched.append((args, kwargs))
        def wait(self, timeout):
            return 0
    monkeypatch.setattr(harness.subprocess, 'Popen', Process)
    record = harness.invoke(work, loaded, state, turn, 0)
    argv, kwargs = launched[0]
    assert record['status'] == 'exited'
    assert kwargs['cwd'] == Path(turn['artifact_dir'])
    assert argv[argv.index('--cwd') + 1] == turn['artifact_dir']
    assert argv[argv.index('--session-dir') + 1] == str(work / 'history/sessions')
    assert record['cwd'] == record['artifact_dir'] == turn['artifact_dir']
    system = Path(argv[argv.index('--system-prompt') + 1]).read_text()
    prompt = Path(argv[-1].removeprefix('@')).read_text()
    assert harness.PROTOCOL in system and harness.PROTOCOL not in prompt
    assert 'only finish' in prompt


@pytest.mark.parametrize('problem', ['missing', 'malformed', 'unreadable-journal'])
def test_public_export_keeps_other_workers_and_warns_on_broken_member(discovery, monkeypatch, problem):
    work, _loaded, state, _batch = admitted(discovery)
    for turn in state['turns']:
        receipt(work, turn)
    broken = state['turns'][0]
    path = work / 'history' / 'turns' / broken['id'] / 'invocation.json'
    if problem == 'missing':
        path.unlink()
    elif problem == 'malformed':
        path.write_text('[]')
    else:
        bad_journal = work / 'history' / 'sessions' / (broken['session_id'] + '.jsonl')
        opener = Path.open
        def opening(self, *args, **kwargs):
            if self == bad_journal:
                raise PermissionError('Offline unreadable journal fixture')
            return opener(self, *args, **kwargs)
        monkeypatch.setattr(Path, 'open', opening)
    warnings = transcript.export_conversation(work)
    assert warnings and any('receipt' in item or 'Unreadable' in item for item in warnings)
    public = (work / 'conversation.md').read_text()
    assert 'Public findings from statistician.' in public
    if problem != 'unreadable-journal':
        assert 'Public findings from methods.' in public
    assert 'PRIVATE PARALLEL SENTINEL' not in public and 'Export warnings' in public
