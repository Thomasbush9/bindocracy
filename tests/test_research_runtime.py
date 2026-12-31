"""Offline acceptance: real state/config/history, model and native boundaries substituted."""
import json
from copy import deepcopy
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from bindocracy.agentic.execution import state as store
from bindocracy.agentic.research import actions, budget, config, harness, runtime
from bindocracy.cli import app


@pytest.fixture
def bundle(tmp_path):
    project = tmp_path / 'project.yaml'
    project.write_text(yaml.safe_dump({
        'schema_version': 1, 'project_dir': str(tmp_path), 'images_dir': str(tmp_path / 'images'),
        'cluster': {'account': 'account', 'default_partition': 'gpu'},
        'site': {'max_workers': 1, 'max_total_gpus': 1,
                 'controller': {'account': 'account', 'partition': 'cpu', 'gpus': 0,
                                'cpus': 1, 'memory_gb': 2, 'walltime': '01:00:00'}},
        'tools': {},
    }))
    (tmp_path / 'campaign').mkdir()
    (tmp_path / 'target.fasta').write_text('>offline-target\nACDEFG\n')
    project_data = yaml.safe_load(project.read_text())
    (tmp_path / 'campaign/campaign.yaml').write_text(yaml.safe_dump({
        'schema_version': 1, 'name': 'offline-campaign', 'project_config': str(project),
        'target': {'name': 'offline-target', 'sequence_fasta': str(tmp_path / 'target.fasta'),
                   'chain_id': 'A'},
        'cluster': project_data['cluster'] | {'executor': 'slurm'}, 'site': project_data['site'],
        'resources': {'gpus': 0, 'cpus': 1, 'memory_gb': 2, 'walltime': '00:01:00'},
        'tools': {},
    }))
    (tmp_path / 'goal.txt').write_text('Find evidence, including negative results.')
    (tmp_path / 'role.txt').write_text('Choose scientifically justified next steps.')
    (tmp_path / 'reference.txt').write_text('A shared reference.')
    data = {'schema_version': 2, 'name': 'offline research',
            'workflow': {'kind': 'research-campaign', 'coordinator': 'principal'},
            'project': 'project.yaml', 'campaign': 'campaign', 'goal': 'goal.txt',
            'documents': {'reference': 'reference.txt'},
            'roles': {'principal': {'prompt': 'role.txt', 'documents': ['reference']},
                      'statistician': {'prompt': 'role.txt'}},
            'limits': {'max_agent_calls': 12, 'max_tokens': 10000, 'tokens_per_call': 100,
                       'max_elapsed_seconds': 120, 'max_gpu_hours': 1, 'max_cpu_hours': 2},
            'permissions': {'create_roles': True}, 'poll_seconds': 0.001}
    path = tmp_path / 'run.yaml'
    path.write_text(yaml.safe_dump(data))
    return path, data


def update(bundle, **fields):
    path, data = bundle
    data.update(fields)
    path.write_text(yaml.safe_dump(data))
    return path


def response(action='finish', **fields):
    return {'action': action, 'rationale': 'Public evidence supports this step.',
            'evidence': ['reference'], **({'summary': 'Observed findings.'} if action == 'finish' else {}), **fields}


def fake_model(monkeypatch, decisions, *, tokens=20, missing_usage=False, after=None):
    calls = []
    iterator = iter(decisions)

    def invoke(work, settings, state, turn, lock_fd):
        value = next(iterator)
        calls.append(deepcopy(turn))
        area = work / 'history' / 'turns' / turn['id']
        area.mkdir()
        store.atomic_json(area / 'decision.json', value)
        store.atomic_json(area / 'invocation.json', {
            'session_id': turn['session_id'], 'status': 'exited', 'exit_code': 0})
        message = {'role': 'assistant', 'content': [
            {'type': 'thinking', 'thinking': 'PRIVATE SENTINEL'},
            {'type': 'text', 'text': 'Public decision recorded.'}], 'stopReason': 'stop'}
        if not missing_usage:
            message['usage'] = {'input': tokens // 2, 'output': tokens - tokens // 2,
                                'cacheRead': 0, 'cacheWrite': 0, 'totalTokens': tokens}
        entries = [{'type': 'title', 'v': 1, 'title': '', 'pad': ' '},
                   {'type': 'session', 'id': turn['session_id']},
                   {'type': 'message', 'id': 'message-' + turn['id'], 'message': message}]
        (work / 'history' / 'sessions' / (turn['session_id'] + '.jsonl')).write_text(
            '\n'.join(json.dumps(e) for e in entries) + '\n')
        if after is not None:
            after(work, state, turn)
        return {'status': 'exited'}

    monkeypatch.setattr(harness, 'invoke', invoke)
    return calls


def native(monkeypatch, outcomes, *, gpu=0.25, cpu=0.5):
    observed = []
    iterator = iter(outcomes)
    monkeypatch.setattr(actions, 'prepare', lambda action, settings, work: {
        'id': action['id'], 'kind': 'pipeline', 'command': action['command'],
        'costs': {'gpu_hours': gpu, 'cpu_hours': cpu}})

    def advance(prepared, settings, work):
        observed.append(prepared['id'])
        outcome = next(iterator)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr(actions, 'advance', advance)
    return observed


def test_preview_is_offline_and_arbitrary_coordinator(bundle, monkeypatch):
    monkeypatch.setattr(harness.shutil, 'which', lambda *a, **k: pytest.fail('Executable lookup during preview'))
    monkeypatch.setattr(harness.subprocess, 'Popen', lambda *a, **k: pytest.fail('Execution during preview'))
    path, _ = bundle
    destination = path.parent / 'never-created'
    value = runtime.run(path, work=destination)
    assert value['status'] == 'preview'
    assert value['config']['workflow']['coordinator'] == 'principal'
    assert value['config']['goal'].startswith('Find evidence')
    assert not destination.exists() and not (path.parent / 'runs').exists()


@pytest.mark.parametrize('change', [
    {'unknown': 1}, {'schema_version': True}, {'limits': {'max_tokens': True}},
    {'limits': {'max_gpu_hours': float('nan')}}, {'permissions': {'create_roles': 1}},
    {'roles': {'principal': {'prompt': 'role.txt', 'tools': ['write', 'bash']}}},
    {'workflow': {'kind': 'research-campaign', 'coordinator': 'absent'}},
])
def test_strict_config_rejects_ambiguous_or_escalated_input(bundle, change):
    with pytest.raises(ValueError):
        config.load(update(bundle, **change))


def test_yaml_duplicate_keys_rejected(bundle):
    path, _ = bundle
    with path.open('a') as stream:
        stream.write('\nname: duplicate\n')
    with pytest.raises(ValueError, match='unique'):
        config.load(path)


def test_nested_handoff_roundtrip_and_public_history(bundle, monkeypatch):
    path, _ = bundle
    calls = fake_model(monkeypatch, [
        response('delegate', role='statistician', task='Review uncertainty.'),
        response('delegate', role='principal', task='Clarify assumptions.'),
        response(summary='Clarified assumptions.'), response(summary='Uncertainty reviewed.'),
        response(summary='Conclude with uncertainty.')])
    result = runtime.run(path, execute=True)
    assert result['status'] == 'completed'
    assert [t['role'] for t in calls] == ['principal', 'statistician', 'principal', 'statistician', 'principal']
    assert calls[-1]['event']['summary'] == 'Uncertainty reviewed.'
    assert not result['handoffs']
    assert result['budgets']['totals']['agent_calls'] == 5
    public = Path(result['conversation_path']).read_text()
    assert 'Public decision recorded.' in public and 'PRIVATE SENTINEL' not in public
    assert 'PRIVATE SENTINEL' in next((Path(result['work']) / 'history/sessions').glob('*.jsonl')).read_text()
    resumed = runtime.resume(Path(result['work']), execute=True)
    assert resumed['status'] == 'completed' and len(calls) == 5


@pytest.mark.parametrize('allowed', [False, True])
def test_dynamic_role_permission_and_inherited_cap(bundle, monkeypatch, allowed):
    path = update(bundle, permissions={'create_roles': allowed})
    calls = fake_model(monkeypatch, [
        response('create_role', name='structural-biologist', prompt='Study folds.', documents=['reference']),
        response('delegate', role='structural-biologist', task='Review folds.'),
        response(summary='Fold observations.'), response()])
    result = runtime.run(path, execute=True)
    if allowed:
        assert result['status'] == 'completed'
        assert calls[2]['role'] == 'structural-biologist'
        created = result['roles']['structural-biologist']
        assert created['tools'] == result['roles']['principal']['tools']
        assert created['turn_timeout_seconds'] == result['roles']['principal']['turn_timeout_seconds']
    else:
        assert result['status'] == 'blocked' and len(calls) == 1
        assert 'structural-biologist' not in result['roles']


def test_native_running_is_code_only_and_failure_returns_to_role(bundle, monkeypatch):
    calls = fake_model(monkeypatch, [response('native', command=['pipeline-run', 'exp']), response(summary='Scientific failure documented.')])
    advances = native(monkeypatch, [
        {'state': 'running', 'result': {'pipeline_id': 'stable'}},
        {'state': 'running', 'result': {'pipeline_id': 'stable'}},
        {'state': 'failed', 'result': {'pipeline_id': 'stable', 'failure': 'Scientific failure'}}])
    result = runtime.run(bundle[0], execute=True)
    assert result['status'] == 'completed' and len(calls) == 2
    assert advances == ['000001'] * 3
    assert calls[-1]['event']['kind'] == 'native-failed'
    assert result['actions'][0]['status'] == 'failed'
    assert result['budgets']['totals']['gpu_hours'] == 0.25


def test_token_exhaustion_blocks_next_call(bundle, monkeypatch):
    path, data = bundle
    update(bundle, limits=data['limits'] | {'max_tokens': 100})
    calls = fake_model(monkeypatch, [response('delegate', role='statistician', task='Review.')], tokens=20)
    result = runtime.run(path, execute=True)
    assert result['status'] == 'stopped' and len(calls) == 1
    assert 'reservation' in result['reason']


@pytest.mark.parametrize('unknown,tokens', [(True, 0), (False, 130)])
def test_unknown_usage_and_provider_overshoot_are_not_free(bundle, monkeypatch, unknown, tokens):
    path, data = bundle
    update(bundle, limits=data['limits'] | {'max_tokens': 100})
    calls = fake_model(monkeypatch, [response()], missing_usage=unknown, tokens=tokens)
    result = runtime.run(path, execute=True)
    assert result['status'] == ('blocked' if unknown else 'stopped')
    assert result['budgets']['totals']['tokens'] == (100 if unknown else 130)
    assert result['budgets']['totals']['unknown_calls'] == int(unknown)
    runtime.resume(Path(result['work']), execute=True)
    assert len(calls) == 1


def test_cli_token_amendment_preserves_spending_inputs_and_completed_decision(bundle, monkeypatch):
    path, data = bundle
    update(bundle, limits=data['limits'] | {'max_tokens': 100})
    calls = fake_model(monkeypatch, [response()], tokens=130)
    stopped = runtime.run(path, execute=True)
    work = Path(stopped['work'])
    originals = {name: (work / name).read_bytes()
                 for name in ('config.json', 'research-metadata.json', 'state.json')}
    source = path.read_bytes()
    cli = CliRunner()
    argv = ['--json', 'agent', 'resume', '--run', str(work), '--max-tokens', '500']
    preview = cli.invoke(app, argv)
    assert preview.exit_code == 0, preview.output
    proposal = json.loads(preview.stdout)['result']
    assert proposal['proposed_max_tokens'] == 500
    assert proposal['budgets']['limits']['max_tokens'] == 100
    assert all((work / name).read_bytes() == value for name, value in originals.items())

    executed = cli.invoke(app, argv + ['--execute'])
    assert executed.exit_code == 0, executed.output
    resumed = json.loads(executed.stdout)['result']
    assert resumed['status'] == 'completed'
    assert len(calls) == 1
    assert resumed['budgets']['calls'] == stopped['budgets']['calls']
    assert resumed['budgets']['compute'] == stopped['budgets']['compute']
    assert resumed['budgets']['limits'] == stopped['budgets']['limits'] | {'max_tokens': 500}
    assert resumed['deadline_epoch'] == stopped['deadline_epoch']
    assert resumed['budget_amendments'][0]['previous_max_tokens'] == 100
    assert resumed['budget_amendments'][0]['max_tokens'] == 500
    assert resumed['turns'][0]['status'] == 'applied'
    assert path.read_bytes() == source
    for name in ('config.json', 'research-metadata.json'):
        assert (work / name).read_bytes() == originals[name]
    repeated = runtime.resume(work, execute=True, max_tokens=500)
    assert repeated['budget_amendments'] == resumed['budget_amendments']
    assert repeated['budgets'] == resumed['budgets']
    assert len(calls) == 1
    with pytest.raises(ValueError, match='Completed'):
        runtime.resume(work, execute=True, max_tokens=1000)


def test_token_amendment_continues_saved_handoff_without_repeating_lead(bundle, monkeypatch):
    path, data = bundle
    update(bundle, limits=data['limits'] | {'max_tokens': 100})
    calls = fake_model(monkeypatch, [
        response('delegate', role='statistician', task='Assess saved evidence.'),
        response(summary='Use the saved evidence to choose a controlled comparison.'),
        response(),
    ])
    stopped = runtime.run(path, execute=True)
    assert stopped['status'] == 'stopped' and len(calls) == 1
    resumed = runtime.resume(Path(stopped['work']), execute=True, max_tokens=500)
    assert resumed['status'] == 'completed'
    assert [call['role'] for call in calls] == ['principal', 'statistician', 'principal']
    assert calls[-1]['event']['summary'] == 'Use the saved evidence to choose a controlled comparison.'
    assert resumed['budgets']['totals']['tokens'] == 60
    assert resumed['budgets']['totals']['agent_calls'] == 3
    assert resumed['budgets']['totals']['gpu_hours'] == 0


@pytest.mark.parametrize('allowance', [99, 0, -1, True, 101.5])
def test_invalid_token_amendment_is_nonmutating(bundle, monkeypatch, allowance):
    path, data = bundle
    update(bundle, limits=data['limits'] | {'max_tokens': 100})
    calls = fake_model(monkeypatch, [response()], tokens=130)
    stopped = runtime.run(path, execute=True)
    work = Path(stopped['work'])
    before = (work / 'state.json').read_bytes()
    with pytest.raises(ValueError):
        runtime.resume(work, execute=True, max_tokens=allowance)
    assert (work / 'state.json').read_bytes() == before
    assert len(calls) == 1


def test_token_amendment_cannot_extend_expired_deadline(bundle, monkeypatch):
    path, data = bundle
    update(bundle, limits=data['limits'] | {'max_tokens': 100})
    calls = fake_model(monkeypatch, [response()], tokens=130)
    stopped = runtime.run(path, execute=True)
    work = Path(stopped['work'])
    before = (work / 'state.json').read_bytes()
    monkeypatch.setattr(runtime.time, 'time', lambda: stopped['deadline_epoch'])
    with pytest.raises(budget.Exhausted, match='deadline'):
        runtime.resume(work, execute=True, max_tokens=500)
    assert (work / 'state.json').read_bytes() == before
    assert len(calls) == 1


def test_token_limit_changes_require_consistent_amendment_history(bundle, monkeypatch):
    calls = fake_model(monkeypatch, [response()])
    finished = runtime.run(bundle[0], execute=True)
    work = Path(finished['work'])
    _, state = runtime._verify(work)
    state['budgets']['limits']['max_tokens'] += 100
    runtime._save(work, state)
    with pytest.raises(store.RunnerError, match='shared limits'):
        runtime.status(work)
    assert len(calls) == 1


@pytest.mark.parametrize('gpu,cpu', [(1.1, 0.1), (0.1, 2.1)])
def test_compute_admission_precedes_native_side_effect(bundle, monkeypatch, gpu, cpu):
    calls = fake_model(monkeypatch, [response('native', command=['pipeline-run', 'exp'])])
    advances = native(monkeypatch, [], gpu=gpu, cpu=cpu)
    result = runtime.run(bundle[0], execute=True)
    assert result['status'] == 'stopped' and len(calls) == 1
    assert advances == [] and result['actions'] == []


def test_deadline_stop_preserves_outstanding_work_and_original_deadline(bundle, monkeypatch):
    path, data = bundle
    update(bundle, limits=data['limits'] | {'max_elapsed_seconds': 1})
    clock = [1000.0]
    monkeypatch.setattr(runtime.time, 'time', lambda: clock[0])
    monkeypatch.setattr(runtime.time, 'sleep', lambda seconds: clock.__setitem__(0, clock[0] + 2))
    calls = fake_model(monkeypatch, [response('native', command=['pipeline-run', 'exp'])])
    advances = native(monkeypatch, [{'state': 'running', 'result': {'job': 'owned-123'}}])
    result = runtime.run(path, execute=True)
    assert result['status'] == 'stopped'
    assert result['pending_action'] == '000001'
    assert result['actions'][0]['result']['job'] == 'owned-123'
    resumed = runtime.resume(Path(result['work']), execute=True)
    assert resumed['deadline_epoch'] == 1001 and resumed['status'] == 'stopped'
    assert len(calls) == 1 and len(advances) == 1


def test_uncertain_native_action_resumes_same_identity_without_new_model_call(bundle, monkeypatch):
    calls = fake_model(monkeypatch, [response('native', command=['pipeline-run', 'exp']), response()])
    advances = native(monkeypatch, [
        {'state': 'unknown', 'result': {'job': 'uncertain'}},
        {'state': 'completed', 'result': {'database_run_id': 'ingested'}}])
    result = runtime.run(bundle[0], execute=True)
    assert result['status'] == 'blocked' and len(calls) == 1
    resumed = runtime.resume(Path(result['work']), execute=True)
    assert resumed['status'] == 'completed' and advances == ['000001', '000001']
    assert resumed['budgets']['totals']['gpu_hours'] == 0.25


def test_recover_completed_call_receipt_without_reactivation(bundle, monkeypatch):
    path, _ = bundle
    work = path.parent / 'recover'
    loaded = config.load(path)
    state = runtime._initialize(work, loaded)
    budget.reserve_call(state['budgets'], '000001', 'principal', runtime.time.time())
    turn = {'id': '000001', 'role': 'principal', 'event': state['next_event'],
            'session_id': 'recovery-session', 'status': 'reserved'}
    state['turns'].append(turn)
    state['next_event'] = None
    runtime._save(work, state)
    calls = fake_model(monkeypatch, [response()])
    harness.invoke(work, loaded, state, turn, 0)
    result = runtime.resume(work, execute=True)
    assert result['status'] == 'completed' and len(calls) == 1
    assert result['budgets']['totals']['agent_calls'] == 1


def test_resume_reconciles_usage_without_repeating_completed_call(bundle, monkeypatch):
    calls = fake_model(monkeypatch, [response()], tokens=20)
    native_usage = harness.usage
    monkeypatch.setattr(harness, 'usage', lambda *args: {
        'known': False, 'tokens': 0, 'reason': 'Usage could not be decoded'})
    blocked = runtime.run(bundle[0], execute=True)
    assert blocked['status'] == 'blocked'
    assert blocked['budgets']['totals']['unknown_calls'] == 1

    monkeypatch.setattr(harness, 'usage', native_usage)
    recovered = runtime.resume(Path(blocked['work']), execute=True)
    assert recovered['status'] == 'completed'
    assert len(calls) == recovered['budgets']['totals']['agent_calls'] == 1
    assert recovered['budgets']['totals']['tokens'] == 20
    assert recovered['budgets']['totals']['unknown_calls'] == 0
    assert recovered['deadline_epoch'] == blocked['deadline_epoch']
    assert 'error' not in recovered['turns'][0]


def test_usage_reconciliation_preserves_lower_bounds_and_settled_charges(bundle):
    ledger = budget.create(config.load(bundle[0])['limits'], 0)
    budget.reserve_call(ledger, 'one', 'principal', 1)
    budget.settle_call(ledger, 'one', {'known': False, 'tokens': 150}, 'completed')
    budget.settle_call(ledger, 'one', {'known': False, 'tokens': 20}, 'completed')
    assert ledger['totals']['tokens'] == 150
    assert ledger['totals']['unknown_calls'] == 1

    budget.settle_call(ledger, 'one', {'known': True, 'tokens': 180}, 'completed')
    assert ledger['totals']['tokens'] == 180
    assert ledger['totals']['unknown_calls'] == 0
    budget.settle_call(ledger, 'one', {'known': True, 'tokens': 10}, 'completed')
    assert ledger['totals']['tokens'] == 180
    assert ledger['totals']['agent_calls'] == 1


def test_usage_refresh_does_not_replay_failed_model_receipt(bundle, monkeypatch):
    def failed_receipt(work, state, turn):
        store.atomic_json(work / 'history/turns' / turn['id'] / 'invocation.json', {
            'session_id': turn['session_id'], 'status': 'failed', 'exit_code': 1})

    calls = fake_model(monkeypatch, [response()], after=failed_receipt)
    blocked = runtime.run(bundle[0], execute=True)
    assert blocked['status'] == 'blocked'
    resumed = runtime.resume(Path(blocked['work']), execute=True)
    assert resumed['status'] == 'blocked'
    assert resumed['budgets']['totals']['unknown_calls'] == 1
    assert resumed['actions'] == []
    assert len(calls) == 1


def test_uncertain_call_intent_is_never_replayed(bundle, monkeypatch):
    path, _ = bundle
    work = path.parent / 'uncertain'
    loaded = config.load(path)
    state = runtime._initialize(work, loaded)
    budget.reserve_call(state['budgets'], '000001', 'principal', runtime.time.time())
    state['turns'].append({'id': '000001', 'role': 'principal', 'event': state['next_event'],
                           'session_id': 'unknown-session', 'status': 'reserved'})
    runtime._save(work, state)
    calls = fake_model(monkeypatch, [])
    result = runtime.resume(work, execute=True)
    assert result['status'] == 'blocked' and calls == []
    assert result['budgets']['totals']['tokens'] == 100
    assert result['budgets']['totals']['unknown_calls'] == 1


@pytest.mark.parametrize('target', ['config.json', 'state.json', 'goal.txt'])
def test_tampering_stops_resume_before_side_effects(bundle, monkeypatch, target):
    path, _ = bundle
    calls = fake_model(monkeypatch, [response()])
    result = runtime.run(path, execute=True)
    work = Path(result['work'])
    edited = path.parent / target if target == 'goal.txt' else work / target
    edited.write_text(edited.read_text() + ' ')
    if target == 'state.json':
        state = json.loads(edited.read_text())
        state['deadline_epoch'] += 100
        edited.write_text(json.dumps(state))
    with pytest.raises(store.RunnerError, match='changed|integrity'):
        runtime.resume(work, execute=True)
    assert len(calls) == 1


def test_controller_tampering_during_call_is_detected(bundle, monkeypatch):
    def tamper(work, state, turn):
        (work / 'config.json').write_text('{}')
    calls = fake_model(monkeypatch, [response()], after=tamper)
    result = runtime.run(bundle[0], execute=True)
    assert result['status'] == 'blocked' and len(calls) == 1
    assert 'modified during activation' in result['reason']
    assert result['turns'][0]['status'] == 'failed'
    snapshot = runtime.store.load_json(Path(result['work']) / 'research-metadata.json')
    original_config = config.load(bundle[0])
    store.atomic_json(Path(result['work']) / 'config.json', original_config)
    assert store.digest(Path(result['work']) / 'config.json') == snapshot['hashes']['config.json']
    resumed = runtime.resume(Path(result['work']), execute=True)
    assert resumed['status'] == 'blocked' and len(calls) == 1


def test_zero_usage_is_unknown_not_a_free_call(bundle, monkeypatch):
    fake_model(monkeypatch, [response()], tokens=0)
    result = runtime.run(bundle[0], execute=True)
    assert result['status'] == 'blocked'
    assert result['budgets']['totals']['tokens'] == 100
    assert result['budgets']['totals']['unknown_calls'] == 1


@pytest.mark.parametrize('with_title', [False, True])
def test_usage_counts_cache_and_all_provider_requests(tmp_path, with_title):
    directory = tmp_path / 'history/sessions'
    directory.mkdir(parents=True)
    entries = [{'type': 'title', 'v': 1, 'title': '', 'pad': ' '}] if with_title else []
    entries.append({'type': 'session', 'id': 's'})
    for index in range(2):
        entries.append({'type': 'message', 'id': str(index), 'message': {
            'role': 'assistant', 'usage': {'input': 10, 'output': 5, 'cacheRead': 20,
                                         'cacheWrite': 30, 'totalTokens': 65}}})
    path = directory / 's.jsonl'
    path.write_text('\n'.join(json.dumps(v) for v in entries))
    sidecar = directory / 's' / 'changes.jsonl'
    sidecar.parent.mkdir()
    sidecar.write_text(json.dumps({'type': 'change', 'path': 'decision.json'}) + '\n')
    observed = harness.usage(tmp_path, 's')
    assert observed['known'] and observed['tokens'] == 130
    path.write_text(path.read_text() + '\n{partial')
    assert not harness.usage(tmp_path, 's')['known']


def test_all_valid_scientific_project_settings_remain_editable(bundle, monkeypatch):
    path, _ = bundle
    def revise(work, state, turn):
        project_path = path.parent / 'project.yaml'
        project = yaml.safe_load(project_path.read_text())
        project['resources'] = {'gpus': 1, 'cpus': 3, 'memory_gb': 12, 'walltime': '00:12:00'}
        project_path.write_text(yaml.safe_dump(project))
    fake_model(monkeypatch, [response()], after=revise)
    result = runtime.run(path, execute=True)
    assert result['status'] == 'completed'
    revision = result['input_updates'][0]
    assert revision['kind'] == 'scientific-settings-revision'
    assert (Path(result['work']) / revision['snapshot']).is_file()
    assert runtime.resume(Path(result['work']), execute=True)['status'] == 'completed'


def test_audited_native_project_revision_recovers_on_resume(bundle, monkeypatch):
    path, _ = bundle
    fake_model(monkeypatch, [response('native', command=['tools', 'install', 'tool']), response()])
    monkeypatch.setattr(actions, 'prepare', lambda action, settings, work: {
        'id': action['id'], 'kind': 'install', 'command': action['command'],
        'costs': {'gpu_hours': 0, 'cpu_hours': 0.25}})
    receipt = {}
    calls = []
    def advance(prepared, settings, work):
        calls.append(prepared['id'])
        project_path = Path(settings['project'])
        if not receipt:
            before = store.digest(project_path)
            project = yaml.safe_load(project_path.read_text())
            project['resources'] = {'gpus': 1, 'cpus': 4, 'memory_gb': 12, 'walltime': '00:12:00'}
            project_path.write_text(yaml.safe_dump(project))
            receipt.update(path=str(project_path), before_sha256=before,
                           after_sha256=store.digest(project_path))
            return {'state': 'unknown', 'result': {'ownership': 'install-1'}}
        return {'state': 'completed', 'result': {'registration': 'done'}, 'input_updates': [receipt]}
    monkeypatch.setattr(actions, 'advance', advance)
    result = runtime.run(path, execute=True)
    assert result['status'] == 'blocked'
    resumed = runtime.resume(Path(result['work']), execute=True)
    assert resumed['status'] == 'completed' and calls == ['000001', '000001']
    assert resumed['input_updates'][0]['before_sha256'] == receipt['before_sha256']
    assert resumed['input_hashes'][str(path.parent / 'project.yaml')] == receipt['after_sha256']


def test_shared_call_limit_bounds_delegation(bundle, monkeypatch):
    path, data = bundle
    update(bundle, limits=data['limits'] | {'max_agent_calls': 1})
    calls = fake_model(monkeypatch, [response('delegate', role='statistician', task='Review.')])
    result = runtime.run(path, execute=True)
    assert result['status'] == 'stopped' and len(calls) == 1
    assert result['handoffs'][0]['to'] == 'statistician'


@pytest.mark.parametrize('command', [[], [''], ['version', None], ['version', '\x00']])
def test_invalid_native_argv_never_reaches_admission(bundle, monkeypatch, command):
    calls = fake_model(monkeypatch, [response('native', command=command)])
    advances = native(monkeypatch, [])
    result = runtime.run(bundle[0], execute=True)
    assert result['status'] == 'blocked'
    assert result['actions'] == [] and advances == []
    resumed = runtime.resume(Path(result['work']), execute=True)
    assert resumed['status'] == 'blocked' and len(calls) == 1
    assert resumed['budgets']['totals']['tokens'] == 20


def test_resume_revalidates_charged_decision_without_replaying_model(bundle, monkeypatch):
    command = ['launch-add', 'unconstrained', '--tool', 'rfd4_proteina', '--hotspots', '']
    calls = fake_model(monkeypatch, [response('native', command=command), response()])
    advances = native(monkeypatch, [{'state': 'completed', 'result': {'authored': True}}])
    validator = runtime.decision

    def rejected_by_old_validator(path):
        raise ValueError('Native command must be a nonempty argv list without executable')

    monkeypatch.setattr(runtime, 'decision', rejected_by_old_validator)
    blocked = runtime.run(bundle[0], execute=True)
    assert blocked['status'] == 'blocked' and advances == []
    assert blocked['turns'][0]['usage']['known'] and 'decision' not in blocked['turns'][0]
    work = Path(blocked['work'])
    receipt = work / 'history/turns/000001/decision.json'
    original = receipt.read_bytes()

    monkeypatch.setattr(runtime, 'decision', validator)
    recovered = runtime.resume(work, execute=True)
    assert recovered['status'] == 'completed'
    assert recovered['turns'][0]['decision']['command'] == command
    assert len(advances) == 1 and len(calls) == 2
    assert recovered['budgets']['totals']['agent_calls'] == 2
    assert recovered['budgets']['totals']['tokens'] == 40
    assert recovered['deadline_epoch'] == blocked['deadline_epoch']
    assert recovered['budgets']['limits'] == blocked['budgets']['limits']
    assert receipt.read_bytes() == original
    runtime.resume(work, execute=True)
    assert len(advances) == 1 and len(calls) == 2


def test_invalid_decision_is_failed_and_never_repaired_automatically(bundle, monkeypatch):
    calls = fake_model(monkeypatch, [{'action': 'finish'}])
    result = runtime.run(bundle[0], execute=True)
    assert result['status'] == 'blocked' and result['turns'][0]['status'] == 'failed'
    runtime.resume(Path(result['work']), execute=True)
    assert len(calls) == 1


@pytest.mark.parametrize('parallel', [False, True])
def test_prompt_exposes_native_grammar_on_demand_and_only_assigned_documents(bundle, parallel):
    loaded = config.load(bundle[0])
    work = bundle[0].parent / 'prompt-work'
    state = runtime._initialize(work, loaded)
    turn = {'role': 'statistician', 'event': {'kind': 'role-request', 'task': 'Review'}}
    if parallel:
        turn['batch_id'] = '000001'
    prompt = harness.prompt(loaded, state, turn, work / 'decision.json')
    context = json.loads(prompt.split('\nActivation context:\n', 1)[1])
    guide = work / 'native-actions.md'
    if parallel:
        assert 'only finish' in context['native_action_instructions']
        assert not guide.exists()
    else:
        assert str(guide) in context['native_action_instructions']
        assert 'pipeline-run' in guide.read_text() and '--approve' in guide.read_text()
    assert 'pipeline-run' not in prompt and harness.PROTOCOL not in prompt
    assert 'Find evidence, including negative results.' in prompt
    assert 'A shared reference.' not in prompt


@pytest.mark.parametrize('problem', ['missing-metadata', 'other-project'])
def test_preview_requires_owned_native_campaign(bundle, problem, monkeypatch):
    path, _ = bundle
    campaign_path = path.parent / 'campaign/campaign.yaml'
    if problem == 'missing-metadata':
        campaign_path.unlink()
    else:
        campaign = yaml.safe_load(campaign_path.read_text())
        campaign['project_config'] = str(path.parent / 'other-project.yaml')
        campaign_path.write_text(yaml.safe_dump(campaign))
    monkeypatch.setattr(harness.subprocess, 'Popen', lambda *a, **k: pytest.fail('No execution in validation'))
    with pytest.raises(ValueError, match='campaign.yaml|different project'):
        runtime.run(path)
    assert not (path.parent / 'runs').exists()


def test_native_preflight_rejection_returns_to_role_for_correction(bundle, monkeypatch):
    calls = fake_model(monkeypatch, [
        response('native', command=['pipeline-run', 'invalid-experiment']),
        response('native', command=['pipeline-run', 'corrected-experiment']), response()])
    prepared_ids = []
    advanced_ids = []
    def prepare(action, settings, work):
        prepared_ids.append(action['id'])
        if action['command'][1] == 'invalid-experiment':
            raise actions.PreflightRejected('Scientific configuration: binder length must be positive')
        return {'id': action['id'], 'command': action['command'], 'kind': 'pipeline',
                'costs': {'gpu_hours': 0.25, 'cpu_hours': 0.5}}
    def advance(prepared, settings, work):
        advanced_ids.append(prepared['id'])
        return {'state': 'completed', 'result': {'database_run_id': 'ingested-corrected'}}
    monkeypatch.setattr(actions, 'prepare', prepare)
    monkeypatch.setattr(actions, 'advance', advance)
    result = runtime.run(bundle[0], execute=True)
    assert result['status'] == 'completed' and len(calls) == 3
    assert calls[1]['role'] == calls[0]['role']
    assert calls[1]['event']['kind'] == 'native-rejected'
    assert 'binder length' in calls[1]['event']['result']['error']
    assert calls[2]['event']['kind'] == 'native-completed'
    assert prepared_ids == ['000001', '000002'] and advanced_ids == ['000002']
    assert [item['status'] for item in result['actions']] == ['rejected', 'completed']
    assert result['budgets']['totals']['gpu_hours'] == 0.25
    assert len(result['budgets']['compute']) == 1
    rejection_path = Path(result['work']) / 'actions/000001/rejection.json'
    assert store.load_json(rejection_path)['result']['submitted'] is False
    runtime.resume(Path(result['work']), execute=True)
    assert len(calls) == 3 and advanced_ids == ['000002']


def test_native_preparation_integrity_error_stays_blocked(bundle, monkeypatch):
    calls = fake_model(monkeypatch, [response('native', command=['pipeline-run', 'experiment'])])
    def prepare(action, settings, work):
        raise ValueError('Saved native preparation identity changed')
    monkeypatch.setattr(actions, 'prepare', prepare)
    result = runtime.run(bundle[0], execute=True)
    assert result['status'] == 'blocked' and result['turns'][0]['status'] == 'failed'
    runtime.resume(Path(result['work']), execute=True)
    assert len(calls) == 1 and result['budgets']['compute'] == []


def test_prompt_indexes_readable_prior_evidence_and_available_documents(bundle, monkeypatch):
    path, _ = bundle
    calls = fake_model(monkeypatch, [
        response('delegate', role='statistician', task='Inspect evidence.'),
        response(summary='Specialist evidence retained in full.'), response()])
    result = runtime.run(path, execute=True)
    work = Path(result['work'])
    loaded, state = runtime._verify(work)
    turn = {'role': 'principal', 'event': {'kind': 'role-request', 'task': 'Revisit the evidence'}}
    prompt = harness.prompt(loaded, state, turn, work / 'history/turns/000003/decision.json')
    context = json.loads(prompt.split('\nActivation context:\n', 1)[1])
    assert context['available_documents'] == ['reference']
    assert context['roles']['principal']['documents'] == ['reference']
    assert context['roles']['statistician']['documents'] == []
    previous = context['decision_index'][1]
    assert store.load_json(work / previous['decision_path'])['summary'] == 'Specialist evidence retained in full.'
    assert 'Specialist evidence retained in full.' not in prompt
    assert len(calls) == 3


def test_large_native_event_is_exactly_preserved_without_prompt_expansion(bundle, monkeypatch):
    path, _ = bundle
    fake_model(monkeypatch, [response('native', command=['pipeline-run', 'experiment']), response()])
    large_result = {'database_run_id': 'actual-id', 'rows': [{'measurement': 'x' * 50000}]}
    native(monkeypatch, [{'state': 'completed', 'result': large_result}])
    result = runtime.run(path, execute=True)
    work = Path(result['work'])
    loaded, state = runtime._verify(work)
    latest = state['turns'][1]
    turn_area = work / 'history/turns' / latest['id']
    prompt = harness.prompt(loaded, state, latest, turn_area / 'decision.json')
    context = json.loads(prompt.split('\nActivation context:\n', 1)[1])
    event_path = Path(context['event']['evidence_path'])
    assert event_path == turn_area / 'event.json'
    assert store.load_json(event_path) == latest['event']
    assert context['event']['action_id'] == '000001'
    assert len(prompt.encode('utf-8')) < harness.EVENT_INLINE_BYTES
    assert 'x' * 100 not in prompt
    indexed = context['native_action_index'][0]
    saved_state = store.load_json(work / indexed['state_path'])
    assert saved_state['actions'][0]['result'] == large_result


def test_harness_command_disables_escape_tools_and_has_no_fake_token_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(harness.shutil, 'which', lambda *a, **k: '/offline/omp')
    selected = {'tools': ['read', 'write'], 'model': 'provider/model'}
    argv = harness.command(tmp_path, selected, 'session', tmp_path / 'prompt', tmp_path / 'system', 9)
    assert argv[argv.index('--tools') + 1] == 'read,write'
    assert '--no-tools' in argv and '--no-context-files' in argv and '--no-title' in argv
    assert '--max-time' in argv and '--max-tokens' not in argv
    assert '--no-session' not in argv and '--session-dir' in argv
