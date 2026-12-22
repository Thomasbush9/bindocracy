"""Deterministic offline accounting never invents costs or double-counts native requests."""
import copy
import json
from pathlib import Path

import pytest

from bindocracy.agentic.research import spending


def request(identifier='m', *, usage=None, **fields):
    message = {'role': 'assistant', 'provider': 'provider', 'model': 'model', 'api': 'responses',
               'content': [{'type': 'thinking', 'thinking': 'PRIVATE-THOUGHT'},
                           {'type': 'text', 'text': 'PRIVATE-RAW-TEXT'}], **fields}
    if usage is not None:
        message['usage'] = usage
    return {'type': 'message', 'id': identifier, 'message': message}


def usage(*, total=65, cost=None):
    value = {'input': 10, 'output': 5, 'cacheRead': 20, 'cacheWrite': 30, 'totalTokens': total}
    if cost is not None:
        value['cost'] = cost
    return value


def journal(work, session, entries, *, filename=None, title=False):
    directory = work / 'history' / 'sessions'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (filename or session + '.jsonl')
    records = ([{'type': 'title', 'title': 'PRIVATE-TITLE'}] if title else [])
    records += [{'type': 'session', 'id': session}, *entries]
    path.write_text('\n'.join(json.dumps(value) for value in records) + '\n')
    return path


def state_for(*sessions):
    return {'status': 'completed', 'turns': [
        {'id': str(index), 'session_id': session, 'role': role}
        for index, (session, role) in enumerate(sessions, 1)]}


def test_cache_multiple_requests_and_reported_component_difference(tmp_path):
    journal(tmp_path, 's', [request('a', usage=usage(total=70, cost={'total': 0.25})),
                            request('b', usage=usage(cost={'total': 0.5}), model='other')], title=True)
    data = spending.collect(tmp_path, {}, state_for(('s', 'lead')))
    total = data['totals']
    assert total['provider_requests'] == 2
    assert total['tokens'] == {'input': 20, 'output': 10, 'cacheRead': 40, 'cacheWrite': 60, 'totalTokens': 135}
    assert total['total_minus_components_tokens'] == 5
    assert total['cost']['amounts']['total'] == 0.75
    assert total['complete_tokens'] and total['complete_cost']
    assert total['identities'] == [{'provider': 'provider', 'model': 'model', 'api': 'responses'},
                                   {'provider': 'provider', 'model': 'other', 'api': 'responses'}]
    assert 'USD' in data['cost_units'] and 'not a provider invoice' in data['cost_units']
    paths = spending.render(tmp_path, data)
    for path in paths.values():
        content = Path(path).read_text()
        assert 'PRIVATE-' not in content
    assert json.loads(Path(paths['TOKEN-USAGE.json']).read_text()) == data


def test_duplicate_sessions_messages_and_sidecars_count_once(tmp_path):
    first = request('a', usage=usage())
    journal(tmp_path, 's', [first, first], filename='a.jsonl')
    journal(tmp_path, 's', [first, request('b', usage=usage())], filename='b.jsonl')
    sidecar = tmp_path / 'history' / 'sessions' / 's' / 'changes.jsonl'
    sidecar.parent.mkdir()
    sidecar.write_text(json.dumps({'type': 'session', 'id': 'fake'}) + '\n'
                       + json.dumps(request(usage=usage(total=999999))))
    data = spending.collect(tmp_path, {}, state_for(('s', 'lead')))
    assert data['totals']['provider_requests'] == 2
    assert data['totals']['tokens']['totalTokens'] == 130
    assert not data['totals']['complete_tokens']
    assert len(data['sources']) == 2
    warnings = ' '.join(data['activations'][0]['warnings'])
    assert 'Duplicate session' in warnings and 'Repeated assistant message' in warnings


def test_conflicting_duplicates_do_not_sum_or_replace_first_observation(tmp_path):
    journal(tmp_path, 's', [request('a', usage=usage()), request('a', usage=usage(total=100))])
    data = spending.collect(tmp_path, {}, state_for(('s', 'lead')))
    assert data['totals']['tokens']['totalTokens'] == 65
    assert data['totals']['provider_requests'] == 1
    assert any('Conflicting' in warning for warning in data['activations'][0]['warnings'])


def test_missing_ids_are_omitted_and_session_reused_by_turn_is_not_double_counted(tmp_path):
    journal(tmp_path, 's', [request(None, usage=usage(total=999)), request('a', usage=usage())])
    state = state_for(('s', 'lead'), ('s', 'review'))
    data = spending.collect(tmp_path, {}, state)
    assert data['totals']['tokens']['totalTokens'] == 65
    assert data['totals']['provider_requests'] == 1
    assert data['activations'][1]['tokens']['totalTokens'] is None
    assert any('without a message ID' in warning for warning in data['activations'][0]['warnings'])
    assert any('already attributed' in warning for warning in data['activations'][1]['warnings'])


@pytest.mark.parametrize('observed,expected', [
    ({'input': 10, 'output': 5, 'cacheRead': 20, 'cacheWrite': 30}, 65),
    ({'input': 10, 'output': 5, 'cacheRead': 20, 'cacheWrite': 30, 'totalTokens': 4}, 65),
    ({'input': 10, 'totalTokens': 80}, 80),
    ({'input': True, 'output': -1, 'cacheRead': float('nan')}, None),
    ({}, None),
    (None, None),
])
def test_partial_absent_invalid_usage_never_infers_zero(tmp_path, observed, expected):
    journal(tmp_path, 's', [request(usage=observed)])
    data = spending.collect(tmp_path, {}, state_for(('s', 'lead')))
    assert data['totals']['tokens']['totalTokens'] == expected
    assert data['totals']['provider_requests'] == 1
    assert not data['totals']['complete_tokens']
    assert data['totals']['cost']['amounts']['total'] is None


@pytest.mark.parametrize('cost,expected,complete', [
    (None, None, False), ({}, None, False), ({'input': 0.2}, None, False),
    ({'total': 0}, 0, True), ({'total': 0.5}, 0.5, True),
    ({'total': -1}, None, False), ({'total': float('inf')}, None, False),
    ({'total': True}, None, False), ({'total': 0.1, 'input': 0.2}, 0.1, False),
])
def test_absent_zero_and_invalid_costs_remain_distinct(tmp_path, cost, expected, complete):
    journal(tmp_path, 's', [request(usage=usage(cost=cost))])
    data = spending.collect(tmp_path, {}, state_for(('s', 'lead')))
    assert data['totals']['cost']['amounts']['total'] == expected
    assert data['totals']['complete_cost'] is complete
    assert data['totals']['complete_tokens']
    spending.render(tmp_path, data)  # Invalid source numbers cannot leak into strict JSON output.


def test_explicit_zero_tokens_remain_observed_but_not_settled_usage(tmp_path):
    observed = {field: 0 for field in spending.TOKEN_FIELDS}
    observed['cost'] = {'total': 0}
    journal(tmp_path, 's', [request(usage=observed)])
    data = spending.collect(tmp_path, {}, state_for(('s', 'lead')))
    assert data['totals']['tokens']['totalTokens'] == 0
    assert data['totals']['cost']['amounts']['total'] == 0
    assert not data['totals']['complete_tokens']
    assert any('All-zero' in warning for warning in data['activations'][0]['warnings'])


def test_embedded_session_header_does_not_misattributed_usage(tmp_path):
    journal(tmp_path, 's', [request('a', usage=usage()),
                            {'type': 'message', 'message': 'invalid'},
                            {'type': 'session', 'id': 'different'},
                            request('b', usage=usage(total=500))])
    data = spending.collect(tmp_path, {}, state_for(('s', 'lead')))
    assert data['totals']['tokens']['totalTokens'] == 65
    assert not data['totals']['complete_tokens']
    warnings = ' '.join(data['activations'][0]['warnings'])
    assert 'invalid message' in warnings and 'additional session header' in warnings


def test_partial_cost_is_not_presented_as_complete(tmp_path):
    journal(tmp_path, 's', [request('a', usage=usage(cost={'total': 0})), request('b', usage=usage())])
    data = spending.collect(tmp_path, {}, state_for(('s', 'lead')))
    assert data['totals']['cost']['amounts']['total'] == 0
    assert data['totals']['cost']['observations']['total'] == 1
    assert data['totals']['provider_requests'] == 2
    assert not data['totals']['complete_cost']


def test_malformed_truncated_and_aborted_journals_keep_available_evidence(tmp_path):
    path = journal(tmp_path, 's', [request('a', usage=usage(cost={'total': 0.5}))])
    with path.open('a') as stream:
        stream.write('{broken\n[]\n')
        stream.write(json.dumps(request('b', usage=usage(), stopReason='aborted')) + '\n{"truncated"')
    (path.parent / 'empty.jsonl').write_text('')
    (path.parent / 'invalid.jsonl').write_text(json.dumps(request(usage=usage())))
    data = spending.collect(tmp_path, {}, state_for(('s', 'lead'), ('missing', 'review')))
    assert data['totals']['tokens']['totalTokens'] == 130
    assert data['totals']['provider_requests'] == 2
    assert not data['totals']['complete_tokens'] and not data['totals']['complete_cost']
    warnings = ' '.join(data['warnings'] + data['activations'][0]['warnings'])
    assert 'malformed or truncated' in warnings and 'non-object' in warnings and 'aborted' in warnings
    assert 'no usable session header' in warnings and 'invalid session header' in warnings
    assert data['activations'][1]['tokens']['totalTokens'] is None


def test_distinct_roles_ledger_reservations_amendments_and_unattributed_sessions(tmp_path):
    journal(tmp_path, 's1', [request(usage=usage(cost={'total': 0.25}))])
    journal(tmp_path, 's2', [request(usage=usage(cost={'total': 0.5}))])
    state = state_for(('s1', 'lead'), ('s2', 'review'))
    state.update(deadline_epoch=1234, budget_amendments=[
        {'timestamp': 'saved', 'previous_max_tokens': 100, 'max_tokens': 1000}])
    state['budgets'] = {'limits': {'max_tokens': 1000}, 'calls': [
        {'id': '1', 'role': 'lead', 'reserved_tokens': 100, 'charged_tokens': 65, 'usage_known': True},
        {'id': '2', 'role': 'review', 'reserved_tokens': 100, 'charged_tokens': 100, 'usage_known': False},
        {'id': '3', 'role': 'review', 'reserved_tokens': 50, 'charged_tokens': 50, 'usage_known': False}]}
    original = copy.deepcopy(state)
    data = spending.collect(tmp_path, {'limits': {'max_tokens': 100}}, state)
    assert state == original
    assert data['ledger'] == {'calls': 3, 'charged_tokens': 215, 'unsettled_calls': 2,
                              'unsettled_reserved_tokens': 150, 'observed_tokens': 130,
                              'charged_minus_observed_tokens': 85}
    roles = {row['role']: row for row in data['roles']}
    assert roles['lead']['cost']['amounts']['total'] == 0.25
    assert roles['review']['cost']['amounts']['total'] == 0.5
    assert roles['lead']['ledger']['charged_minus_observed_tokens'] == 0
    assert roles['review']['ledger']['unsettled_reserved_tokens'] == 150
    assert roles['review']['activations'] == 2
    assert data['budget']['original_max_tokens'] == 100 and data['budget']['effective_max_tokens'] == 1000
    assert data['budget']['original_deadline_epoch'] == 1234
    journal(tmp_path, 'unattached', [request(usage=usage())])
    data = spending.collect(tmp_path, {}, state)
    assert data['totals']['tokens']['totalTokens'] == 195
    assert data['activations'][-1]['kind'] == 'unattributed_session'
    assert data['activations'][-1]['role'] is None


def test_minimal_state_empty_sources_and_escaping_are_deterministic(tmp_path):
    data = spending.collect(tmp_path, {}, {})
    assert data['totals']['tokens']['totalTokens'] is None
    assert data['totals']['cost']['amounts']['total'] is None
    assert data['ledger']['charged_minus_observed_tokens'] is None
    assert 'external operator' in data['scope'] and 'unknown, not zero' in data['scope']
    journal(tmp_path, '<s>|', [request(usage=usage(), provider='<script>bad</script>', model='[click](javascript:bad)')])
    data = spending.collect(tmp_path, {}, state_for(('<s>|', '<img src=x>|role')))
    paths = spending.render(tmp_path, data)
    first = {name: Path(path).read_bytes() for name, path in paths.items()}
    spending.render(tmp_path, spending.collect(tmp_path, {}, state_for(('<s>|', '<img src=x>|role'))))
    assert first == {name: Path(path).read_bytes() for name, path in paths.items()}
    markdown = Path(paths['TOKEN-USAGE.md']).read_text()
    assert '<script>' not in markdown and '<img' not in markdown
    assert '&lt;script&gt;' in markdown and '\\|role' in markdown and '\\[click\\]' in markdown


def test_untrusted_symlink_journal_is_not_read(tmp_path):
    outside = tmp_path / 'outside.jsonl'
    outside.write_text('private external contents')
    directory = tmp_path / 'work' / 'history' / 'sessions'
    directory.mkdir(parents=True)
    (directory / 'linked.jsonl').symlink_to(outside)
    data = spending.collect(tmp_path / 'work', {}, {})
    assert data['totals']['provider_requests'] == 0
    assert any('unsafe journal path' in warning for warning in data['warnings'])
