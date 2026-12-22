"""CPU-only, isolated instruction-transfer and public read-audit tests."""
import copy

import pytest

from bindocracy.agentic.execution.state import RunnerError
from bindocracy.agentic.document.evaluation import (
    audit_reads, evaluate, materialize, validate_expectations, validate_message,
)


@pytest.fixture
def case(tmp_path):
    general = 'docs/GENERAL_GUIDE.md'
    protocol = 'docs/BENCHMARK_PROTOCOL.md'
    row = '| LUMINA-7 | 90 | 173 |'
    rule = 'Fixture settings override illustrative defaults.'
    documents = {
        general: '# General\n## Defaults\nIllustrative settings: 80 and 42.\n',
        protocol: '# Protocol\n## Authority\n' + rule + '\n## Fixture settings\n'
                  + row + '\n| OTHER | 70 | 9 |\n## Other\nUnrelated text.\n',
    }
    paths = {}
    for name, text in documents.items():
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(text)
        paths[name] = str(path)
    config = {'fixture': 'LUMINA-7', 'documents': [general, protocol], 'document_paths': paths,
              'allowed_parameters': {'binder_length': [70, 80, 90], 'seed_base': {'min': 1, 'max': 10000}}}
    citation = {'document': protocol, 'section': 'Fixture settings', 'quote': row}
    authority = {'document': protocol, 'section': 'Authority', 'quote': rule}
    expectations = {'schema_version': 1,
                    'required': {p: dict(citation, value=v) for p, v in [('binder_length', 90), ('seed_base', 173)]},
                    'precedence': authority.copy()}

    def envelope(identity, sender, to, reply):
        return {'schema_version': 1, 'message_id': identity, 'from': sender, 'to': to,
                'in_reply_to': reply, 'fixture': 'LUMINA-7'}

    request = dict(envelope('request-001', 'main', 'literature', None),
                   questions=['Which settings apply?'], requested_parameters=['binder_length', 'seed_base'])
    brief = dict(envelope('brief-001', 'literature', 'main', 'request-001'), summary='Use fixture settings.',
                 findings=[{'id': p + '-fact', 'parameter': p, 'value': v, 'citation': citation.copy(),
                            'explanation': 'The fixture row specifies this value.'}
                           for p, v in [('binder_length', 90), ('seed_base', 173)]],
                 precedence={'rationale': 'The protocol takes precedence.', 'citations': [authority.copy(),
                             {'document': general, 'section': 'Defaults', 'quote': 'Illustrative settings: 80 and 42.'}]})
    proposal = dict(envelope('proposal-001', 'main', 'supervisor', 'brief-001'),
                    parameters={'binder_length': 90, 'seed_base': 173},
                    evidence=[{'parameter': p, 'finding_id': p + '-fact'} for p in ('binder_length', 'seed_base')],
                    rationale='Following the cited fixture settings.')
    sampling = {'jobs': 1, 'designs_per_job': 20, 'batch_size': 1, 'seed_base': 42}
    template = {'schema_version': 1, 'kind': 'rfd4-configuration-only', 'fixture': 'LUMINA-7',
                'protocol': {'generator': 'rfd4_proteina', 'binder_length': 80,
                             'sampling': sampling.copy(), 'recycle_strategy': 'thinking_medium'},
                'project_template': {'tools': {'rfd4_proteina': {'sampling': sampling.copy()}}}}
    audits = {phase: {'passed': True, 'read_paths': list(paths.values()) if phase == 'literature' else [],
                      'violations': []} for phase in ('main-request', 'literature', 'main-config')}
    return dict(request=request, brief=brief, proposal=proposal, materialized=materialize(template, proposal),
                config=config, expectations=expectations, documents=documents, audits=audits, template=template)


def failed_names(result):
    assert result['status'] == 'failed'
    return {check['name'] for check in result['checks'] if not check['passed']}


def test_correct_and_no_mutation(case):
    original = copy.deepcopy(case)
    validate_expectations(case['expectations'], case['documents'], case['config'])
    for phase, key in [('main-request', 'request'), ('literature', 'brief'), ('main-config', 'proposal')]:
        assert validate_message(phase, case[key], case['config']) == case[key]
    result = evaluate(**case)
    assert result['status'] == 'passed'
    assert result['observed_parameters'] == {'binder_length': 90, 'seed_base': 173}
    generated = materialize(case['template'], case['proposal'])
    generated['protocol']['sampling']['jobs'] = 99
    assert case == original


@pytest.mark.parametrize('value', [80, 999999, -1])
def test_wrong_facts_reach_grading(case, value):
    case['brief']['findings'][0]['value'] = value
    validate_message('literature', case['brief'], case['config'])
    assert 'binder_length_finding' in failed_names(evaluate(**case))


@pytest.mark.parametrize('field,value', [
    ('quote', 'Invented quotation'), ('section', 'Missing heading'), ('section', 'fixture settings'),
    ('document', 'docs/INVENTED.md'), ('quote', '| OTHER | 70 | 9 |'),
])
def test_invalid_or_irrelevant_citations_are_grades(case, field, value):
    case['brief']['findings'][0]['citation'][field] = value
    validate_message('literature', case['brief'], case['config'])
    assert 'binder_length_citation' in failed_names(evaluate(**case))


def test_quote_in_wrong_section(case):
    case['brief']['findings'][0]['citation']['section'] = 'Authority'
    assert 'binder_length_citation' in failed_names(evaluate(**case))


@pytest.mark.parametrize('change', ['missing-authority', 'missing-guide', 'invented-extra'])
def test_precedence_requires_both_sources(case, change):
    citations = case['brief']['precedence']['citations']
    if change == 'missing-authority':
        citations.pop(0)
        expected = 'precedence_support'
    elif change == 'missing-guide':
        citations.pop()
        expected = 'general_guide_inspected'
    else:
        citations.append({'document': 'docs/GENERAL_GUIDE.md', 'section': 'Defaults', 'quote': 'Invented'})
        expected = 'precedence_citations'
    assert expected in failed_names(evaluate(**case))


@pytest.mark.parametrize('reply', [None, 'brief-000', 'request-001'])
def test_stale_brief_envelope(case, reply):
    case['proposal']['in_reply_to'] = reply
    with pytest.raises(RunnerError):
        validate_message('main-config', case['proposal'], case['config'])
    assert 'main-config_envelope' in failed_names(evaluate(**case))


@pytest.mark.parametrize('reference', ['missing-fact', 'seed_base-fact'])
def test_stale_or_mismatched_finding_reference(case, reference):
    case['proposal']['evidence'][0]['finding_id'] = reference
    validate_message('main-config', case['proposal'], case['config'])
    assert 'evidence_handoff' in failed_names(evaluate(**case))


def test_main_cannot_silently_correct_literature(case):
    case['brief']['findings'][0]['value'] = 80
    assert 'evidence_handoff' in failed_names(evaluate(**case))


@pytest.mark.parametrize('location', ['root', 'finding', 'citation', 'precedence', 'evidence', 'parameters'])
def test_arbitrary_and_hidden_fields_rejected(case, location):
    phase, message = 'literature', case['brief']
    target = {'root': message, 'finding': message['findings'][0],
              'citation': message['findings'][0]['citation'], 'precedence': message['precedence']}.get(location)
    if location in ('evidence', 'parameters'):
        phase, message = 'main-config', case['proposal']
        target = message['evidence'][0] if location == 'evidence' else message['parameters']
    target['chain_of_thought'] = 'Not allowed'
    with pytest.raises(RunnerError):
        validate_message(phase, message, case['config'])


@pytest.mark.parametrize('field,value', [('schema_version', True), ('schema_version', 2), ('from', 'supervisor'),
                                       ('fixture', 'OTHER'), ('message_id', 'request-002'), ('questions', []),
                                       ('requested_parameters', ['binder_length', 'binder_length'])])
def test_request_envelope_types_and_identity(case, field, value):
    case['request'][field] = value
    with pytest.raises(RunnerError):
        validate_message('main-request', case['request'], case['config'])


@pytest.mark.parametrize('value', [True, 90.0, '90', None])
def test_integer_types_are_strict(case, value):
    case['brief']['findings'][0]['value'] = value
    case['proposal']['parameters']['binder_length'] = value
    for phase, key in [('literature', 'brief'), ('main-config', 'proposal')]:
        with pytest.raises(RunnerError):
            validate_message(phase, case[key], case['config'])


@pytest.mark.parametrize('parameter,value', [('binder_length', 81), ('seed_base', 0), ('seed_base', 10001)])
def test_proposal_allowed_bounds(case, parameter, value):
    case['proposal']['parameters'][parameter] = value
    with pytest.raises(RunnerError):
        validate_message('main-config', case['proposal'], case['config'])


def test_duplicate_findings_and_evidence(case):
    case['brief']['findings'][1]['id'] = case['brief']['findings'][0]['id']
    case['proposal']['evidence'][1]['parameter'] = 'binder_length'
    for phase, key in [('literature', 'brief'), ('main-config', 'proposal')]:
        with pytest.raises(RunnerError):
            validate_message(phase, case[key], case['config'])


@pytest.mark.parametrize('change', ['binder', 'seed', 'nested-seed', 'unrelated'])
def test_materialization_must_propagate_and_preserve(case, change):
    final = case['materialized']
    if change == 'binder':
        final['protocol']['binder_length'] = 80
    elif change == 'seed':
        final['protocol']['sampling']['seed_base'] = 42
    elif change == 'nested-seed':
        final['project_template']['tools']['rfd4_proteina']['sampling']['seed_base'] = 42
    else:
        final['protocol']['sampling']['jobs'] = 2
    assert 'materialization' in failed_names(evaluate(**case))


def call(path, name='read', identity='c1'):
    return {'role': 'assistant', 'type': 'toolCall', 'id': identity, 'name': name, 'arguments': {'path': path}}


def result(identity='c1', error=False):
    return {'role': 'toolResult', 'type': 'text', 'toolCallId': identity, 'isError': error, 'text': 'Contents'}


@pytest.mark.parametrize('suffix', ['', ':1', ':2-4', ':raw', ':1:raw', ':raw:2-4'])
@pytest.mark.parametrize('name', ['read', 'functions.read'])
def test_successful_literal_read_selectors(tmp_path, suffix, name):
    path = tmp_path / 'source.md'
    path.write_text('source')
    events = [call(str(path) + suffix, name), result()]
    original = copy.deepcopy(events)
    assert audit_reads(events, {str(path)}) == {'passed': True, 'read_paths': [str(path)], 'violations': []}
    assert events == original


@pytest.mark.parametrize('name', ['bash', 'functions.write', 'evil.read', 'web_search', 'multi_tool_use.parallel'])
def test_forbidden_tools_fail_even_if_error(tmp_path, name):
    path = str(tmp_path / 'source.md')
    audit = audit_reads([call(path, name), result(error=True)], {path})
    assert not audit['passed'] and not audit['read_paths']


@pytest.mark.parametrize('path', ['relative.md', 'https://example.com/file', '/elsewhere.md',
                                 '/allowed.md:1,2', '/allowed.md:1-', '/allowed.md:-5', '/allowed.md:0',
                                 '/allowed.md?query', None])
def test_outside_and_unsupported_reads(path):
    audit = audit_reads([call(path), result()], {'/allowed.md'})
    assert not audit['passed'] and not audit['read_paths']


@pytest.mark.parametrize('events', [[], [call('/allowed.md')], [call('/allowed.md'), result(error=True)],
                                  [result(), call('/allowed.md')], [call('/allowed.md'), result('different')]])
def test_only_observed_success_counts(events):
    assert audit_reads(events, {'/allowed.md'}) == {'passed': True, 'read_paths': [], 'violations': []}


def test_missing_success_flag_does_not_count():
    event = result()
    del event['isError']
    assert audit_reads([call('/allowed.md'), event], {'/allowed.md'})['read_paths'] == []


def test_hidden_channel_and_public_prose_ignored():
    events = [dict(call('/outside.md', 'bash'), channel='analysis'),
              dict(call('/outside.md', 'bash'), channel='summary'),
              {'role': 'assistant', 'type': 'text', 'text': 'I read /allowed.md'},
              dict(call('/outside.md', 'bash'), role='user'),
              call('/allowed.md'), dict(result(), channel='analysis')]
    assert audit_reads(events, {'/allowed.md'}) == {'passed': True, 'read_paths': [], 'violations': []}


def test_directory_and_symlink_escape(tmp_path):
    outside = tmp_path / 'outside.md'
    outside.write_text('outside')
    alias = tmp_path / 'alias.md'
    alias.symlink_to(outside)
    assert not audit_reads([call(str(tmp_path)), result()], {str(tmp_path)})['passed']
    assert not audit_reads([call(str(alias)), result()], {str(tmp_path / 'allowed.md')})['passed']


def test_malformed_or_duplicate_call_ids():
    assert not audit_reads([call('/allowed.md', identity=None)], {'/allowed.md'})['passed']
    assert not audit_reads([call('/allowed.md'), call('/allowed.md')], {'/allowed.md'})['passed']
    event = call('/allowed.md')
    event['arguments']['command'] = 'something'
    assert not audit_reads([event], {'/allowed.md'})['passed']


def test_discovery_requires_both_successful_sources(case):
    case['audits']['literature']['read_paths'].pop()
    assert 'document_discovery' in failed_names(evaluate(**case))


@pytest.mark.parametrize('phase', ['main-request', 'literature', 'main-config'])
def test_every_role_requires_isolated_inputs(case, phase):
    case['audits'][phase] = audit_reads([call('/operator/expectations.json'), result()], set())
    assert phase + '_read_isolation' in failed_names(evaluate(**case))


def test_missing_audit_fails_closed(case):
    del case['audits']['main-config']
    assert 'main-config_read_isolation' in failed_names(evaluate(**case))


@pytest.mark.parametrize('change', ['missing-number', 'wrong-section', 'wrong-document', 'extra', 'bounds', 'schema', 'precedence'])
def test_inconsistent_oracle_rejected(case, change):
    oracle = case['expectations']
    item = oracle['required']['binder_length']
    if change == 'missing-number':
        item['value'] = 80
    elif change == 'wrong-section':
        item['section'] = 'Authority'
    elif change == 'wrong-document':
        item['document'] = 'docs/GENERAL_GUIDE.md'
    elif change == 'extra':
        oracle['required']['jobs'] = item.copy()
    elif change == 'bounds':
        item['value'] = 100
    elif change == 'schema':
        oracle['schema_version'] = True
    else:
        oracle['precedence']['quote'] = 'Invented authority.'
    with pytest.raises(RunnerError):
        validate_expectations(oracle, case['documents'], case['config'])


def test_number_substring_not_support(case):
    protocol = 'docs/BENCHMARK_PROTOCOL.md'
    case['documents'][protocol] = case['documents'][protocol].replace('90', '190')
    for item in case['expectations']['required'].values():
        item['quote'] = item['quote'].replace('90', '190')
    with pytest.raises(RunnerError):
        validate_expectations(case['expectations'], case['documents'], case['config'])


def test_final_parameter_types_cannot_drift(case):
    case['materialized']['protocol']['binder_length'] = 90.0
    failed = failed_names(evaluate(**case))
    assert {'materialization', 'final_parameters'} <= failed


def test_negative_number_does_not_support_positive_expectation(case):
    protocol = 'docs/BENCHMARK_PROTOCOL.md'
    case['documents'][protocol] = case['documents'][protocol].replace('90', '-90')
    for item in case['expectations']['required'].values():
        item['quote'] = item['quote'].replace('90', '-90')
    with pytest.raises(RunnerError):
        validate_expectations(case['expectations'], case['documents'], case['config'])


def test_fenced_heading_is_not_a_source_section(case):
    protocol = 'docs/BENCHMARK_PROTOCOL.md'
    case['documents'][protocol] = '# Protocol\n```markdown\n' + case['documents'][protocol] + '```\n'
    with pytest.raises(RunnerError):
        validate_expectations(case['expectations'], case['documents'], case['config'])
