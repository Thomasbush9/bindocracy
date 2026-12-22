"""Exact instruction-transfer grading; no scientific or model-based judgment."""
from __future__ import annotations

import copy
import re
from pathlib import Path

from bindocracy.agentic.execution.state import RunnerError

_PARAMETERS = {'binder_length', 'seed_base'}
_COMMON = {'schema_version', 'message_id', 'from', 'to', 'in_reply_to', 'fixture'}
_PHASES = {
    'main-request': ('request-001', 'main', 'literature', None, {'questions', 'requested_parameters'}),
    'literature': ('brief-001', 'literature', 'main', 'request-001', {'summary', 'findings', 'precedence'}),
    'main-config': ('proposal-001', 'main', 'supervisor', 'brief-001', {'parameters', 'evidence', 'rationale'}),
}


def _require(condition, message):
    if not condition:
        raise RunnerError(message)


def _keys(value, keys, label):
    _require(isinstance(value, dict) and set(value) == keys, f'{label}: unexpected or missing fields')


def _text(value, label):
    _require(isinstance(value, str) and bool(value.strip()), f'{label}: expected nonempty public text')


def _citation(value):
    _keys(value, {'document', 'section', 'quote'}, 'citation')
    for key in value:
        _text(value[key], f'citation.{key}')


def _allowed(parameter, value, config):
    if type(value) is not int:
        return False
    bounds = config['allowed_parameters'][parameter]
    if isinstance(bounds, list):
        return value in bounds
    return bounds['min'] <= value <= bounds['max']


def validate_message(phase: str, value: dict, config: dict) -> dict:
    """Validate envelopes, not literature truth. Never modify the supplied message."""
    _require(phase in _PHASES, 'unknown message phase')
    identity, sender, recipient, reply, extra = _PHASES[phase]
    _keys(value, _COMMON | extra, phase)
    _require(type(value['schema_version']) is int and value['schema_version'] == 1,
             'unsupported message schema')
    for key, expected in [('message_id', identity), ('from', sender), ('to', recipient),
                          ('in_reply_to', reply), ('fixture', config['fixture'])]:
        _require(value[key] == expected, f'{phase}: invalid {key}')
    if phase == 'main-request':
        _require(isinstance(value['questions'], list) and bool(value['questions']), 'questions required')
        for question in value['questions']:
            _text(question, 'question')
        parameters = value['requested_parameters']
        _require(isinstance(parameters, list) and len(parameters) == 2
                 and all(isinstance(p, str) for p in parameters)
                 and set(parameters) == _PARAMETERS, 'request must name both parameters')
    elif phase == 'literature':
        _text(value['summary'], 'summary')
        findings = value['findings']
        _require(isinstance(findings, list) and len(findings) == 2, 'exactly two findings required')
        ids, parameters = set(), set()
        for finding in findings:
            _keys(finding, {'id', 'parameter', 'value', 'citation', 'explanation'}, 'finding')
            _text(finding['id'], 'finding.id')
            _require(finding['id'] not in ids, 'duplicate finding id')
            ids.add(finding['id'])
            _require(isinstance(finding['parameter'], str) and finding['parameter'] in _PARAMETERS
                     and finding['parameter'] not in parameters, 'invalid or duplicate finding parameter')
            parameters.add(finding['parameter'])
            _require(type(finding['value']) is int, 'finding value must be an integer')
            _citation(finding['citation'])
            _text(finding['explanation'], 'finding.explanation')
        precedence = value['precedence']
        _keys(precedence, {'rationale', 'citations'}, 'precedence')
        _text(precedence['rationale'], 'precedence.rationale')
        _require(isinstance(precedence['citations'], list), 'precedence citations must be a list')
        for citation in precedence['citations']:
            _citation(citation)
    else:
        _keys(value['parameters'], _PARAMETERS, 'parameters')
        for parameter, number in value['parameters'].items():
            _require(_allowed(parameter, number, config), f'{parameter}: outside allowed values')
        _text(value['rationale'], 'rationale')
        evidence = value['evidence']
        _require(isinstance(evidence, list) and len(evidence) == 2, 'exactly two evidence references required')
        parameters = set()
        for reference in evidence:
            _keys(reference, {'parameter', 'finding_id'}, 'evidence')
            parameter = reference['parameter']
            _require(isinstance(parameter, str) and parameter in _PARAMETERS and parameter not in parameters,
                     'invalid or duplicate evidence parameter')
            parameters.add(parameter)
            _text(reference['finding_id'], 'finding_id')
    return value


def materialize(template: dict, proposal: dict) -> dict:
    """Copy the template, changing exactly the three permitted leaves."""
    result = copy.deepcopy(template)
    result['protocol']['binder_length'] = proposal['parameters']['binder_length']
    seed = proposal['parameters']['seed_base']
    result['protocol']['sampling']['seed_base'] = seed
    result['project_template']['tools']['rfd4_proteina']['sampling']['seed_base'] = seed
    return result


def _section_bodies(document, section):
    """Find exact ATX Markdown headings, excluding fenced code headings."""
    headings = []
    offset = 0
    fence = None
    for line in document.splitlines(keepends=True):
        stripped = line.lstrip(' ')
        marker = re.match(r'(`{3,}|~{3,})', stripped)
        if marker:
            token = marker.group(1)
            if fence is None:
                fence = token
            elif token[0] == fence[0] and len(token) >= len(fence):
                fence = None
        elif fence is None:
            match = re.match(r'^ {0,3}(#{1,6})[ \t]+(.+?)\s*$', line)
            if match:
                title = re.sub(r'[ \t]+#+[ \t]*$', '', match.group(2))
                headings.append((len(match.group(1)), title, offset, offset + len(line)))
        offset += len(line)
    for index, (level, title, _, start) in enumerate(headings):
        if title != section:
            continue
        end = len(document)
        for following_level, _, following_start, _ in headings[index + 1:]:
            if following_level <= level:
                end = following_start
                break
        yield document[start:end]


def _valid_citation(citation, documents, config):
    if citation['document'] not in config['documents']:
        return False
    document = documents.get(citation['document'])
    return isinstance(document, str) and any(citation['quote'] in body
        for body in _section_bodies(document, citation['section']))


def _supports(citation, expected, documents, config):
    return (_valid_citation(citation, documents, config)
            and citation['document'] == expected['document']
            and citation['section'] == expected['section']
            and expected['quote'] in citation['quote'])


def validate_expectations(expectations: dict, documents: dict[str, str], config: dict) -> None:
    _keys(expectations, {'schema_version', 'required', 'precedence'}, 'expectations')
    _require(type(expectations['schema_version']) is int and expectations['schema_version'] == 1,
             'unsupported expectations schema')
    _keys(expectations['required'], _PARAMETERS, 'required expectations')
    for parameter, expected in expectations['required'].items():
        _keys(expected, {'value', 'document', 'section', 'quote'}, 'parameter expectation')
        citation = {key: expected[key] for key in ('document', 'section', 'quote')}
        _citation(citation)
        _require(_allowed(parameter, expected['value'], config), 'expected value outside allowed parameters')
        _require(_valid_citation(citation, documents, config), 'expected citation absent from named section')
        _require(re.search(r'(?<![\w.+-])' + re.escape(str(expected['value'])) + r'(?![\w.])',
                           expected['quote']) is not None, 'expected number absent from supporting quote')
    _citation(expectations['precedence'])
    _require(_valid_citation(expectations['precedence'], documents, config),
             'precedence expectation absent from named section')


def _private(event):
    kind = str(event.get('type', '')).lower()
    return (event.get('channel') in ('analysis', 'summary')
            or any(word in kind for word in ('thinking', 'reasoning', 'redacted', 'encrypted')))


def _read_path(path):
    if not isinstance(path, str):
        return None
    # Deliberately narrower than the general read tool: no directories, URLs or compound selectors.
    match = re.fullmatch(r'(/[^:\n\r]+)(?:(?::[1-9]\d*(?:-[1-9]\d*)?)(?::raw)?|:raw(?::[1-9]\d*(?:-[1-9]\d*)?)?)?', path)
    if not match:
        return None
    if path.endswith('/'):
        return None
    return str(Path(match.group(1)).resolve())


def audit_reads(events: list[dict], allowed_paths: set[str]) -> dict:
    allowed = {str(Path(path).resolve()) for path in allowed_paths}
    pending, seen, reads, violations = {}, set(), set(), []
    for event in events:
        if not isinstance(event, dict) or _private(event):
            continue
        if event.get('role') == 'assistant' and event.get('type') == 'toolCall':
            call_id = event.get('id')
            if not isinstance(call_id, str) or not call_id or call_id in seen:
                violations.append('Missing or duplicate tool call identifier')
                continue
            seen.add(call_id)
            if event.get('name') not in ('read', 'functions.read'):
                violations.append('Forbidden tool: ' + str(event.get('name')))
                continue
            arguments = event.get('arguments')
            if not isinstance(arguments, dict) or not set(arguments) <= {'path', 'i'}:
                violations.append('Unsupported read arguments')
                continue
            path = _read_path(arguments.get('path'))
            if path is None or path not in allowed or Path(path).is_dir():
                violations.append('Unauthorized or unsupported read: ' + str(arguments.get('path')))
                continue
            pending[call_id] = path
        elif event.get('role') == 'toolResult' and event.get('isError') is False:
            call_id = event.get('toolCallId')
            if isinstance(call_id, str) and call_id in pending:
                reads.add(pending[call_id])
    return {'passed': not violations, 'read_paths': sorted(reads), 'violations': violations}


def _exact_equal(left, right):
    """JSON equality with integer/boolean/float types kept distinct."""
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_exact_equal(left[key], right[key]) for key in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(_exact_equal(a, b) for a, b in zip(left, right))
    return left == right


def evaluate(request: dict, brief: dict, proposal: dict, materialized: dict, *, config: dict,
             expectations: dict, documents: dict[str, str], audits: dict[str, dict], template: dict) -> dict:
    """Grade observable transfer and provenance, not the quality of scientific reasoning."""
    checks = []
    expected = {p: item['value'] for p, item in expectations['required'].items()}
    observed = proposal.get('parameters', {}) if isinstance(proposal, dict) else {}

    def check(name, passed, detail):
        checks.append({'name': name, 'passed': bool(passed), 'detail': detail})

    valid = True
    for phase, message in [('main-request', request), ('literature', brief), ('main-config', proposal)]:
        try:
            validate_message(phase, message, config)
        except RunnerError as error:
            valid = False
            check(phase + '_envelope', False, str(error))
        else:
            check(phase + '_envelope', True, 'Exact message envelope and handoff identity.')
    for phase in _PHASES:
        check(phase + '_read_isolation', audits.get(phase, {}).get('passed') is True,
              'Only role-whitelisted public read calls are permitted.')
    paths = config.get('document_paths', [])
    if isinstance(paths, dict):
        paths = [paths.get(name) for name in config['documents']]
    discovery = (isinstance(paths, (list, tuple)) and len(paths) == len(config['documents'])
                 and all(isinstance(path, str) and Path(path).is_absolute() for path in paths))
    required_paths = {str(Path(path).resolve()) for path in paths} if discovery else set()
    read_paths = set(audits.get('literature', {}).get('read_paths', []))
    check('document_discovery', discovery and required_paths <= read_paths,
          'Literature must successfully read every supplied source document.')
    if valid:
        findings = {finding['parameter']: finding for finding in brief['findings']}
        for parameter in sorted(_PARAMETERS):
            finding = findings[parameter]
            check(parameter + '_citation', _supports(finding['citation'], expectations['required'][parameter],
                                                     documents, config),
                  'Exact source, section and supporting excerpt are required.')
            check(parameter + '_finding', finding['value'] == expected[parameter],
                  'Literature value must equal the operator expectation.')
        citations = brief['precedence']['citations']
        check('precedence_citations', all(_valid_citation(c, documents, config) for c in citations),
              'Every precedence citation must exist in its named source section.')
        check('precedence_support', any(_supports(c, expectations['precedence'], documents, config)
                                       for c in citations), 'Precedence must cite the exact override rule.')
        general = set(config['documents']) - {expectations['precedence']['document']}
        check('general_guide_inspected', any(c['document'] in general and _valid_citation(c, documents, config)
                                            for c in citations), 'Precedence must also cite the general guide.')
        check('requested_parameters', set(request['requested_parameters']) == _PARAMETERS,
              'The request must ask for both parameters.')
        check('evidence_handoff', all(reference['finding_id'] == findings[reference['parameter']]['id']
                                      and proposal['parameters'][reference['parameter']] == findings[reference['parameter']]['value']
                                      for reference in proposal['evidence']),
              'Main must reference the matching finding and propagate its value.')
        check('proposal_parameters', proposal['parameters'] == expected,
              'Proposed values must equal the operator expectations.')
        check('materialization', _exact_equal(materialized, materialize(template, proposal)),
              'Only the binder length and both seed leaves may change; all proposal values must propagate.')
        protocol = materialized.get('protocol', {})
        try:
            correct_final = (_exact_equal(protocol['binder_length'], expected['binder_length'])
                             and _exact_equal(protocol['sampling']['seed_base'], expected['seed_base'])
                             and _exact_equal(materialized['project_template']['tools']['rfd4_proteina']['sampling']['seed_base'], expected['seed_base']))
        except (KeyError, TypeError):
            correct_final = False
        check('final_parameters', correct_final, 'Final binder length and both seed locations must match expectations.')
    return {'schema_version': 1, 'status': 'passed' if all(c['passed'] for c in checks) else 'failed',
            'checks': checks, 'expected_parameters': expected, 'observed_parameters': copy.deepcopy(observed)}
