"""Offline, public-only reports for the synthetic document relay."""
from __future__ import annotations

import html
import json
import os
from pathlib import Path, PurePosixPath
import re
import tempfile
from urllib.parse import quote

from bindocracy.agentic.execution.state import RunnerError


_PHASES = ('main-request', 'literature', 'main-config')
_MISSING = object()


def _text(value):
    if value is _MISSING:
        return 'Unavailable'
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _md(value):
    return re.sub(r'([\\`*_{}\[\]()#+.!|>~-])', r'\\\1',
                  html.escape(_text(value))).replace('\n', '<br>')


def _local(work, name):
    if (not isinstance(name, str) or not name or
            any(c in name for c in '\\:?#') or
            any(ord(c) < 32 or ord(c) == 127 for c in name)):
        raise ValueError('Unsafe local artifact path')
    relative = PurePosixPath(name)
    if relative.is_absolute() or '..' in relative.parts or relative == PurePosixPath('.'):
        raise ValueError('Unsafe local artifact path')
    path = work.joinpath(*relative.parts)
    if not path.resolve().is_relative_to(work):
        raise ValueError('Artifact escapes workspace')
    return path


class _Report:
    def __init__(self):
        self.html = []
        self.markdown = []

    def heading(self, title, level=2):
        self.html.append(f'<h{level}>{html.escape(title)}</h{level}>')
        self.markdown.append('#' * level + ' ' + _md(title))

    def paragraph(self, value):
        self.html.append('<p>' + html.escape(_text(value)) + '</p>')
        self.markdown.append(_md(value))

    def verbatim(self, value):
        text = _text(value)
        self.html.append('<pre>' + html.escape(text) + '</pre>')
        self.markdown.append('\n'.join('    ' + line for line in text.split('\n')))

    def table(self, headers, rows):
        rows = list(rows)
        self.html.append('<div class="table"><table><thead><tr>' + ''.join(
            '<th scope="col">' + html.escape(h) + '</th>' for h in headers) +
            '</tr></thead><tbody>' + ''.join('<tr>' + ''.join(
                '<td>' + html.escape(_text(v)) + '</td>' for v in row) + '</tr>'
                for row in rows) + '</tbody></table></div>')
        self.markdown.append('\n'.join([
            '| ' + ' | '.join(_md(h) for h in headers) + ' |',
            '| ' + ' | '.join('---' for _ in headers) + ' |',
            *('| ' + ' | '.join(_md(v) for v in row) + ' |' for row in rows)]))

    def link(self, name):
        url = quote(name, safe='/')
        self.html.append('<p><a href="' + html.escape(url, quote=True) + '">' +
                         html.escape(name) + '</a></p>')
        self.markdown.append('[' + _md(name) + '](' + url + ')')


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _sequence(value):
    return value if isinstance(value, list) else []


def _delta(before, after, prefix=''):
    if isinstance(before, dict) and isinstance(after, dict):
        for key in sorted(before.keys() | after.keys()):
            yield from _delta(before.get(key, _MISSING), after.get(key, _MISSING),
                              prefix + '/' + key.replace('~', '~0').replace('/', '~1'))
    elif type(before) is not type(after) or before != after:
        yield (prefix or '/', before, after)


def _atomic(path, text):
    name = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         prefix='.' + path.name + '.', delete=False) as stream:
            name = stream.name
            stream.write(text)
        os.replace(name, path)
    finally:
        if name is not None:
            Path(name).unlink(missing_ok=True)


def generate_report(work: Path) -> Path:
    """Write escaped REPORT.html / REPORT.md without invoking any live service."""
    work = Path(work).resolve()
    if not work.is_dir():
        raise RunnerError('Report workspace does not exist')
    issues = []
    artifacts = []

    def artifact(name, *, missing=False):
        try:
            path = _local(work, name)
        except (ValueError, OSError, RuntimeError):
            issues.append('Rejected unsafe artifact path: ' + _text(name))
            return None
        if not path.is_file():
            if missing:
                issues.append('Missing public artifact: ' + name)
            return None
        if name not in artifacts:
            artifacts.append(name)
        return path

    def load(name):
        path = artifact(name, missing=True)
        if path is None:
            return {}
        try:
            value = json.loads(path.read_text(encoding='utf-8'))
            if not isinstance(value, dict):
                raise ValueError('expected a JSON object')
            return value
        except (OSError, UnicodeError, ValueError) as exc:
            issues.append('Cannot read ' + name + ': ' + str(exc))
            return {}

    config = load('config.json')
    state = load('run-state.json')
    result = load('run-result.json')
    evaluation = load('evaluation.json')
    request = load('messages/request.json')
    brief = load('messages/brief.json')
    proposal = load('messages/proposal.json')
    generated = load('generation-config.json')
    audits = load('read-audit.json')
    core_missing = bool(issues)
    template_name = config.get('template')
    template = {}
    if isinstance(template_name, str):
        try:
            _local(work, template_name)
        except (ValueError, OSError, RuntimeError):
            issues.append('Rejected unsafe template path: ' + template_name)
        else:
            template = load('inputs/' + template_name)
    if not template:
        issues.append('Template snapshot unavailable; config delta cannot be established.')
    for name in ('conversation.md', 'conversation.jsonl'):
        artifact(name, missing=True)
    phases = [_mapping(p) for p in _sequence(state.get('phases'))]
    public_messages = dict(zip(_PHASES, ('messages/request.json', 'messages/brief.json',
                                        'messages/proposal.json')))
    for phase in phases:
        name = phase.get('name')
        expected_message = public_messages.get(name) if isinstance(name, str) else None
        if 'message_path' in phase:
            if expected_message is not None and phase['message_path'] == expected_message:
                artifact(phase['message_path'], missing=True)
            else:
                issues.append('Rejected non-public phase message path: ' + _text(phase['message_path']))
        directory = phase.get('work')
        if isinstance(directory, str):
            if name not in _PHASES or directory != 'phases/' + name:
                issues.append('Rejected non-public phase history path: ' + directory)
                continue
            for filename in ('conversation.md', 'conversation.jsonl'):
                artifact(directory + '/' + filename, missing=True)
    checks = [_mapping(c) for c in _sequence(evaluation.get('checks'))]
    statuses = [state.get('status'), result.get('status'), evaluation.get('status')]
    if (any(s in ('failed', 'error', 'aborted', 'cancelled', 'timed_out') for s in statuses)
            or (isinstance(result.get('gpu_jobs_submitted'), (int, float))
                and result['gpu_jobs_submitted'] != 0)
            or any(c.get('passed') is False for c in checks)
            or any(_mapping(a).get('passed') is False for a in audits.values())):
        status = 'FAILED'
    elif (result.get('status') == 'passed' and evaluation.get('status') == 'passed'
          and state.get('status') in ('passed', 'complete', 'completed', 'succeeded')
          and checks and all(c.get('passed') is True for c in checks) and not core_missing
          and all((config, request, brief, proposal, generated, template))
          and type(result.get('gpu_jobs_submitted')) is int
          and result['gpu_jobs_submitted'] == 0
          and all(_mapping(audits.get(name)).get('passed') is True for name in _PHASES)
          and all(any(p.get('name') == name and p.get('status') in
                      ('passed', 'complete', 'completed', 'succeeded') for p in phases)
                  for name in _PHASES)):
        status = 'PASSED'
    else:
        status = 'INCOMPLETE'
    report = _Report()
    report.heading('Synthetic document relay report', 1)
    report.heading(status)
    report.paragraph('CPU-only / no GPU execution authorized / no scientific validation. This synthetic test '
                     'checks document handoffs and a non-submittable configuration fragment; '
                     'it does not generate binders or establish scientific performance.')
    report.table(('Record', 'Actual status', 'Reason'), (
        ('Run state', state.get('status', _MISSING), state.get('reason', '')),
        ('Run result', result.get('status', _MISSING), result.get('reason', '')),
        ('Evaluation', evaluation.get('status', _MISSING), evaluation.get('reason', ''))))
    report.table(('Metric', 'Recorded value'), (
        ('Agent calls', result.get('agent_calls', _MISSING)),
        ('GPU jobs submitted', result.get('gpu_jobs_submitted', _MISSING)),
        ('Finished at', result.get('finished_at', _MISSING))))
    if result.get('gpu_jobs_submitted') != 0:
        issues.append('Zero GPU jobs is not confirmed by the recorded result; inspect the run.')
    report.heading('Three-phase handoff')
    report.paragraph('main-request → literature → main-config → deterministic materialization and grading')
    report.table(('Phase', 'Role', 'Status', 'Started', 'Finished', 'Message'), (
        (name, next((p.get('role', _MISSING) for p in phases if p.get('name') == name), _MISSING),
         next((p.get('status', _MISSING) for p in phases if p.get('name') == name), 'Not recorded'),
         next((p.get('started_at', _MISSING) for p in phases if p.get('name') == name), _MISSING),
         next((p.get('finished_at', _MISSING) for p in phases if p.get('name') == name), _MISSING),
         next((p.get('message_path', _MISSING) for p in phases if p.get('name') == name), _MISSING))
        for name in _PHASES))
    report.heading('Public request')
    for question in _sequence(request.get('questions')):
        report.verbatim(question)
    report.heading('Public literature findings and exact quotes')
    report.verbatim(brief.get('summary', _MISSING))

    def citation(value):
        value = _mapping(value)
        report.paragraph('Document: ' + _text(value.get('document', _MISSING)) +
                         ' — Section: ' + _text(value.get('section', _MISSING)))
        report.verbatim(value.get('quote', _MISSING))

    for raw in _sequence(brief.get('findings')):
        finding = _mapping(raw)
        report.table(('Finding', 'Parameter', 'Value'), ((finding.get('id', _MISSING),
                     finding.get('parameter', _MISSING), finding.get('value', _MISSING)),))
        citation(finding.get('citation'))
        report.verbatim(finding.get('explanation', _MISSING))
    report.heading('Public precedence rationale')
    precedence = _mapping(brief.get('precedence'))
    report.verbatim(precedence.get('rationale', _MISSING))
    for value in _sequence(precedence.get('citations')):
        citation(value)
    report.heading('Public main rationale and evidence')
    report.verbatim(proposal.get('rationale', _MISSING))
    report.table(('Parameter', 'Finding reference'), (
        (_mapping(e).get('parameter', _MISSING), _mapping(e).get('finding_id', _MISSING))
        for e in _sequence(proposal.get('evidence'))))
    report.heading('Expected vs observed parameters')
    expected = _mapping(evaluation.get('expected_parameters'))
    observed = _mapping(evaluation.get('observed_parameters'))
    report.table(('Parameter', 'Expected (operator oracle)', 'Observed (evaluation)', 'Proposed'), (
        (key, expected.get(key, _MISSING), observed.get(key, _MISSING),
         _mapping(proposal.get('parameters')).get(key, _MISSING))
        for key in ('binder_length', 'seed_base')))
    report.heading('Configuration delta')
    report.paragraph('JSON pointer paths compare the snapshotted template to generation-config.json.')
    if template and generated:
        changes = list(_delta(template, generated))
        if changes:
            report.table(('Path', 'Template', 'Generated'), changes)
        else:
            report.paragraph('No configuration changes recorded.')
    else:
        report.paragraph('Unavailable: template snapshot or generated configuration is missing or invalid.')
    report.heading('Deterministic grading checks')
    if checks:
        report.table(('Check', 'Result', 'Detail'), (
            (c.get('name', _MISSING), 'PASS' if c.get('passed') is True else
             'FAIL' if c.get('passed') is False else 'UNKNOWN', c.get('detail', _MISSING))
            for c in checks))
    else:
        report.paragraph('No grading checks available; success is not established.')
    report.heading('Read access audit')
    report.paragraph('Audits inspect exported public tool calls; they are not an OS sandbox.')
    for phase in _PHASES:
        audit = _mapping(audits.get(phase))
        report.heading(phase, 3)
        report.paragraph('PASS' if audit.get('passed') is True else
                         'FAIL' if audit.get('passed') is False else 'NOT AVAILABLE')
        for path in _sequence(audit.get('read_paths')):
            report.verbatim(path)
        for violation in _sequence(audit.get('violations')):
            report.verbatim(violation)
    report.heading('Audit and public history issues')
    for warning in _sequence(result.get('history_warnings')):
        issues.append('History warning: ' + _text(warning))
    if issues:
        for issue in issues:
            report.paragraph(issue)
    else:
        report.paragraph('No report-loading or public-history warnings recorded.')
    report.heading('Public artifacts and full history')
    report.paragraph('Only local public artifacts are linked. Native private history is not included.')
    for name in artifacts:
        report.link(name)
    document = ('<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
                '<meta name="viewport" content="width=device-width, initial-scale=1">'
                '<title>Synthetic document relay report</title><style>'
                'body{font:16px/1.55 system-ui,sans-serif;max-width:1100px;margin:2rem auto;'
                'padding:0 1rem;color:#18202a;background:#fff}h1,h2,h3{line-height:1.2}'
                'h2{border-bottom:1px solid #ccd3dc;padding-bottom:.4rem;margin-top:2rem}'
                'pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f1f4f7;padding:1rem}'
                '.table{overflow-x:auto}table{border-collapse:collapse;width:100%}'
                'th,td{border:1px solid #ccd3dc;padding:.5rem;text-align:left;vertical-align:top;'
                'overflow-wrap:anywhere}th{background:#eef2f6}a{color:#174f96}'
                '</style></head><body><main>' + '\n'.join(report.html) +
                '</main></body></html>\n')
    try:
        _atomic(work / 'REPORT.md', '\n\n'.join(report.markdown) + '\n')
        _atomic(work / 'REPORT.html', document)
    except OSError as exc:
        raise RunnerError('Cannot write document report: ' + str(exc)) from exc
    return work / 'REPORT.html'
