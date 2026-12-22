"""Offline reports from saved research events; never infer scientific measurements."""
from __future__ import annotations

import json
import math
from collections import defaultdict
from html import escape
from pathlib import Path

from . import spending


def _text(value) -> str:
    return str(value) if value is not None else 'Not recorded'


def _json(value) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False, default=str)


def _pre(value) -> str:
    return '<pre>' + escape(value if isinstance(value, str) else _json(value)) + '</pre>'


def _measurements(actions: list[dict]) -> tuple[dict[tuple, list[float]], list[str]]:
    groups = defaultdict(list)
    observed, conflicts = {}, set()
    incomplete = 0
    for action in actions:
        result = action.get('result', {})
        if not isinstance(result, dict):
            continue
        for row in result.get('measurements', []):
            if not isinstance(row, dict) or not isinstance(row.get('metric'), str):
                continue
            value = row.get('value')
            if (type(value) not in (int, float) or not math.isfinite(value)
                    or not row.get('candidate_id') or not row.get('run_id')):
                incomplete += 1
                continue
            # Re-inspecting a run does not create new independent measurements.
            key = tuple(_text(row.get(field)) for field in
                        ('metric', 'evaluator', 'replicate', 'run_id', 'protocol', 'candidate_id'))
            if key in observed and observed[key] != value:
                conflicts.add(key)
            observed[key] = value
    for key, value in observed.items():
        if key not in conflicts:
            groups[key[:-1]].append(value)
    warnings = []
    if incomplete:
        warnings.append(f'{incomplete} non-finite or unidentified measurement rows omitted from plots; raw evidence retained.')
    if conflicts:
        warnings.append(f'{len(conflicts)} conflicting measurement identities omitted from plots; inspect native results.')
    return groups, warnings


def _histogram(label: str, values: list[float]) -> str:
    low, high = min(values), max(values)
    bins = [0] * (12 if high > low else 1)
    for value in values:
        index = min(len(bins) - 1, int((value - low) / (high - low) * len(bins))) if high > low else 0
        bins[index] += 1
    bars = []
    width = 600 / len(bins)
    for index, count in enumerate(bins):
        height = 130 * count / max(bins)
        bars.append(f'<rect x="{40 + index * width:.2f}" y="{160 - height:.2f}" '
                    f'width="{max(1, width - 3):.2f}" height="{height:.2f}" fill="var(--accent)">'
                    f'<title>{count} measurements</title></rect>')
    return ('<figure><figcaption>' + escape(label) + f' · n={len(values)}</figcaption>'
            '<svg viewBox="0 0 680 205" role="img" aria-label="Observed metric distribution">'
            '<title>' + escape(label) + '</title>' + ''.join(bars)
            + '<path d="M40 160H640" stroke="currentColor"/>'
            + f'<text x="40" y="185" fill="currentColor">{low:.5g}</text>'
            + f'<text x="640" y="185" text-anchor="end" fill="currentColor">{high:.5g}</text>'
            + '</svg></figure>')


def _budget_rows(config: dict, state: dict) -> list[tuple[str, object, object]]:
    ledger = state.get('budgets', {})
    limits = ledger.get('limits', config.get('limits', {}))
    calls = ledger.get('calls', [])
    compute = ledger.get('compute', [])
    tokens = sum(call.get('charged_tokens', call.get('reserved_tokens', 0)) for call in calls)
    return [
        ('Agent activations', len(calls), limits.get('max_agent_calls')),
        ('Tokens charged / conservatively reserved', tokens, limits.get('max_tokens')),
        ('Reserved GPU-hours (not measured utilization)', sum(row.get('gpu_hours', 0) for row in compute), limits.get('max_gpu_hours')),
        ('Reserved CPU-hours (not measured utilization)', sum(row.get('cpu_hours', 0) for row in compute), limits.get('max_cpu_hours')),
        ('Roles', len(state.get('roles', config.get('roles', {}))), limits.get('max_roles')),
    ]


def render(work: Path, config: dict, state: dict, *, output: Path | None = None) -> dict[str, str]:
    """Render saved public evidence; optional output leaves live workspace reports alone."""
    work = Path(work)
    destination = work if output is None else Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    actions = state.get('actions', [])
    turns = state.get('turns', [])
    rows = _budget_rows(config, state)
    token_usage = spending.collect(work, config, state)
    usage_paths = spending.render(destination, token_usage)
    usage_headers, usage_rows = spending.table(token_usage)
    name = config.get('name', 'Research campaign')
    status = state.get('status', 'unknown')
    summary = state.get('summary') or state.get('reason') or 'No final scientific conclusion recorded.'
    database = Path(config['campaign']) / 'campaign.duckdb'
    artifacts = [('Native campaign database', database.as_uri())]
    artifacts += [(filename, filename) for filename in usage_paths]
    artifacts += [(filename, filename if destination == work else (work / filename).resolve().as_uri()) for filename in
                  ('state.json', 'config.json', 'events.jsonl', 'conversation.md', 'conversation.jsonl')
                  if (work / filename).is_file()]
    parts = [(f'<header><p>Bindocracy · autonomous research</p><h1>{escape(name)}</h1>'
              f'<p class="status">{escape(status.upper())}</p></header>'),
             '<section><h2>Outcome and limitations</h2>' + _pre(summary)]
    if token_usage['checkpoint']['unfinished']:
        parts.append('<p class="notice">Unfinished checkpoint of saved campaign state; '
                     'active or interrupted usage is not finalized spending.</p>')
    if state.get('reason') and state.get('reason') != summary:
        parts.append(_pre(state['reason']))
    for limitation in state.get('limitations', []):
        parts.append('<p>' + escape(_text(limitation)) + '</p>')
    parts.append('<p>Predictions are computational evidence, not experimental binding validation. '
                 'No private chain-of-thought is included.</p></section>')
    parts.append('<section><h2>Budget and ownership</h2><div class="scroll"><table>'
                 '<thead><tr><th>Resource</th><th>Charged / reserved</th><th>Limit</th></tr></thead><tbody>')
    parts.extend('<tr>' + ''.join('<td>' + escape(_text(cell)) + '</td>' for cell in row) + '</tr>' for row in rows)
    parts.append('</tbody></table></div><p>Created: ' + escape(_text(state.get('created_at')))
                 + ' · Last saved: ' + escape(_text(state.get('updated_at')))
                 + ' · Original deadline (Unix seconds): ' + escape(_text(state.get('deadline_epoch')))
                 + '</p><p>Per-call token reservations are admission limits, not a provider token cap. '
                   'In-flight overshoot and missing usage are retained in the ledger; GPU/CPU totals '
                   'are reservations, not scheduler billing.</p></section>')
    parts.append('<section><h2>Token usage and spending estimates</h2><p>'
                 + escape(token_usage['scope']) + '</p><div class="scroll"><table><thead><tr>'
                 + ''.join('<th>' + escape(value) + '</th>' for value in usage_headers)
                 + '</tr></thead><tbody>')
    parts.extend('<tr>' + ''.join('<td>' + escape(_text(cell)) + '</td>' for cell in row)
                 + '</tr>' for row in usage_rows)
    parts.append('</tbody></table></div><p>*' + escape(token_usage['cost_units'])
                 + '. Missing amounts are unknown; partial sums are not final bills.</p>'
                   '<p><a href="TOKEN-USAGE.md">Per-activation accounting and caveats</a> · '
                   '<a href="TOKEN-USAGE.json">Machine-readable accounting</a></p>'
                   '<h3>Ledger reconciliation and token allowance amendments</h3>'
                 + _pre(token_usage['ledger']) + _pre(token_usage['budget'])
                 + '<p>Charged minus observed is an accounting difference, not additional spend. '
                   'Unsettled reservations remain charged; reporting never settles them.</p>')
    parts.extend('<p>' + escape(value) + '</p>' for value in token_usage['caveats'][1:] + token_usage['warnings'])
    if not token_usage['totals']['complete_tokens'] or not token_usage['totals']['complete_cost']:
        parts.append('<p>Coverage is incomplete or ambiguous; inspect the linked per-activation caveats. '
                     'Do not treat these totals as exact overall system spending.</p>')
    parts.append('</section>')
    pending = state.get('pending_action')
    if pending:
        parts.append('<section class="notice"><h2>Outstanding native action</h2>' + _pre(pending)
                     + '<p>Stopping this runner does not cancel submitted jobs. Reconcile saved native '
                       'identities before replacement; do not infer completion from this report.</p></section>')
    parts.append('<section><h2>Roles and handoffs</h2>')
    registry = state.get('roles', config.get('roles', {}))
    for role, settings in registry.items():
        parts.append('<details><summary>' + escape(role) + ' · model: '
                     + escape(_text(settings.get('model') or 'OMP default')) + '</summary>'
                     + _pre(settings.get('prompt', '')) + '</details>')
    parts.append(_pre(state.get('handoffs', [])) + '</section>')
    parts.append('<section><h2>Public decisions and communication</h2>')
    for turn in turns:
        decision = turn.get('decision') or {}
        parts.append('<article><h3>Turn ' + escape(_text(turn.get('id'))) + ' · '
                     + escape(_text(turn.get('role'))) + ' · ' + escape(_text(turn.get('status')))
                     + '</h3>')
        if decision:
            parts.append(_pre(decision))
        if turn.get('error'):
            parts.append(_pre(turn['error']))
        parts.append('<details><summary>Activation and usage</summary>'
                     + _pre({key: turn.get(key) for key in ('event', 'session_id', 'usage')})
                     + '</details></article>')
    if not turns:
        parts.append('<p>No agent activations recorded.</p>')
    parts.append('</section><section><h2>Native actions and evidence</h2>')
    for action in actions:
        prepared = action.get('prepared', {})
        parts.append('<article><h3>Action ' + escape(_text(action.get('id'))) + ' · '
                     + escape(_text(action.get('status'))) + '</h3>'
                     + _pre(prepared.get('command', action.get('command', [])))
                     + '<details><summary>Frozen preparation, resources and result</summary>'
                     + _pre(action) + '</details></article>')
    if not actions:
        parts.append('<p>No native actions recorded.</p>')
    parts.append('</section><section><h2>Scientific configuration revisions</h2>')
    revisions = state.get('input_updates', [])
    if revisions:
        parts.append('<details><summary>Project revision hashes and saved snapshots</summary>'
                     + _pre(revisions) + '</details>')
    else:
        parts.append('<p>No project-setting revisions recorded. Experiment-specific native configurations '
                     'are retained with the action plans above.</p>')
    parts.append('</section><section><h2>Observed scientific metrics</h2>')
    measurements, metric_warnings = _measurements(actions)
    parts.extend('<p>' + escape(warning) + '</p>' for warning in metric_warnings)
    for identity, values in sorted(measurements.items()):
        metric, evaluator, replicate, run_id, protocol = identity
        label = f'{metric} · evaluator {evaluator} · replicate {replicate} · run {run_id} · protocol {protocol}'
        parts.append(_histogram(label, values))
    if not measurements:
        parts.append('<p>No explicit per-candidate measurements were captured by native result inspection. '
                     'Inspect the database and native result artifacts; no scores are inferred from job status.</p>')
    parts.append('</section><section><h2>Artifacts</h2><ul>')
    parts.extend(f'<li><a href="{escape(url, quote=True)}">{escape(label)}</a></li>' for label, url in artifacts)
    parts.append('</ul><p>Native histories: <code>history/sessions/</code>. They may contain provider-private '
                 'metadata; share the filtered public conversation exports instead. Database links may '
                 'not open in browsers; use Bindocracy result/database inspection commands.</p></section>')
    parts.append('<details><summary>Frozen goal and document assignments</summary>'
                 + _pre(config.get('goal', ''))
                 + _pre({name: role.get('documents', []) for name, role in registry.items()}) + '</details>')
    style = """:root{color-scheme:light dark;--fg:#202b3c;--muted:#536275;--border:#cbd5e1;--surface:#f3f6fa;--accent:#2264b8}
@media(prefers-color-scheme:dark){:root{--fg:#e6edf6;--muted:#b3c0d2;--border:#435165;--surface:#202b3c;--accent:#89b8ff}}
*{box-sizing:border-box}body{font:16px/1.55 system-ui,sans-serif;color:var(--fg);margin:0 auto;padding:24px;max-width:1100px}
h1{font-size:2rem;line-height:1.2}h2{font-size:1.35rem}h3{font-size:1.05rem}header{border-bottom:3px solid var(--accent)}
.status{font-weight:700;color:var(--accent)}section{margin:26px 0}article,details,figure{border:1px solid var(--border);padding:16px;margin:12px 0;border-radius:8px}
summary{cursor:pointer;font-weight:600}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:0.87rem/1.5 ui-monospace,monospace}
a{color:var(--accent);overflow-wrap:anywhere}table{border-collapse:collapse;width:100%;text-align:left}th,td{padding:10px;border-bottom:1px solid var(--border)}
.scroll{overflow-x:auto}svg{display:block;width:100%;max-width:680px}figcaption{overflow-wrap:anywhere}.notice{border-left:4px solid var(--accent);padding-left:16px}
@media(max-width:600px){body{padding:14px}h1{font-size:1.6rem}article,details,figure{padding:10px}th,td{padding:7px}}
"""
    html = ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'">'
            '<title>' + escape(name) + ' · Bindocracy report</title><style>' + style
            + '</style></head><body>' + ''.join(parts) + '</body></html>')
    md = spending.markdown_text
    checkpoint_label = ('Unfinished checkpoint; usage is not finalized spending.'
                        if token_usage['checkpoint']['unfinished'] else 'Completed campaign saved accounting.')
    markdown = [f'# {md(name)}', f'\nStatus: {md(status)}\n', checkpoint_label, md(summary), '\n## Budgets\n',
                '| Resource | Charged / reserved | Limit |', '|---|---:|---:|']
    markdown.extend('| ' + ' | '.join(md(cell) for cell in row) + ' |' for row in rows)
    markdown += ['\n## Token usage and spending estimates\n', token_usage['scope'], '',
                 *spending.markdown_table(usage_headers, usage_rows),
                 '\n*' + token_usage['cost_units'] + '. Missing amounts are unknown; partial sums are not final bills.',
                 '\n[Per-activation accounting and caveats](TOKEN-USAGE.md) · [Machine-readable accounting](TOKEN-USAGE.json)',
                 '\n### Ledger reconciliation and token allowance amendments\n',
                 '\n'.join('    ' + line for line in _json({'ledger': token_usage['ledger'], 'budget': token_usage['budget']}).splitlines()),
                 '\nCharged minus observed is an accounting difference, not additional spend. Unsettled reservations remain charged.',
                 *[md(value) for value in token_usage['caveats'][1:] + token_usage['warnings']]]
    if not token_usage['totals']['complete_tokens'] or not token_usage['totals']['complete_cost']:
        markdown.append('Coverage is incomplete or ambiguous; see per-activation caveats. These are not exact overall system spending totals.')
    markdown += ['\nReservations are not measured utilization. Token reservations are not hard provider caps.',
                 '\n## Limitations\n', *[md(value) for value in state.get('limitations', [])],
                 *metric_warnings,
                 '\n## Public decisions\n']
    for turn in turns:
        markdown += [f'### Turn {md(turn.get("id"))} / {md(turn.get("role"))} / {md(turn.get("status"))}\n',
                     '\n'.join('    ' + line for line in _json(turn).splitlines())]
    markdown += ['\n## Native actions\n', '\n'.join('    ' + line for line in _json(actions).splitlines()),
                 '\n## Scientific configuration revisions\n',
                 '\n'.join('    ' + line for line in _json(revisions).splitlines()),
                 '\n## Roles and pending handoffs\n',
                 '\n'.join('    ' + line for line in _json({'roles': registry, 'handoffs': state.get('handoffs', [])}).splitlines()),
                 '\n## Artifacts\n', *[f'- [{label}]({url})' for label, url in artifacts],
                 '\nPrivate chain-of-thought is excluded. Scientific measurements and histograms appear in REPORT.html when present.']
    for filename, content in (('REPORT.html', html), ('REPORT.md', '\n'.join(markdown) + '\n')):
        temporary = destination / (filename + '.tmp')
        temporary.write_text(content, encoding='utf-8')
        temporary.replace(destination / filename)
    return {**{filename: str(destination / filename) for filename in ('REPORT.html', 'REPORT.md')}, **usage_paths}
