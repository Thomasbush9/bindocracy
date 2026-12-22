"""Read-only, offline presentation of durable single-round campaign evidence.

Only public text and explicitly selected receipt fields are rendered. Native
session journals, tool payloads, command lines and process environments are not
report inputs. This module does not verify or resume a scientific campaign.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter, deque
import csv
from datetime import datetime
import html
import json
import math
import os
from pathlib import Path
import re
import tempfile
from urllib.parse import quote, urlsplit


_PUBLIC_FILES = {
    'REPORT.md', 'conversation.md', 'conversation.jsonl', 'decisions.jsonl',
    'candidates.csv', 'scores.csv',
}
_STRUCTURE_SUFFIXES = {'.pdb', '.cif', '.mmcif', '.npz'}
_SECRET = re.compile(
    r'(?i)(\b(?:api[_-]?key|access[_-]?token|auth[_-]?token|password|secret)\b'
    r'[\s"\x27]*[:=][\s"\x27]*)([^\s,"\x27;<>]+)'
    r'|(\bBearer\s+)[A-Za-z0-9._~+/=-]+'
    r'|\bsk-[A-Za-z0-9_-]{16,}'
)


def _text(value: object, limit: int = 1200) -> str:
    if value is None or isinstance(value, (dict, list)):
        return 'Unknown'
    value = str(value)
    value = _SECRET.sub(lambda m: (m.group(1) or m.group(3) or '') + '[redacted]', value)
    value = re.sub(r'(https?://)[^\s/@]+:[^\s/@]+@', r'\1[redacted]@', value)
    return value if len(value) <= limit else value[:limit] + ' … [excerpt truncated]'


def _escape(value: object, limit: int = 1200) -> str:
    return html.escape(_text(value, limit), quote=True)


def _object(value: object) -> dict:
    return value if isinstance(value, dict) else {}


def _inside(work: Path, path: Path) -> bool:
    try:
        path.resolve().relative_to(work)
        return True
    except (OSError, RuntimeError, ValueError):
        return False


class _Inputs:
    def __init__(self, work: Path):
        self.work = work
        self.warnings: list[str] = []

    def path(self, name: str, required: bool = True) -> Path | None:
        path = self.work / name
        if not _inside(self.work, path):
            self.warnings.append(f'Refused workspace-external input: {name}')
        elif path.resolve() != path:
            self.warnings.append(f'Refused symlinked input: {name}')
        elif path.is_file():
            return path
        elif required:
            self.warnings.append(f'Missing input: {name}')
        return None

    def json(self, name: str, required: bool = True) -> dict:
        path = self.path(name, required)
        if path is None:
            return {}
        try:
            value = json.loads(path.read_text(encoding='utf-8'))
            if not isinstance(value, dict):
                raise ValueError('expected an object')
            return value
        except (OSError, UnicodeError, ValueError) as exc:
            self.warnings.append(f'Unreadable JSON: {name} ({type(exc).__name__})')
            return {}

    def lines(self, name: str):
        path = self.path(name)
        if path is None:
            return
        bad = 0
        try:
            with path.open(encoding='utf-8') as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    try:
                        value = json.loads(line)
                        if not isinstance(value, dict):
                            raise ValueError('expected an object')
                        yield value
                    except ValueError:
                        bad += 1
        except (OSError, UnicodeError) as exc:
            self.warnings.append(f'Unreadable public history: {name} ({type(exc).__name__})')
        if bad:
            self.warnings.append(f'{name}: {bad} malformed/non-object JSONL record(s) skipped; history may be partial')

    def csv(self, name: str) -> list[dict] | None:
        path = self.path(name)
        if path is None:
            return None
        try:
            with path.open(encoding='utf-8', newline='') as stream:
                reader = csv.DictReader(stream, strict=True)
                fields = {'candidate_id', 'sequence'} if name == 'candidates.csv' else {
                    'candidate_id', 'metric', 'replicate', 'value', 'status'}
                if not fields.issubset(reader.fieldnames or []):
                    self.warnings.append(f'{name}: missing required CSV columns')
                    return None
                rows = []
                for row in reader:
                    if None in row or any(value is None for value in row.values()):
                        self.warnings.append(f'{name}: malformed CSV row skipped')
                        continue
                    rows.append(row)
                return rows
        except (OSError, UnicodeError, csv.Error) as exc:
            self.warnings.append(f'Unreadable CSV: {name} ({type(exc).__name__})')
            return None

    def files(self, pattern: str) -> list[Path]:
        # Do not walk symlinked history/evidence trees outside this workspace.
        prefix = pattern.split('*', 1)[0].rstrip('/')
        parent = self.work / prefix
        if not _inside(self.work, parent):
            self.warnings.append(f'Refused workspace-external history: {prefix}')
            return []
        return sorted(path for path in self.work.glob(pattern) if _inside(self.work, path))


def _safe_link(work: Path, output: Path, value: object, label: str) -> str:
    """Link only public exports or structure artifacts, never arbitrary files."""
    if not isinstance(value, str) or not value or any(ord(c) < 32 for c in value):
        return _escape(label) + ' (unavailable)'
    try:
        parts = urlsplit(value)
        if parts.scheme or parts.netloc or parts.query or parts.fragment or '\\' in value:
            raise ValueError('not a local path')
        candidate = Path(value)
        candidate = candidate if candidate.is_absolute() else work / candidate
        resolved = candidate.resolve()
        relative = resolved.relative_to(work)
        lexical = candidate.relative_to(work)
        permitted = (
            relative.as_posix() in _PUBLIC_FILES and lexical.as_posix() in _PUBLIC_FILES
        ) or (
            resolved.suffix.lower() in _STRUCTURE_SUFFIXES
            and relative.parts[0] in {'project', 'evidence', 'instructions', 'structures'}
            and not any(part.startswith('.') or part.lower() in {'sessions', 'secrets', 'credentials'}
                        for part in relative.parts)
        )
        if not permitted or not resolved.is_file():
            raise ValueError('not a public artifact')
        href = quote(os.path.relpath(resolved, output.parent), safe='/')
        return f'<a href="{html.escape(href, quote=True)}">{_escape(label)}</a>'
    except (OSError, RuntimeError, ValueError):
        return _escape(label) + ' (unavailable or unsafe)'


def _score_data(rows: list[dict] | None, candidates: list[dict] | None,
                metric: str, replicate: str, direction: str = 'descending') -> dict:
    """Keep finite, successful, unambiguous primary scores; never impute zeros."""
    cohort = None if candidates is None else {
        row['candidate_id'].strip() for row in candidates if row.get('candidate_id', '').strip()}
    excluded: Counter = Counter()
    eligible = []
    for row in rows or []:
        if row.get('metric') != metric:
            excluded['other metric'] += 1
            continue
        if str(row.get('replicate')) != replicate:
            excluded['other replicate'] += 1
            continue
        candidate_id = row.get('candidate_id', '').strip()
        if not candidate_id:
            excluded['missing candidate ID'] += 1
            continue
        if cohort is not None and candidate_id not in cohort:
            excluded['outside candidate cohort'] += 1
            continue
        if str(row.get('status', '')).lower() != 'ok':
            excluded['unsuccessful status'] += 1
            continue
        try:
            value = float(row.get('value', ''))
        except (TypeError, ValueError, OverflowError):
            value = math.nan
        if not math.isfinite(value):
            excluded['nonfinite or invalid value'] += 1
            continue
        eligible.append((candidate_id, value, row))
    counts = Counter(candidate_id for candidate_id, _, _ in eligible)
    ranked = []
    for candidate_id, value, row in eligible:
        if counts[candidate_id] != 1:
            excluded['duplicate primary score'] += 1
        else:
            ranked.append({'candidate_id': candidate_id, 'value': value, 'row': row})
    ranked.sort(key=lambda item: (
        item['value'] if direction == 'ascending' else -item['value'], item['candidate_id']))
    values = [item['value'] for item in ranked]
    histogram = []
    if values:
        low, high = min(values), max(values)
        if low == high:
            histogram = [{'low': low, 'high': high, 'count': len(values)}]
        else:
            bins = min(10, max(1, math.ceil(math.sqrt(len(values)))))
            # Scale first so even opposite-sign finite extremes cannot overflow.
            scale = max(abs(low), abs(high), 1.0)
            start, span = low / scale, high / scale - low / scale
            edges = [(start + span * i / bins) * scale for i in range(bins + 1)]
            edges[0], edges[-1] = low, high
            histogram = [{'low': edges[i], 'high': edges[i + 1], 'count': 0} for i in range(bins)]
            for value in values:
                index = min(bins - 1, max(0, bisect_right(edges, value) - 1))
                histogram[index]['count'] += 1
    scored = {item['candidate_id'] for item in ranked}
    invalid = sum(count for reason, count in excluded.items()
                  if reason not in {'other metric', 'other replicate'})
    return {
        'ranked': ranked, 'histogram': histogram, 'excluded': dict(excluded),
        'generated': None if cohort is None else len(cohort),
        'scored': None if rows is None else len(ranked),
        'missing': None if cohort is None or rows is None else len(cohort - scored),
        'invalid': None if rows is None else invalid,
    }


def _number(value: float) -> str:
    return f'{value:.5g}'


def _chart(data: dict, kind: str, metric: str) -> str:
    ranked, bins = data['ranked'], data['histogram']
    if not ranked:
        return '<p class="empty">No eligible finite scores. No values have been imputed.</p>'
    left, top, width, height = 60, 28, 490, 205
    bottom = top + height
    body = [f'<svg viewBox="0 0 580 295" role="img" aria-label="{_escape(kind)}">',
            f'<title>{_escape(kind)} — {_escape(metric)}</title>',
            f'<path class="axis" d="M{left} {top}V{bottom}H{left + width}"/>']
    if kind == 'Score distribution':
        maximum = max(item['count'] for item in bins)
        step = width / len(bins)
        for index, item in enumerate(bins):
            bar_height = height * item['count'] / maximum
            label = f"{_number(item['low'])} to {_number(item['high'])}: {item['count']} scores"
            body.append(f'<rect class="bar" x="{left + index * step + 2:.2f}" '
                        f'y="{bottom - bar_height:.2f}" width="{max(1, step - 4):.2f}" '
                        f'height="{bar_height:.2f}" data-count="{item["count"]}" '
                        f'data-low="{item["low"]}" data-high="{item["high"]}">'
                        f'<title>{_escape(label)}</title></rect>')
        low, high = bins[0]['low'], bins[-1]['high']
        body.extend([f'<text x="50" y="34" text-anchor="end">{maximum}</text>',
                     f'<text x="50" y="237" text-anchor="end">0</text>',
                     '<text x="18" y="142" transform="rotate(-90 18 142)">Count</text>',
                     f'<text x="{left}" y="255">{_number(low)}</text>',
                     f'<text x="{left + width}" y="255" text-anchor="end">{_number(high)}</text>',
                     f'<text x="305" y="282" text-anchor="middle">{_escape(metric, 70)}</text>'])
    else:
        values = [item['value'] for item in ranked]
        low, high = min(values), max(values)
        scale = max(abs(low), abs(high), 1.0)
        span = high / scale - low / scale
        points = []
        circles = []
        for index, item in enumerate(ranked):
            x = left + width * index / max(1, len(ranked) - 1)
            if len(ranked) == 1:
                x = left + width / 2
            y = top + height / 2 if not span else bottom - height * (item['value'] / scale - low / scale) / span
            points.append(f'{x:.2f},{y:.2f}')
            circles.append(f'<circle class="point" cx="{x:.2f}" cy="{y:.2f}" r="3" '
                           f'data-rank="{index + 1}" data-value="{item["value"]}">'
                           f'<title>Rank {index + 1}: {_escape(item["candidate_id"])}; '
                           f'{_number(item["value"])}</title></circle>')
        body.append(f'<polyline class="rank-line" points="{" ".join(points)}"/>')
        body.extend(circles)
        body.extend([f'<text x="50" y="34" text-anchor="end">{_number(high)}</text>',
                     f'<text x="50" y="237" text-anchor="end">{_number(low)}</text>',
                     f'<text x="{left}" y="255">1</text>',
                     f'<text x="{left + width}" y="255" text-anchor="end">{len(ranked)}</text>',
                     '<text x="305" y="282" text-anchor="middle">Candidate rank</text>'])
    body.append('</svg>')
    if kind == 'Score distribution':
        rows = ''.join(f'<tr><td>{_number(item["low"])}</td><td>{_number(item["high"])}</td>'
                       f'<td>{item["count"]}</td></tr>' for item in bins)
        body.append('<details><summary>Histogram data</summary><p>Left-inclusive bins; '
                    'the final bin includes its right edge. Constant values use one bin.</p>'
                    '<table><thead><tr><th>Lower</th><th>Upper</th><th>Count</th></tr></thead>'
                    f'<tbody>{rows}</tbody></table></details>')
    return ''.join(body)


def _duration(start: object, end: object) -> str:
    try:
        def timestamp(value):
            if isinstance(value, (float, int)):
                return float(value)
            return datetime.fromisoformat(str(value).replace('Z', '+00:00')).timestamp()
        seconds = timestamp(end) - timestamp(start)
        if not math.isfinite(seconds) or seconds < 0:
            return 'Unknown'
        return f'{seconds:.1f} s' if seconds < 60 else f'{seconds / 60:.1f} min'
    except (ValueError, TypeError, OverflowError, OSError):
        return 'Unknown'


def _activity(inputs: _Inputs) -> tuple[list[dict], list[str], int, int]:
    events, errors = [], []
    agent_count = monitor_count = 0
    for path in inputs.files('history/turns/*/invocation.json'):
        record = inputs.json(path.relative_to(inputs.work).as_posix())
        if not record:
            continue
        agent_count += 1
        activation = _object(record.get('activation'))
        status = _text(record.get('status', 'Unknown'))
        reason = activation.get('reason', 'Activation reason not recorded (legacy invocation)')
        events.append({'time': record.get('started_at'), 'kind': 'Agent · ' + _text(activation.get('kind', 'legacy')),
                       'reason': reason, 'status': status, 'exit': record.get('exit_code'),
                       'duration': _duration(record.get('started_at'), record.get('finished_at'))})
        if record.get('error') or status in {'error', 'timeout', 'interrupted'} or record.get('exit_code') not in (None, 0):
            errors.append('Agent turn ' + path.parent.name + ': ' + _text(record.get('error') or status))
    paths = inputs.files('history/observations/*.json') + inputs.files('evidence/observation-*.json')
    for path in paths:
        record = inputs.json(path.relative_to(inputs.work).as_posix())
        if not record:
            continue
        monitor_count += 1
        payload = _object(record.get('result'))
        if not payload and isinstance(record.get('stdout'), str):
            try:
                payload = _object(json.loads(record['stdout']))
            except ValueError:
                inputs.warnings.append(f'{path.name}: observation stdout is not a JSON object')
        envelope = payload
        payload = _object(payload.get('result')) or payload
        state = payload.get('state', payload.get('status'))
        if isinstance(state, dict):
            state = state.get('status', state.get('state'))
        kind = _text(record.get('kind', 'legacy poll'))
        reason = record.get('reason', 'Read-only pipeline observation (legacy receipt)')
        started = record.get('started_at', record.get('started', record.get('observed_at')))
        exit_code = record.get('exit_code', record.get('returncode'))
        events.append({'time': started, 'kind': 'Monitor · ' + _text(kind), 'reason': reason,
                       'status': state or kind, 'exit': exit_code,
                       'duration': _duration(started, record.get('finished_at', record.get('ended')))})
        error = payload.get('error') or envelope.get('error') or record.get('error')
        if (error or envelope.get('ok') is False or exit_code not in (None, 0)
                or kind in {'observation_error', 'error', 'failed'}):
            if isinstance(error, dict):
                error = error.get('message', error.get('code', 'Structured error; see original receipt'))
            errors.append(f'{path.name}: ' + _text(error or record.get('reason')
                                                  or f'Observation exit {exit_code}'))
    events.sort(key=lambda event: _text(event['time']))
    return events, errors, agent_count, monitor_count


def _activity_table(events: list[dict]) -> str:
    rows = []
    for event in events:
        rows.append('<tr>' + ''.join(f'<td>{_escape(value, 500)}</td>' for value in (
            event['time'], event['kind'], event['reason'], event['duration'],
            f'{_text(event["status"])} / {_text(event["exit"])}')) + '</tr>')
    return ('<div class="table-scroll"><table><thead><tr><th>Started</th><th>Activity</th>'
            '<th>Activation / observation reason</th><th>Duration</th><th>Status / exit</th>'
            '</tr></thead><tbody>' + ''.join(rows) + '</tbody></table></div>')


_CSS = '''
:root{color-scheme:light dark;--bg:#f3f5f8;--card:#fff;--ink:#17263d;--muted:#536580;--line:#dce3ed;--accent:#176c82;--soft:#e9f5f5;--warn:#8b510a}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
main{max-width:1240px;margin:auto;padding:42px 28px 64px}header{border-top:5px solid var(--accent);padding:22px 0 12px}.eyebrow{font-size:12px;letter-spacing:.16em;text-transform:uppercase;color:var(--accent);font-weight:750}h1{font-size:clamp(28px,4vw,44px);line-height:1.2;margin:10px 0}h2{font-size:23px;margin:0 0 14px}h3{font-size:17px;margin:0 0 12px}p{margin:8px 0 16px}.muted,small{color:var(--muted)}.badge{display:inline-block;border:1px solid var(--accent);background:var(--soft);padding:5px 13px;border-radius:24px;font-weight:700}.lead{max-width:880px;font-size:17px}nav{display:flex;gap:18px;flex-wrap:wrap;margin:22px 0}a{color:var(--accent);text-underline-offset:3px;overflow-wrap:anywhere}section,.panel{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:24px;margin:20px 0}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:24px 0}.stat{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px}.stat strong{display:block;font-size:32px;line-height:1.3}.stat span{font-size:13px;color:var(--muted)}.grid{display:grid;grid-template-columns:1fr 1fr;gap:24px}.grid .panel{margin:0}dl{display:grid;grid-template-columns:minmax(110px,170px) 1fr;margin:0;gap:8px 16px}dt{color:var(--muted)}dd{margin:0;overflow-wrap:anywhere}.table-scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:13px}th{text-align:left;color:var(--muted);font-size:12px;letter-spacing:.02em}td,th{padding:12px 10px;border-bottom:1px solid var(--line);vertical-align:top}td{overflow-wrap:anywhere}.candidate{font-family:ui-monospace,monospace;font-size:12px}.sequence{max-width:340px;overflow-wrap:anywhere;white-space:normal}.numeric{font-variant-numeric:tabular-nums;white-space:nowrap}svg{width:100%;height:auto;display:block;overflow:visible}svg text{fill:var(--muted);font-size:12px}.axis{fill:none;stroke:var(--line);stroke-width:1.5}.bar{fill:var(--accent);opacity:.83}.rank-line{fill:none;stroke:var(--accent);stroke-width:2}.point{fill:var(--accent)}.empty{padding:38px 12px;text-align:center;color:var(--muted)}details{margin-top:12px}summary{cursor:pointer;color:var(--accent)}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:13px/1.65 ui-monospace,monospace;border-left:3px solid var(--line);padding:8px 16px}blockquote{margin:14px 0;padding:6px 18px;border-left:3px solid var(--accent)}li{margin:7px 0}.notice{color:var(--warn)}footer{color:var(--muted);font-size:12px;margin-top:24px}
@media(prefers-color-scheme:dark){:root{--bg:#101722;--card:#172230;--ink:#e2eaf4;--muted:#a0b1c8;--line:#304056;--accent:#73d0d1;--soft:#19393e;--warn:#f4c17b}}
@media(max-width:760px){main{padding:20px 14px}.cards{grid-template-columns:1fr 1fr}.grid{grid-template-columns:1fr}section,.panel{padding:18px}dl{grid-template-columns:1fr}dd{margin-bottom:8px}.stat strong{font-size:27px}}
'''


def generate_report(work: Path, output: Path | None = None) -> Path:
    """Atomically write a self-contained HTML view without changing its inputs."""
    work = Path(work).resolve()
    output = Path(output).absolute() if output is not None else work / 'REPORT.html'
    # Never replace source evidence, including through an output-directory symlink.
    if output.suffix.lower() != '.html':
        raise ValueError('Report output must have an .html suffix')
    if output.is_symlink():
        raise ValueError('Refusing to replace a symlinked report output')
    inputs = _Inputs(work)
    result = inputs.json('runner-result.json')
    state = inputs.json('state.json')
    metadata = inputs.json('runner-metadata.json')
    request = inputs.json('request.json')
    campaign = inputs.json('instructions/campaign.json')
    protocol = _object(campaign.get('protocol'))
    target = _object(campaign.get('target'))
    metric = protocol.get('primary_metric', 'esmfold2_iptm')
    metric = metric if isinstance(metric, str) else 'esmfold2_iptm'
    replicate = str(protocol.get('replicate', 0))
    direction = protocol.get('rank_direction', 'descending')
    if not isinstance(direction, str) or direction not in {'ascending', 'descending'}:
        inputs.warnings.append('Unknown rank direction; descending display used')
        direction = 'descending'
    if not protocol:
        inputs.warnings.append('Protocol not recorded; display defaults: esmfold2_iptm, replicate 0, descending')
    candidates, scores = inputs.csv('candidates.csv'), inputs.csv('scores.csv')
    data = _score_data(scores, candidates, metric, replicate, direction)
    candidate_map = {row['candidate_id'].strip(): row for row in candidates or [] if row['candidate_id'].strip()}
    if candidates is not None and len(candidate_map) != len(candidates):
        inputs.warnings.append('Candidate CSV contains duplicate or missing IDs; generated count is distinct nonempty IDs')
    activity, errors, agent_count, monitor_count = _activity(inputs)
    decisions = list(inputs.lines('decisions.jsonl'))
    public = deque(maxlen=8)
    public_count = 0
    for event in inputs.lines('conversation.jsonl'):
        if (event.get('role') == 'assistant' and event.get('type') == 'text'
                and event.get('channel') not in {'analysis', 'summary'}
                and not event.get('private') and not event.get('hidden')
                and isinstance(event.get('text'), str)):
            public_count += 1
            public.append({'text': _text(event['text'], 900), 'turn': event.get('turn'),
                           'timestamp': event.get('timestamp')})
    report_excerpt = ''
    report_path = inputs.path('REPORT.md')
    if report_path is not None:
        try:
            with report_path.open(encoding='utf-8') as stream:
                report_excerpt = stream.read(6501)
        except (OSError, UnicodeError) as exc:
            inputs.warnings.append(f'Unreadable REPORT.md ({type(exc).__name__})')
    status = _text(result['status']) if result.get('status') is not None else None
    if status == 'completed':
        outcome = 'Completed · recorded runner validation'
    elif status:
        outcome = str(status).replace('_', ' ').capitalize()
    else:
        outcome = 'Unknown · no runner completion receipt'
    reason = result.get('reason', state.get('reason', 'No outcome reason recorded.'))
    if not result and state.get('status') == 'completed':
        inputs.warnings.append('State reports completed, but no runner completion receipt is available; completion is not verified here')
    if status in {'failed', 'blocked', 'error', 'interrupted', 'timeout', 'resumable', 'deadline'}:
        errors.insert(0, 'Runner: ' + _text(reason))
    expected = request.get('candidate_count', campaign.get('candidate_count'))
    objective = request.get('objective', campaign.get('objective'))
    if not isinstance(objective, str):
        objective = (f'Requested campaign: {expected} candidates; target: {target.get("name", "Unknown")}. '
                     'See the recorded protocol and decision excerpts below.' if expected is not None
                     else 'Objective not recorded in available request or campaign data.')
    title = str(campaign.get('campaign_id', state.get('campaign_id', 'Binder campaign')))
    parts = ['<!doctype html><html lang="en"><head><meta charset="utf-8">',
             '<meta name="viewport" content="width=device-width,initial-scale=1">',
             '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
             'style-src \'unsafe-inline\'; img-src data:; base-uri \'none\'; form-action \'none\'">',
             f'<title>{_escape(title)} · evidence report</title><style>{_CSS}</style></head><body><main>',
             f'<header><div class="eyebrow">{_escape(target.get("name", "Target unrecorded"))} · computational campaign evidence</div><h1>{_escape(title)}</h1>',
             f'<p class="badge">{_escape(outcome)}</p><p class="lead">{_escape(reason)}</p>',
             '<p class="muted">Read-only snapshot of local receipts. No jobs, models, or external services were contacted. '
             'Recorded completion is not experimental validation.</p></header>',
             '<nav><a href="#protocol">Protocol</a><a href="#scores">Scores</a><a href="#candidates">Candidates</a>'
             '<a href="#activity">Activity</a><a href="#public">Public narrative</a><a href="#issues">Data quality</a></nav>',
             '<div class="cards">']
    for key, label in (('generated', 'Generated · distinct candidate IDs'), ('scored', 'Scored · eligible primary scores'),
                       ('missing', 'Missing eligible scores · known cohort'), ('invalid', 'Invalid / failed primary rows')):
        parts.append(f'<div class="stat"><strong>{_escape(data[key])}</strong><span>{label}</span></div>')
    parts.append('</div><section id="protocol"><h2>Objective &amp; protocol</h2>'
                 f'<p class="lead">{_escape(objective)}</p><dl>')
    model = _object(protocol.get('scoring_model'))
    sampling = _object(protocol.get('sampling'))
    for label, value in (
        ('Target', target.get('description', target.get('name'))), ('Target provenance', target.get('structure_kind')),
        ('Requested cohort', expected), ('Generator', protocol.get('generator')),
        ('Binder length', protocol.get('binder_length')),
        ('Generation sampling', f'jobs {_text(sampling.get("jobs"))} · designs/job {_text(sampling.get("designs_per_job"))} · '
         f'batch {_text(sampling.get("batch_size"))} · seed base {_text(sampling.get("seed_base"))}'),
        ('Generator recycling', protocol.get('recycle_strategy')),
        ('Scoring model', model.get('name', protocol.get('scoring_preset'))),
        ('Recycling / samples', f'{_text(model.get("recycling_steps"))} / {_text(model.get("num_samples"))}'),
        ('Prediction settings', f'steps {_text(model.get("sampling_steps"))} · seed {_text(model.get("seed"))} · '
         f'target MSA {_text(model.get("use_target_msa"))}'),
        ('Primary score', f'{metric} · replicate {replicate} · {direction}'),
        ('Ranking caveat', protocol.get('ranking_note', 'Scores are predictions, not measured binding or affinity.')),
        ('Run ID', metadata.get('run_id', result.get('run_id'))), ('Started', metadata.get('started_at')),
        ('Finished', result.get('finished_at')), ('Run duration', _duration(metadata.get('started_at'), result.get('finished_at'))),
        ('State / phase', f'{state.get("status", "Unknown")} / {state.get("phase", "Unknown")}')):
        parts.append(f'<dt>{label}</dt><dd>{_escape(value)}</dd>')
    parts.append('</dl></section><section id="scores"><h2>Score evidence</h2>')
    exclusion_text = '; '.join(f'{reason}: {count}' for reason, count in sorted(data['excluded'].items())) or 'none among readable rows'
    parts.append(f'<p>Only finite <strong>{_escape(metric)}</strong>, replicate {_escape(replicate)}, '
                 'status <code>ok</code>, unique candidate scores are plotted. '
                 f'Excluded rows: {_escape(exclusion_text)}. Missing values are never replaced by zero.</p>')
    values = [item['value'] for item in data['ranked']]
    if values:
        middle = len(values) // 2
        median = (values[middle] if len(values) % 2
                  else values[middle - 1] / 2 + values[middle] / 2)
        parts.append(f'<p class="muted">n = {len(values)} · minimum {_number(min(values))} · '
                     f'median {_number(median)} · maximum {_number(max(values))}. '
                     'No uncertainty or biological success threshold is inferred.</p>')
    parts.append('<div class="grid">')
    for kind in ('Score distribution', 'Score by rank'):
        parts.append(f'<div><h3>{kind}</h3>{_chart(data, kind, metric)}</div>')
    parts.append('</div></section><section id="candidates"><h2>Top candidates</h2>'
                 '<p class="muted">Up to 10 candidates by the recorded ranking direction. '
                 'Artifact links appear only for existing, workspace-contained structure files.</p>')
    if data['ranked']:
        parts.append('<div class="table-scroll"><table><thead><tr><th>Rank</th><th>Candidate / sequence</th>'
                     '<th>Primary score</th><th>Artifacts</th></tr></thead><tbody>')
        for rank, item in enumerate(data['ranked'][:10], 1):
            candidate = candidate_map.get(item['candidate_id'], {})
            links = []
            for row, key, label in ((candidate, 'generated_structure_path', 'Generated structure'),
                                    (candidate, 'binder_chain_path', 'Binder chain'),
                                    (item['row'], 'predicted_structure_path', 'Predicted complex'),
                                    (item['row'], 'interface_pae_path', 'Interface PAE')):
                if row.get(key):
                    links.append(_safe_link(work, output, row[key], label))
            parts.append(f'<tr><td>{rank}</td><td class="candidate">{_escape(item["candidate_id"])}'
                         f'<details><summary>Sequence</summary><div class="sequence">{_escape(candidate.get("sequence"), 600)}</div></details>'
                         f'</td><td class="numeric">{_number(item["value"])}</td><td>{"<br>".join(links) or "Unknown"}</td></tr>')
        parts.append('</tbody></table></div>')
    else:
        parts.append('<p class="empty">No eligible candidates to rank.</p>')
    parts.append('<p>' + ' · '.join(_safe_link(work, output, name, label) for name, label in (
        ('candidates.csv', 'Candidate export'), ('scores.csv', 'Full score export'))) + '</p></section>')
    parts.append(f'<section id="activity"><h2>Run &amp; agent activity</h2><p>{agent_count} recorded agent invocation(s) · '
                 f'{monitor_count} observation receipt(s). Provider token usage: unknown (not inferred).</p>')
    if activity:
        agent_events = [event for event in activity if event['kind'].startswith('Agent')]
        monitor_events = [event for event in activity if event['kind'].startswith('Monitor')]
        if agent_events:
            parts.append(_activity_table(agent_events))
        if monitor_events:
            parts.append(f'<details><summary>{len(monitor_events)} read-only status observations</summary>'
                         + _activity_table(monitor_events) + '</details>')
    else:
        parts.append('<p>No invocation or monitoring receipts available. Activity is unknown, not assumed idle.</p>')
    parts.append('</section><section id="public"><h2>Public narrative &amp; decisions</h2>'
                 '<p>Bounded excerpts from recorded decisions and public assistant text, not a new scientific interpretation. '
                 'Tool payloads and native/private journals are not embedded.</p><h3>Recorded decisions</h3>')
    if decisions:
        parts.append(f'<p class="muted">Showing the latest {min(12, len(decisions))} of {len(decisions)} readable decisions.</p><ul>')
        for decision in decisions[-12:]:
            parts.append(f'<li><strong>{_escape(decision.get("decision", decision.get("summary")), 550)}</strong>'
                         f'<br>{_escape(decision.get("rationale", decision.get("reason")), 700)}'
                         f'<br><small>{_escape(decision.get("timestamp"))} · {_escape(decision.get("phase"))}</small></li>')
        parts.append('</ul>')
    else:
        parts.append('<p>No readable decisions recorded.</p>')
    parts.append(f'<h3>Public assistant excerpts</h3><p class="muted">Latest {len(public)} of {public_count} public assistant '
                 'text messages; at most 900 characters per excerpt. These are reported statements, not independent verification.</p>')
    for message in public:
        parts.append(f'<blockquote><small>Turn {_escape(message["turn"])} · {_escape(message["timestamp"])}</small>'
                     f'<p>{_escape(message["text"], 950)}</p></blockquote>')
    parts.append('<p>' + ' · '.join(_safe_link(work, output, name, label) for name, label in (
        ('conversation.md', 'Full public history (Markdown)'), ('conversation.jsonl', 'Full public history (JSONL)'),
        ('decisions.jsonl', 'Full decision log'))) + '</p><h3>Recorded scientific report</h3>')
    parts.append('<p>' + _safe_link(work, output, 'REPORT.md', 'Original REPORT.md') + '</p>')
    if report_excerpt:
        parts.append('<p class="muted">Opening report excerpt (up to 6,500 characters); Markdown is shown as escaped text. '
                     'Follow the original for all qualifications and evidence.</p>'
                     f'<pre>{_escape(report_excerpt, 6500)}</pre>')
    else:
        parts.append('<p>No readable scientific report is available.</p>')
    parts.append('</section><section id="issues"><h2>Errors, recovery &amp; missing data</h2>')
    if errors:
        parts.append('<h3>Recorded errors</h3><ul>' + ''.join(f'<li>{_escape(error)}</li>' for error in errors) + '</ul>')
    else:
        parts.append('<p>No errors found in the available selected receipt fields; this does not establish error-free execution.</p>')
    recovery = [decision for decision in decisions if any(word in str(decision.get('phase', '')).lower()
                + ' ' + str(decision.get('decision', '')).lower() for word in ('recover', 'retry', 'correct', 'error', 'resume'))]
    if recovery:
        parts.append('<h3>Recorded recovery / audit decisions</h3><ul>' + ''.join(
            f'<li>{_escape(decision.get("decision"))}</li>' for decision in recovery[-12:]) + '</ul>')
    else:
        parts.append('<p>No explicit recovery decision recorded. No replay or retry is performed by this report.</p>')
    if inputs.warnings:
        parts.append('<h3>Missing or unreadable evidence</h3><ul class="notice">' + ''.join(
            f'<li>{_escape(warning)}</li>' for warning in dict.fromkeys(inputs.warnings)) + '</ul>')
    else:
        parts.append('<p>All expected report inputs were readable. This report does not independently validate the completion contract.</p>')
    parts.append('</section><footer>Generated from local public evidence only. Sources are preserved. '
                 'Unknown and excluded data are not evidence of zero scores, zero failures, or successful binding.'
                 '</footer></main></body></html>')
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=output.parent,
                                         prefix='.' + output.name + '.', suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            for part in parts:
                stream.write(part)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return output
