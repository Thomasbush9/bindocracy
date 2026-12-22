"""Offline campaign summaries from normalized, public evidence only."""
from __future__ import annotations

import html
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import tempfile
from urllib.parse import quote


_UNAVAILABLE = 'Unavailable'


def _text(value):
    if value is None:
        return _UNAVAILABLE
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def _html(value):
    return html.escape(_text(value), quote=True)


def _md(value):
    text = html.escape(_text(value), quote=True).replace('\r', ' ').replace('\n', ' ')
    return re.sub(r'([\\`*_{}\[\]()#+.!|~\-])', r'\\\1', text)


def _finite(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return float(value) if math.isfinite(value) else None
    except OverflowError:
        return None


def _count(value):
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _number(value):
    value = _finite(value)
    return f'{value:.6g}' if value is not None else _UNAVAILABLE


def _safe(root, relative):
    """Only ordinary, campaign-local files; never follow a journal/file symlink."""
    if not isinstance(relative, str) or not relative or '\\' in relative:
        return None
    path = PurePosixPath(relative)
    if path.is_absolute() or '..' in path.parts or ':' in relative or '\x00' in relative:
        return None
    candidate = root
    try:
        for part in path.parts:
            candidate /= part
            if candidate.is_symlink():
                return None
        return candidate if candidate.is_file() else None
    except (OSError, ValueError):
        return None


def _load(root, relative, warnings, *, required=False):
    path = _safe(root, relative)
    if path is None:
        if required:
            warnings.append(f'{relative}: missing or unsafe public evidence; no outcome inferred.')
        return None
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, UnicodeError, ValueError, RecursionError):
        warnings.append(f'{relative}: unreadable or malformed JSON; no outcome inferred.')
        return None
    if not isinstance(value, dict):
        warnings.append(f'{relative}: expected a JSON object; no outcome inferred.')
        return None
    return value


def _entries(root, state, key, prefix):
    """Include incomplete on-disk rounds even before their state entry is durable."""
    found = {}
    entries = state.get(key, [])
    if isinstance(entries, list):
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            index = _count(entry.get('index'))
            if index is None or index == 0:
                continue
            relative = entry.get('work', f'{prefix}/{index:03d}')
            if not isinstance(relative, str) or not re.fullmatch(rf'{prefix}/[0-9]{{1,12}}', relative):
                relative = f'{prefix}/{index:03d}'
            if int(relative.split('/')[1]) != index:
                relative = f'{prefix}/{index:03d}'
            found[index] = dict(entry, work=relative, index=index)
    directory = root / prefix
    if not directory.is_symlink() and directory.is_dir():
        for child in directory.iterdir():
            if re.fullmatch(r'[0-9]{1,12}', child.name) and not child.is_symlink() and child.is_dir():
                index = int(child.name)
                if index > 0:
                    found.setdefault(index, {'index': index, 'work': f'{prefix}/{child.name}',
                                             'status': 'Partial / unrecorded'})
    return [found[index] for index in sorted(found)]


class _Document:
    def __init__(self, title):
        self.html = [f'<h1>{_html(title)}</h1>']
        self.md = [f'# {_md(title)}\n']

    def heading(self, title, level=2):
        self.html.append(f'<h{level}>{_html(title)}</h{level}>')
        self.md.append(f'{"#" * level} {_md(title)}\n')

    def paragraph(self, text):
        self.html.append(f'<p>{_html(text)}</p>')
        self.md.append(f'{_md(text)}\n')

    def table(self, headers, rows):
        self.html.append('<div class="table-scroll"><table><thead><tr>' +
                         ''.join(f'<th scope="col">{_html(item)}</th>' for item in headers) +
                         '</tr></thead><tbody>')
        self.md.extend(['| ' + ' | '.join(map(_md, headers)) + ' |',
                        '| ' + ' | '.join('---' for _ in headers) + ' |'])
        for row in rows:
            self.html.append('<tr>' + ''.join(f'<td>{_html(item)}</td>' for item in row) + '</tr>')
            self.md.append('| ' + ' | '.join(map(_md, row)) + ' |')
        self.html.append('</tbody></table></div>')
        self.md.append('')

    def links(self, root, links):
        available = [(label, quote(path, safe='/')) for label, path in links if _safe(root, path)]
        if not available:
            self.paragraph('No public exports available yet.')
            return
        self.html.append('<ul>' + ''.join(f'<li><a href="{_html(url)}">{_html(label)}</a></li>'
                                         for label, url in available) + '</ul>')
        self.md.extend(f'- [{_md(label)}]({url})' for label, url in available)
        self.md.append('')


def _summarize(root, relative, label, status, metric, threshold, warnings):
    evaluation = _load(root, f'{relative}/evaluation.json', warnings, required=True)
    summary = dict(label=label, relative=relative, status=status, evaluation=evaluation,
                   scores=[], candidate_count=None, scored=None, passed=None, qualifying=None,
                   best=None, median=None)
    if evaluation is None:
        return summary
    summary['candidate_count'] = _count(evaluation.get('candidate_count'))
    candidates = evaluation.get('candidates')
    if not isinstance(candidates, list):
        warnings.append(f'{label}: missing candidate rows; aggregate outcomes are not trusted.')
        return summary
    if metric is None or threshold is None or evaluation.get('metric') != metric or (
            _finite(evaluation.get('threshold')) != threshold):
        warnings.append(f'{label}: missing or incompatible objective; scores are not compared.')
        return summary
    scores = []
    passed = qualifying = 0
    invalid = 0
    for candidate in candidates:
        if not isinstance(candidate, dict):
            invalid += 1
            continue
        score = _finite(candidate.get('score'))
        if score is None:
            if candidate.get('score') is not None:
                invalid += 1
            continue
        scores.append(score)
        if candidate.get('passed') is True:
            passed += 1
            if candidate.get('qualifies') is True and score > threshold:
                qualifying += 1
    if invalid:
        warnings.append(f'{label}: ignored {invalid} malformed or nonfinite candidate scores/rows.')
    scores.sort()
    median = None
    if scores:
        middle = len(scores) // 2
        median = scores[middle]
        if len(scores) % 2 == 0:
            left, right = scores[middle - 1], scores[middle]
            median = (left + (right - left) / 2 if (left >= 0) == (right >= 0)
                      else left / 2 + right / 2)
    summary.update(scores=scores, scored=len(scores), passed=passed, qualifying=qualifying,
                   best=scores[-1] if scores else None, median=median)
    for key, actual in (('scored_count', len(scores)), ('passed_count', passed),
                        ('qualifying_count', qualifying)):
        if evaluation.get(key) != actual:
            warnings.append(f'{label}: recorded {key} differs from readable finite candidate evidence; '
                            'the comparison uses the candidate rows.')
    return summary


def _charts(document, summaries, threshold):
    values = [value for summary in summaries for value in summary['scores']]
    if not values:
        document.paragraph('No finite comparable scores are available for distributions or trends.')
        return
    # Scale before subtracting: even hostile finite values near float limits cannot overflow SVG.
    scale = max([abs(value) for value in values] + [abs(threshold or 0), 1])
    normalized = [value / scale for value in values]
    if threshold is not None:
        normalized.append(threshold / scale)
    low, high = min(normalized), max(normalized)
    if low == high:
        low = max(-1, low - 0.05)
        high = min(1, high + 0.05)
    span = high - low
    x = lambda value: 170 + 590 * (value / scale - low) / span
    ticks = [max(low, min(high, low + span * index / 4)) * scale for index in range(5)]
    height = 90 + 66 * len(summaries)
    svg = [f'<svg class="chart" viewBox="0 0 820 {height}" role="img" '
           'aria-labelledby="distribution-title"><title id="distribution-title">'
           'Comparable finite score distributions; strict objective threshold shown dashed</title>']
    for tick in ticks:
        svg.append(f'<text x="{x(tick):.2f}" y="25" text-anchor="middle">{_html(_number(tick))}</text>')
    if threshold is not None:
        svg.append(f'<line class="threshold" x1="{x(threshold):.2f}" x2="{x(threshold):.2f}" '
                   f'y1="35" y2="{height - 30}"/><text x="{x(threshold):.2f}" '
                   f'y="{height - 10}" text-anchor="middle">strict &gt; {_html(_number(threshold))}</text>')
    rows = []
    for index, summary in enumerate(summaries):
        y = 65 + index * 66
        svg.append(f'<text x="8" y="{y}">{_html(summary["label"])}</text>')
        scores = summary['scores']
        if not scores:
            svg.append(f'<text x="170" y="{y}">No finite comparable scores</text>')
            continue
        # One dot per distinct value, with multiplicity, avoids overplotting constant cohorts.
        counts = {}
        for value in scores:
            counts[value] = counts.get(value, 0) + 1
        svg.append(f'<line class="range" x1="{x(min(scores)):.2f}" x2="{x(max(scores)):.2f}" '
                   f'y1="{y}" y2="{y}"/>')
        for value, count in sorted(counts.items()):
            radius = min(12, 3 + math.log2(count + 1))
            svg.append(f'<circle cx="{x(value):.2f}" cy="{y}" r="{radius:.2f}" '
                       f'data-count="{count}" data-score="{value}"><title>'
                       f'{_html(summary["label"])}: {_html(_number(value))}, {count} candidate(s)'
                       '</title></circle>')
        rows.append([summary['label'], len(scores), _number(min(scores)),
                     _number(summary['median']), _number(max(scores))])
    svg.append('</svg>')
    document.html.append(''.join(svg))
    document.paragraph('Distribution dots show every distinct finite comparable score, including excluded '
                       'candidates; dot size reflects multiplicity. Missing and nonfinite scores are not imputed. '
                       'Only qualifying counts determine objective attainment, not these unfiltered extrema.')
    document.table(['Cohort', 'Finite scores', 'Minimum', 'Median', 'Maximum'], rows)

    width = max(600, 150 * len(summaries))
    y = lambda value: 220 - 165 * (value / scale - low) / span
    trend = [f'<svg class="chart" viewBox="0 0 {width} 290" role="img" '
             'aria-labelledby="trend-title"><title id="trend-title">Best and median finite score '
             'trends by cohort, with gaps for missing evidence</title>']
    for tick in ticks:
        trend.append(f'<text x="5" y="{y(tick):.2f}">{_html(_number(tick))}</text>')
    if threshold is not None:
        trend.append(f'<line class="threshold" x1="75" x2="{width - 20}" '
                     f'y1="{y(threshold):.2f}" y2="{y(threshold):.2f}"/>')
    previous = {}
    for index, summary in enumerate(summaries):
        pos = 110 + (width - 170) * index / max(1, len(summaries) - 1)
        trend.append(f'<text x="{pos:.2f}" y="250" text-anchor="middle">{_html(summary["label"])}</text>')
        for key in ('best', 'median'):
            value = summary[key]
            if value is None:
                previous.pop(key, None)
                continue
            point = (pos, y(value))
            if key in previous:
                old = previous[key]
                trend.append(f'<line class="{key}" x1="{old[0]:.2f}" y1="{old[1]:.2f}" '
                             f'x2="{pos:.2f}" y2="{point[1]:.2f}"/>')
            trend.append(f'<circle class="{key}" cx="{pos:.2f}" cy="{point[1]:.2f}" r="5">'
                         f'<title>{_html(summary["label"])} {key}: {_html(_number(value))}</title></circle>')
            previous[key] = point
    trend.append('<text x="80" y="280">Best: blue · Median: orange · Threshold: dashed red</text></svg>')
    document.html.append(''.join(trend))
    document.paragraph('Trend order is imported baseline (when present) then round index, not elapsed time. '
                       'Gaps are not connected. '
                       'Best and median are descriptive, not evidence of improvement or binding.')


def _atomic(path, text):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         prefix=f'.{path.name}.', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def generate_report(work: Path) -> Path:
    """Write REPORT.html and REPORT.md atomically per file, without executing anything."""
    root = Path(work).resolve()
    root.mkdir(parents=True, exist_ok=True)
    warnings = []
    policy = _load(root, 'campaign.json', warnings, required=True) or {}
    experiment = _load(root, 'experiment.json', warnings) or {}
    metadata = _load(root, 'campaign-metadata.json', warnings) or {}
    state = _load(root, 'campaign-state.json', warnings, required=True) or {}
    result = _load(root, 'campaign-result.json', warnings) or {}
    history_warnings = result.get('history_warnings', [])
    if isinstance(history_warnings, list):
        warnings.extend(item for item in history_warnings if isinstance(item, str))
    objective = policy.get('objective')
    objective = objective if isinstance(objective, dict) else {}
    threshold = _finite(objective.get('threshold'))
    metric = objective.get('metric') if isinstance(objective.get('metric'), str) else None
    minimum = _count(objective.get('minimum_qualifying_candidates'))
    rounds = _entries(root, state, 'rounds', 'rounds')
    analyses = _entries(root, state, 'analyses', 'analyses')
    fresh = 'baseline_work' in policy and policy['baseline_work'] is None
    initial = _load(root, 'initial-context.json', warnings, required=True) if fresh else None
    summaries = [] if fresh else [
        _summarize(root, 'baseline', 'Baseline', 'Imported baseline', metric, threshold, warnings)]
    round_summaries = [_summarize(root, entry['work'], f'Round {entry["index"]:03d}',
                                 entry.get('status', 'Unknown'), metric, threshold, warnings) for entry in rounds]
    summaries.extend(round_summaries)
    document = _Document(f'Adaptive campaign: {_text(policy.get("campaign_id", "partial campaign"))}')
    document.heading('Outcome and stopping reason')
    status = result.get('status', state.get('status', 'Partial / unavailable'))
    reason = result.get('reason', state.get('reason', 'No stop reason recorded; campaign may still be active.'))
    document.table(['Recorded status', 'Recorded reason', 'Started', 'Finished', 'Deadline epoch'], [[
        status, reason, metadata.get('started_at'), result.get('finished_at'), metadata.get('deadline_epoch')]])
    document.paragraph(f'Fixed objective: {_text(metric)} > {_number(threshold)} (strictly greater; equality '
                       f'does not qualify), replicate {_text(objective.get("replicate"))}; minimum '
                       f'{_text(minimum)} qualifying candidate(s) per evaluated cohort.')
    reached = [summary['label'] for summary in summaries if minimum is not None and minimum > 0
               and summary['qualifying'] is not None and summary['qualifying'] >= minimum]
    document.paragraph('Objective supported by normalized candidate evidence: ' + ', '.join(reached) + '.' if reached else
                       'No cohort currently supplies enough readable qualifying evidence to establish the objective.')
    document.paragraph('Recorded controller status is shown separately from evidence. A failed, missing, or partial '
                       'round is not a zero-score result. This report does not make a new planning decision.')

    if fresh:
        document.heading('Initial configuration — not measured evidence')
        document.paragraph('No previous results were imported. The reviewed configuration is not a measured '
                           'baseline: it supplies no generated candidates, scores, or evidence of objective attainment.')
        if initial is not None:
            document.table(['Reviewed input', 'Value'], [
                ['Parameters (not previously tested)', initial.get('parameters')],
                ['Goal', initial.get('goal', initial.get('objective'))]])
        document.links(root, [('Reviewed initial context', 'initial-context.json')])
    document.heading('Measured cohort comparison')
    document.table(['Cohort', 'Status', 'Declared candidates', 'Finite scores', 'Passed filters',
                    'Qualifying', 'Best finite', 'Median finite'], [[
        summary['label'], summary['status'], summary['candidate_count'], summary['scored'],
        summary['passed'], summary['qualifying'], _number(summary['best']), _number(summary['median'])]
        for summary in summaries])
    _charts(document, summaries, threshold)

    document.heading('Validity filters and interpretation limits')
    filters = policy.get('filters')
    document.table(['Declared filter', 'Setting'], sorted(filters.items()) if isinstance(filters, dict) else
                   [['Filters', _UNAVAILABLE]])
    document.paragraph('Pass/qualifying flags come from public normalized evaluations; qualifying also requires '
                       'a finite score strictly above the fixed threshold. Counts use readable candidate rows. '
                       'Exclusions below are recorded evaluator counts and may overlap, so they must not be summed '
                       'as distinct candidates. Missing evidence is never imputed. These are basic validity filters, '
                       'not biological confidence, binding validation, or an independent rescore. Differences in '
                       'cohort sizes and selected parameters limit cross-round interpretation.')
    exclusion_rows = []
    for summary in summaries:
        evaluation = summary['evaluation'] or {}
        exclusions = evaluation.get('exclusions')
        if isinstance(exclusions, dict) and exclusions:
            exclusion_rows.extend([summary['label'], name, _count(count)] for name, count in sorted(exclusions.items()))
        else:
            exclusion_rows.append([summary['label'], 'No exclusions recorded' if summary['evaluation'] is not None
                                   else 'Evaluation unavailable', None])
    document.table(['Cohort', 'Recorded exclusion', 'Count'], exclusion_rows)

    document.heading('Budget reservations — not actual GPU accounting')
    budget = policy.get('budget')
    budget = budget if isinstance(budget, dict) else {}
    candidate_reservations = [_count(entry.get('reserved_candidates')) for entry in rounds]
    gpu_reservations = [_finite(entry.get('reserved_gpu_hours')) for entry in rounds]
    reserved_candidates = _count(result.get('reserved_new_candidates'))
    reserved_gpu = _finite(result.get('reserved_gpu_hours'))
    if reserved_candidates is None:
        reserved_candidates = (sum(candidate_reservations) if state and
                               all(value is not None for value in candidate_reservations) else None)
    if reserved_gpu is None or reserved_gpu < 0:
        reserved_gpu = (sum(gpu_reservations) if state and
                        all(value is not None and value >= 0 for value in gpu_reservations) else None)
        if _finite(reserved_gpu) is None:
            reserved_gpu = None
    document.table(['Reservation / limit', 'Recorded reservation', 'Configured maximum'], [
        ['New rounds recorded (including partial)', len(rounds), budget.get('max_rounds')],
        ['New candidate slots', reserved_candidates, budget.get('max_new_candidates')],
        ['Worst-case GPU hours reserved', _number(reserved_gpu), budget.get('max_reserved_gpu_hours')],
        ['Planner analyses recorded', len(analyses), budget.get('max_planner_calls')],
        ['Elapsed seconds limit (not measured usage)', 'Not measured here', budget.get('max_elapsed_seconds')]])
    document.paragraph('Reservations are admission-time upper bounds, NOT actual GPU accounting, billed usage, '
                       'utilization, or successful candidate totals. They are not refunded based on guessed usage. '
                       'Baseline work is imported and is not new campaign spend. Totals use the result receipt when '
                       'available, otherwise the recorded round reservations; incomplete entries remain unavailable.')
    document.table(['Round', 'Status', 'Reserved candidates', 'Reserved GPU hours'], [[
        f'Round {entry["index"]:03d}', entry.get('status', 'Unknown'), _count(entry.get('reserved_candidates')),
        _number(entry.get('reserved_gpu_hours'))] for entry in rounds])

    document.heading('Public hypotheses before vs. observed outcomes after')
    if not analyses:
        document.paragraph('No public planner analyses have been recorded.')
    for analysis in analyses:
        label = f'Analysis {analysis["index"]:03d}'
        relative = analysis['work']
        proposal_path = f'{relative}/proposal.json'
        proposal = _load(root, proposal_path, warnings, required=True) or {}
        document.heading(label, 3)
        event = analysis.get('event')
        event = event if isinstance(event, dict) else {}
        document.table(['Analysis status', 'Event', 'Reason', 'Reviewed after rounds', 'Action'], [[
            analysis.get('status'), event.get('kind'), event.get('reason'), analysis.get('reviewed_after'), proposal.get('action')]])
        document.table(['Public planning field', 'Recorded before outcome'], [[name.replace('_', ' ').capitalize(),
            proposal.get(name)] for name in ('observation', 'hypothesis', 'rationale', 'expected_outcome', 'parameters')])
        linked = [(entry, summary) for entry, summary in zip(rounds, round_summaries)
                  if entry.get('proposal_path') == proposal_path]
        if not linked and proposal.get('action') == 'run':
            reviewed = _count(analysis.get('reviewed_after'))
            linked = [(entry, summary) for entry, summary in zip(rounds, round_summaries)
                      if reviewed is not None and entry['index'] == reviewed + 1
                      and not entry.get('proposal_path')]
        if linked:
            for entry, summary in linked:
                document.paragraph(f'Observed after: {summary["label"]}; status {_text(summary["status"])}; '
                                   f'finite scores {_text(summary["scored"])}; passed {_text(summary["passed"])}; '
                                   f'qualifying {_text(summary["qualifying"])}; best {_number(summary["best"])}; '
                                   f'median {_number(summary["median"])}. No model interpretation is added.')
        elif proposal.get('action') == 'stop':
            document.paragraph('Stop proposal: no subsequent scientific round is implied.')
        else:
            document.paragraph('No associated round outcome is available; the hypothesis is not treated as tested.')
        evidence = proposal.get('evidence')
        links = [('Public proposal', proposal_path), ('Full public transcript (Markdown)', f'{relative}/conversation.md'),
                 ('Full public transcript (JSONL)', f'{relative}/conversation.jsonl')]
        if isinstance(evidence, list):
            links.extend((f'Cited evidence: {path}', path) for path in evidence if isinstance(path, str)
                         and (path == 'initial-context.json'
                              or re.fullmatch(r'(?:baseline|rounds/[0-9]+)/evaluation\.json', path)))
        document.links(root, links)

    document.heading('Public evidence and individual reports')
    target = experiment.get('target')
    document.paragraph(f'Target: {_text(target.get("name")) if isinstance(target, dict) else _text(target)}. '
                       'Only public normalized evidence/configuration is read; transcript exports are linked, '
                       'not interpreted. Native sessions and private journals are never read.')
    document.links(root, [('Full campaign public transcript (Markdown)', 'conversation.md'),
                          ('Full campaign public transcript (JSONL)', 'conversation.jsonl'),
                          ('Policy', 'campaign.json'), ('Experiment template', 'experiment.json'),
                          ('Campaign metadata / source hashes', 'campaign-metadata.json'),
                          ('Campaign state', 'campaign-state.json'), ('Campaign result', 'campaign-result.json')])
    document.html.append('<p><a href="REPORT.md">Markdown campaign report</a></p>')
    for summary in summaries:
        document.heading(summary['label'], 3)
        evaluation = summary['evaluation'] or {}
        document.paragraph(f'Parameters: {_text(evaluation.get("parameters"))}.')
        relative = summary['relative']
        provenance = evaluation.get('provenance')
        if isinstance(provenance, dict) and provenance.get('publication_path') == 'publication.json':
            receipt = _load(root, f'{relative}/publication.json', warnings)
            if receipt is None:
                document.paragraph('Project database publication is pending; this round is not completed.')
            else:
                document.table(['Project publication receipt', 'Value'], sorted(receipt.items()))
        document.links(root, [(label, f'{relative}/{name}') for label, name in (
            ('Normalized evaluation', 'evaluation.json'), ('Individual HTML report', 'REPORT.html'),
            ('Individual Markdown report', 'REPORT.md'), ('Full public transcript (Markdown)', 'conversation.md'),
            ('Full public transcript (JSONL)', 'conversation.jsonl'), ('Candidates export', 'candidates.csv'),
            ('Scores export', 'scores.csv'), ('Project database publication receipt', 'publication.json'))])
    document.heading('Missing or inconsistent evidence')
    for warning in warnings:
        document.paragraph(warning)
    if not warnings:
        document.paragraph('No missing or malformed required public evidence was detected.')
    css = '''body{margin:0 auto;padding:2rem;max-width:1120px;font:16px/1.55 system-ui,sans-serif;color:#172638;background:#f7f9fc}h1,h2,h3{line-height:1.2}h2{margin-top:2.4rem;border-bottom:2px solid #ccd7e5;padding-bottom:.5rem}a{color:#0756a3}p,td{overflow-wrap:anywhere}table{border-collapse:collapse;width:100%;background:white;font-size:.9rem}th,td{text-align:left;padding:.6rem;border:1px solid #ccd7e5;vertical-align:top}th{background:#e9eff7}.table-scroll{overflow-x:auto;margin:1rem 0}.chart{display:block;width:100%;min-width:480px;background:white;border:1px solid #ccd7e5;margin:1rem 0}.chart text{font:12px system-ui,sans-serif;fill:#172638}.chart circle{fill:#1766ab;opacity:.8}.range{stroke:#97b5d2;stroke-width:3}.threshold{stroke:#b53035;stroke-width:2;stroke-dasharray:6 4}.best{stroke:#1766ab;stroke-width:2}.chart .median{fill:#b85d12;stroke:#b85d12;stroke-width:2}@media(max-width:650px){body{padding:1rem}.chart{min-width:0}}'''
    markup = '<!doctype html><html lang="en"><head><meta charset="utf-8">' \
             '<meta name="viewport" content="width=device-width, initial-scale=1">' \
             '<title>Adaptive campaign report</title><style>' + css + '</style></head><body><main>' + \
             '\n'.join(document.html) + '</main></body></html>\n'
    _atomic(root / 'REPORT.md', '\n'.join(document.md))
    _atomic(root / 'REPORT.html', markup)
    return root / 'REPORT.html'
