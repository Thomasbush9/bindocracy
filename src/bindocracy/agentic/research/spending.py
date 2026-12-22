"""Offline, public-only accounting of campaign-native OMP session journals."""
from __future__ import annotations

import json
import math
from html import escape
from pathlib import Path

TOKEN_FIELDS = ('input', 'output', 'cacheRead', 'cacheWrite', 'totalTokens')
COST_FIELDS = ('input', 'output', 'cacheRead', 'cacheWrite', 'total')
COST_UNITS = 'USD — native OMP-reported estimate, not a provider invoice or subscription bill'
COST_UNIT_SOURCE = 'Installed OMP --help describes --warn-cost and --max-cost session spend in USD; journal costs are retained without repricing.'
SCOPE = ('Campaign-native sessions only. Excludes external operator, engineering and repair '
         'assistants, and GPU/CPU monetary billing. Missing external overhead is unknown, not zero. '
         'Compute ledger entries are reservations, not measured utilization or bills.')
CAVEATS = [
    SCOPE,
    'Provider requests count unique saved assistant message IDs, not activations; unsaved requests cannot be counted.',
    'Token components include cache reads and writes. Partial observed totals are lower bounds, not released reservations.',
    'Missing cost is unknown, never zero. Native OMP-reported costs are not provider invoices; no prices or currency conversions are inferred.',
    'Duplicate session journals are merged by message ID; repeated IDs count once. Conflicting duplicates retain the first sorted-source observation and are not exact.',
    'Reporting does not settle ledger reservations or change state. A live journal may be incomplete at the saved observation boundary.',
]


def _integer(value):
    return type(value) is int and value >= 0


def _amount(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _identity(value):
    return value if isinstance(value, str) and value else None


def markdown_text(value) -> str:
    """Escape public fields even when a Markdown renderer permits embedded HTML."""
    text = escape('Not recorded' if value is None else str(value), quote=True)
    for character in ('\\', '`', '*', '_', '[', ']', '|'):
        text = text.replace(character, '\\' + character)
    return text.replace('\r', ' ').replace('\n', ' ')


def _empty():
    return {'provider_requests': 0, 'tokens': dict.fromkeys(TOKEN_FIELDS),
            'token_observations': dict.fromkeys(TOKEN_FIELDS, 0),
            'cost': {'units': COST_UNITS, 'amounts': dict.fromkeys(COST_FIELDS),
                     'observations': dict.fromkeys(COST_FIELDS, 0)},
            'total_minus_components_tokens': None,
            'identities': [], 'complete_tokens': False, 'complete_cost': False}


def _add(target, source):
    target['provider_requests'] += source['provider_requests']
    for key in TOKEN_FIELDS:
        value = source['tokens'][key]
        if value is not None:
            target['tokens'][key] = (target['tokens'][key] or 0) + value
        target['token_observations'][key] += source['token_observations'][key]
    for key in COST_FIELDS:
        value = source['cost']['amounts'][key]
        if value is not None:
            target['cost']['amounts'][key] = (target['cost']['amounts'][key] or 0) + value
        target['cost']['observations'][key] += source['cost']['observations'][key]
    difference = source['total_minus_components_tokens']
    if difference is not None:
        target['total_minus_components_tokens'] = (target['total_minus_components_tokens'] or 0) + difference
    for identity in source['identities']:
        if identity not in target['identities']:
            target['identities'].append(identity)


def _request(message):
    result = _empty()
    result['provider_requests'] = 1
    result['identities'] = [{'provider': _identity(message.get('provider')),
                             'model': _identity(message.get('model')),
                             'api': _identity(message.get('api'))}]
    warnings = []
    usage = message.get('usage')
    if not isinstance(usage, dict):
        return result, ['Assistant request has absent or invalid usage.']
    for key in TOKEN_FIELDS:
        if _integer(usage.get(key)):
            result['tokens'][key] = usage[key]
            result['token_observations'][key] = 1
    components = [result['tokens'][key] for key in TOKEN_FIELDS[:-1]]
    total = result['tokens']['totalTokens']
    component_sum = sum(value for value in components if value is not None)
    if total is None or total < component_sum:
        if any(value is not None for value in components):
            result['tokens']['totalTokens'] = component_sum
        warnings.append('Missing or inconsistent totalTokens; available component sum retained as a lower bound.')
    if any(value is None for value in components):
        warnings.append('Assistant request has incomplete or invalid token components.')
    if total is not None and all(value is not None for value in components):
        result['total_minus_components_tokens'] = total - component_sum
    if result['tokens']['totalTokens'] == 0:
        warnings.append('All-zero native token usage cannot establish settled provider usage.')
    if message.get('stopReason') in ('error', 'aborted'):
        warnings.append('Assistant request ended with error or aborted; usage may be partial.')
    result['complete_tokens'] = not warnings
    cost = usage.get('cost')
    if isinstance(cost, dict):
        for key in COST_FIELDS:
            if _amount(cost.get(key)):
                result['cost']['amounts'][key] = cost[key]
                result['cost']['observations'][key] = 1
        if any(key in cost and not _amount(cost[key]) for key in COST_FIELDS):
            warnings.append('Native cost contains invalid amounts; those amounts were omitted.')
    if result['cost']['amounts']['total'] is None:
        warnings.append('Native total cost is absent or invalid; no zero cost inferred.')
    amounts = result['cost']['amounts']
    inconsistent_cost = (amounts['total'] is not None
                         and amounts['total'] + 1e-12 < sum(value for key, value in amounts.items()
                                                          if key != 'total' and value is not None))
    if inconsistent_cost:
        warnings.append('Native total cost is smaller than its components; retained as reported, not exact.')
    result['complete_cost'] = (amounts['total'] is not None and not inconsistent_cost
                               and message.get('stopReason') not in ('error', 'aborted'))
    return result, warnings


def _journals(work):
    sessions, warnings, sources = {}, [], []
    for path in sorted((work / 'history' / 'sessions').glob('*.jsonl')):
        relative = path.relative_to(work).as_posix()
        sources.append(relative)
        session = None
        if path.is_symlink() or not path.resolve().is_relative_to(work.resolve()):
            warnings.append(f'{relative}: unsafe journal path omitted.')
            continue
        try:
            with path.open(encoding='utf-8') as stream:
                header_seen = False
                title_seen = False
                for number, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    try:
                        entry = json.loads(line)
                    except ValueError:
                        warning = f'{relative}:{number}: malformed or truncated JSON record omitted.'
                        (session['warnings'] if session is not None else warnings).append(warning)
                        continue
                    if not header_seen:
                        if isinstance(entry, dict) and entry.get('type') == 'title' and not title_seen:
                            title_seen = True
                            continue
                        if (not isinstance(entry, dict) or entry.get('type') != 'session'
                                or not _identity(entry.get('id'))):
                            warnings.append(f'{relative}: missing or invalid session header; journal omitted.')
                            break
                        header_seen = True
                        identifier = entry['id']
                        session = sessions.setdefault(identifier, {'messages': {}, 'sources': [], 'warnings': []})
                        session['sources'].append(relative)
                        if len(session['sources']) > 1:
                            session['warnings'].append('Duplicate session ID across journals; unique message IDs merged once.')
                        continue
                    if not isinstance(entry, dict):
                        session['warnings'].append(f'{relative}:{number}: non-object journal record omitted.')
                        continue
                    if entry.get('type') == 'session':
                        session['warnings'].append(f'{relative}:{number}: additional session header; remaining ambiguous records omitted.')
                        break
                    message = entry.get('message')
                    if entry.get('type') != 'message':
                        continue
                    if not isinstance(message, dict):
                        session['warnings'].append(f'{relative}:{number}: invalid message record omitted.')
                        continue
                    if message.get('role') != 'assistant':
                        continue
                    identifier = _identity(entry.get('id'))
                    if identifier is None:
                        session['warnings'].append('Assistant request without a message ID omitted: cannot safely deduplicate.')
                        continue
                    observed, caveats = _request(message)
                    previous = session['messages'].get(identifier)
                    if previous is not None:
                        qualifier = 'Conflicting' if previous != (observed, caveats) else 'Repeated'
                        session['warnings'].append(f'{qualifier} assistant message ID omitted from additional counts.')
                    else:
                        session['messages'][identifier] = observed, caveats
                if not header_seen:
                    warnings.append(f'{relative}: no usable session header.')
        except (OSError, UnicodeError):
            (session['warnings'] if session is not None else warnings).append(f'{relative}: journal could not be completely read.')
    return sessions, warnings, sources


def _ledger(calls, observed):
    charged = sum(call.get('charged_tokens', call.get('reserved_tokens', 0)) for call in calls)
    unsettled = [call for call in calls if call.get('usage_known') is not True]
    return {'calls': len(calls), 'charged_tokens': charged,
            'unsettled_calls': len(unsettled),
            'unsettled_reserved_tokens': sum(call.get('reserved_tokens', 0) for call in unsettled),
            'observed_tokens': observed,
            'charged_minus_observed_tokens': charged - observed if observed is not None else None}


def collect(work: Path, config: dict, state: dict) -> dict:
    """Read each top-level native journal once; never export message text or mutate sources."""
    work = Path(work)
    sessions, warnings, sources = _journals(work)
    calls = state.get('budgets', {}).get('calls', [])
    calls_by_id = {}
    for call in calls:
        calls_by_id.setdefault(call.get('id'), []).append(call)
    activations, assigned, seen_turns = [], set(), set()
    turns = list(state.get('turns', []))
    turn_ids = {turn.get('id') for turn in turns}
    turns += [{'id': key, 'role': values[0].get('role')} for key, values in calls_by_id.items() if key not in turn_ids]
    for turn in turns:
        identifier = turn.get('id')
        if identifier is not None and identifier in seen_turns:
            warnings.append('Duplicate activation ID omitted from additional counts.')
            continue
        seen_turns.add(identifier)
        session_id = _identity(turn.get('session_id'))
        session = sessions.get(session_id)
        row = _empty()
        row.update(activation_id=identifier, role=turn.get('role'), session_id=session_id,
                   sources=[], warnings=[], kind='activation')
        if session_id in assigned:
            row['warnings'].append('Session already attributed to an earlier activation; not counted again.')
        elif session is None:
            row['warnings'].append('Native session journal missing; observed usage and cost are unknown.')
        else:
            assigned.add(session_id)
            _session_row(row, session)
        row['ledger'] = _ledger(calls_by_id.get(identifier, []), row['tokens']['totalTokens'])
        activations.append(row)
    for session_id, session in sessions.items():
        if session_id not in assigned:
            row = _empty()
            row.update(activation_id=None, role=None, session_id=session_id, sources=[],
                       warnings=['Native session has no saved activation attribution.'], kind='unattributed_session')
            _session_row(row, session)
            row['ledger'] = _ledger([], row['tokens']['totalTokens'])
            activations.append(row)
    roles = {}
    totals = _empty()
    totals.update(complete_tokens=bool(activations) and not warnings,
                  complete_cost=bool(activations) and not warnings)
    for row in activations:
        role = row['role']
        summary = roles.get(role)
        if summary is None:
            summary = roles[role] = {**_empty(), 'role': role, 'activations': 0, 'warnings': [],
                                     'complete_tokens': not warnings, 'complete_cost': not warnings,
                                     'ledger': _ledger([], None)}
        for key in ('calls', 'charged_tokens', 'unsettled_calls', 'unsettled_reserved_tokens'):
            summary['ledger'][key] += row['ledger'][key]
        summary['activations'] += row['kind'] == 'activation'
        summary['warnings'].extend(row['warnings'])
        for aggregate in (summary, totals):
            _add(aggregate, row)
            aggregate['complete_tokens'] &= row['complete_tokens']
            aggregate['complete_cost'] &= row['complete_cost']
    for summary in roles.values():
        summary['warnings'] = sorted(set(summary['warnings']))
        observed = summary['tokens']['totalTokens']
        summary['ledger']['observed_tokens'] = observed
        summary['ledger']['charged_minus_observed_tokens'] = (
            summary['ledger']['charged_tokens'] - observed if observed is not None else None)
    amendments = [{key: amendment.get(key) for key in ('timestamp', 'previous_max_tokens', 'max_tokens')}
                  for amendment in state.get('budget_amendments', [])]
    effective_limit = state.get('budgets', {}).get('limits', {}).get('max_tokens', config.get('limits', {}).get('max_tokens'))
    return {'schema_version': 1, 'scope': SCOPE, 'cost_units': COST_UNITS,
            'cost_unit_source': COST_UNIT_SOURCE,
            'checkpoint': {'unfinished': state.get('status') != 'completed',
                           'saved_status': state.get('status'), 'saved_at': state.get('updated_at')},
            'sources': sources, 'caveats': CAVEATS, 'warnings': sorted(set(warnings)),
            'totals': totals, 'activations': activations, 'roles': list(roles.values()),
            'ledger': _ledger(calls, totals['tokens']['totalTokens']),
            'budget': {'original_max_tokens': amendments[0]['previous_max_tokens'] if amendments else effective_limit,
                       'effective_max_tokens': effective_limit, 'amendments': amendments,
                       'original_deadline_epoch': state.get('deadline_epoch')}}


def _session_row(row, session):
    row['sources'] = session['sources']
    row['warnings'].extend(session['warnings'])
    for observed, warnings in session['messages'].values():
        _add(row, observed)
        row['warnings'].extend(warnings)
    if not session['messages']:
        row['warnings'].append('No identifiable assistant requests recorded; usage and cost are unknown.')
    row['warnings'] = sorted(set(row['warnings']))
    row['complete_tokens'] = bool(session['messages']) and not session['warnings'] and all(
        observed['complete_tokens'] for observed, _ in session['messages'].values())
    row['complete_cost'] = bool(session['messages']) and not session['warnings'] and all(
        observed['complete_cost'] for observed, _ in session['messages'].values())


def table(data: dict) -> tuple[list[str], list[list]]:
    headers = ['Role', 'Activations', 'Provider requests', 'Input', 'Output', 'Cache read', 'Cache write', 'Total tokens', 'Native cost*']
    rows = [[row['role'], row['activations'], row['provider_requests'],
             *[row['tokens'][key] for key in TOKEN_FIELDS], row['cost']['amounts']['total']] for row in data['roles']]
    total = data['totals']
    rows.append(['TOTAL', sum(row['kind'] == 'activation' for row in data['activations']),
                 total['provider_requests'], *[total['tokens'][key] for key in TOKEN_FIELDS], total['cost']['amounts']['total']])
    return headers, rows


def markdown_table(headers, rows):
    return ['| ' + ' | '.join(map(markdown_text, headers)) + ' |',
            '| ' + ' | '.join('---' for _ in headers) + ' |',
            *['| ' + ' | '.join(map(markdown_text, row)) + ' |' for row in rows]]


def render(work: Path, data: dict) -> dict[str, str]:
    """Write deterministic planning artifacts from already-collected public accounting."""
    headers, rows = table(data)
    checkpoint = data['checkpoint']
    label = 'Unfinished checkpoint' if checkpoint['unfinished'] else 'Completed campaign saved accounting'
    lines = ['# Campaign token and spending accounting', '', label + ' — saved status: '
             + markdown_text(checkpoint['saved_status']) + '; saved at: ' + markdown_text(checkpoint['saved_at']),
             '', data['scope'], '', data['cost_unit_source'], '',
             '*Native cost: ' + data['cost_units'] + '. Unknown values are shown as Not recorded; partial sums are not final bills.', '',
             '## Per-role observed usage', '', *markdown_table(headers, rows), '', '## Per-activation observed usage', '']
    activation_headers = ['Activation', 'Role', 'Session', 'Requests', *headers[3:], 'Charged', 'Unsettled reservation']
    activation_rows = [[row['activation_id'], row['role'], row['session_id'], row['provider_requests'],
                        *[row['tokens'][key] for key in TOKEN_FIELDS], row['cost']['amounts']['total'],
                        row['ledger']['charged_tokens'], row['ledger']['unsettled_reserved_tokens']]
                       for row in data['activations']]
    lines += markdown_table(activation_headers, activation_rows)
    lines += ['', '## Ledger reconciliation and amendments', '',
              'Charged minus observed is an accounting difference, not estimated additional spend. Unknown and partial observations do not release reservations.', '']
    for key, value in data['ledger'].items():
        lines.append('- ' + markdown_text(key) + ': ' + markdown_text(value))
    lines += ['', '    ' + json.dumps(data['budget'], ensure_ascii=False), '', '## Model/provider identities and source caveats', '']
    for row in data['activations']:
        lines.append('- Activation ' + markdown_text(row['activation_id']) + ' / session ' + markdown_text(row['session_id']))
        for identity in row['identities']:
            lines.append('  - Provider: ' + markdown_text(identity['provider']) + '; model: '
                         + markdown_text(identity['model']) + '; API: ' + markdown_text(identity['api']))
        lines.append('  - Reported total minus complete token components: '
                     + markdown_text(row['total_minus_components_tokens']))
        lines.extend('  - Source: ' + markdown_text(source) for source in row['sources'])
        lines.extend('  - ' + markdown_text(warning) for warning in row['warnings'])
    lines += ['', '## Coverage and limitations', '', *['- ' + markdown_text(value) for value in data['caveats'] + data['warnings']],
              '', '[Machine-readable accounting](TOKEN-USAGE.json)', '']
    outputs = {'TOKEN-USAGE.json': json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
               'TOKEN-USAGE.md': '\n'.join(lines)}
    for filename, content in outputs.items():
        temporary = Path(work) / (filename + '.tmp')
        temporary.write_text(content, encoding='utf-8')
        temporary.replace(Path(work) / filename)
    return {filename: str(Path(work) / filename) for filename in outputs}
