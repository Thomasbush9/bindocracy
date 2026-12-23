"""Shared admission ledger, committed in the same atomic state as admitted work.

Reservations are conservative admission accounting, not provider or scheduler caps.
Unknown usage stays charged and prevents further model admission.
"""
from __future__ import annotations

from copy import deepcopy

from bindocracy.agentic.execution.state import RunnerError

from .config import number


class Exhausted(RunnerError):
    """No additional side effects may be admitted under the original limits."""


def create(limits: dict, now: float) -> dict:
    ledger = {'limits': deepcopy(limits), 'started_epoch': now,
              'deadline_epoch': now + limits['max_elapsed_seconds'], 'calls': [], 'compute': []}
    refresh(ledger)
    return ledger


def _totals(ledger: dict) -> dict:
    return {'agent_calls': len(ledger['calls']),
              'tokens': sum(c['charged_tokens'] for c in ledger['calls']),
              'reserved_tokens': sum(c['reserved_tokens'] for c in ledger['calls']
                                     if not c['usage_known']),
              'unknown_calls': sum(not c['usage_known'] for c in ledger['calls']),
              'gpu_hours': sum(c['gpu_hours'] for c in ledger['compute']),
              'cpu_hours': sum(c['cpu_hours'] for c in ledger['compute'])}


def refresh(ledger: dict) -> dict:
    ledger['totals'] = _totals(ledger)
    return ledger['totals']


def check_time(ledger: dict, now: float):
    if now >= ledger['deadline_epoch']:
        raise Exhausted('Original elapsed-time deadline reached; outstanding native work is preserved')


def check_tokens(ledger: dict):
    totals = refresh(ledger)
    if totals['unknown_calls']:
        raise Exhausted('Unknown model usage remains reserved; further calls are blocked')
    if totals['tokens'] >= ledger['limits']['max_tokens']:
        raise Exhausted('Shared token budget exhausted (in-flight provider overshoot is included)')


def reserve_calls(ledger: dict, requests: list[tuple[str, str]], now: float) -> list[dict]:
    """Admit an entire bounded batch or none; existing unknown usage still blocks."""
    check_time(ledger, now)
    check_tokens(ledger)
    identifiers = [identifier for identifier, _ in requests]
    if (not requests or len(set(identifiers)) != len(identifiers)
            or set(identifiers).intersection(call['id'] for call in ledger['calls'])):
        raise RunnerError('Empty or duplicate model admission identifiers')
    limits = ledger['limits']
    totals = ledger['totals']
    if totals['agent_calls'] + len(requests) > limits['max_agent_calls']:
        raise Exhausted('Shared model call budget exhausted')
    reservation = limits['tokens_per_call']
    if totals['tokens'] + reservation * len(requests) > limits['max_tokens']:
        raise Exhausted('Insufficient shared tokens for another per-call reservation')
    calls = [{'id': identifier, 'role': role, 'status': 'reserved', 'started_epoch': now,
              'reserved_tokens': reservation, 'charged_tokens': reservation, 'usage_known': False}
             for identifier, role in requests]
    ledger['calls'].extend(calls)
    refresh(ledger)
    return calls


def reserve_call(ledger: dict, identifier: str, role: str, now: float) -> dict:
    return reserve_calls(ledger, [(identifier, role)], now)[0]


def settle_call(ledger: dict, identifier: str, usage: dict, status: str):
    call = next(c for c in ledger['calls'] if c['id'] == identifier)
    if call['status'] != 'reserved' and call['usage_known']:
        return
    known = usage.get('known') is True
    tokens = usage.get('tokens')
    if known:
        number(tokens, 'observed token usage', integer=True, zero=True)
    else:
        # A partially observed total is a lower bound, not an excuse to release a reservation.
        tokens = max(call['reserved_tokens'], call['charged_tokens'],
                     tokens if type(tokens) is int and tokens >= 0 else 0)
    call.update(status=status, usage_known=known, charged_tokens=tokens, usage=deepcopy(usage))
    refresh(ledger)


def reserve_compute(ledger: dict, identifier: str, costs: dict, now: float):
    check_time(ledger, now)
    if set(costs) != {'gpu_hours', 'cpu_hours'}:
        raise ValueError('Native adapter must provide both conservative compute costs')
    for key, value in costs.items():
        number(value, f'native {key}', zero=True)
    existing = next((c for c in ledger['compute'] if c['id'] == identifier), None)
    if existing is not None:
        if any(existing[key] != costs[key] for key in costs):
            raise RunnerError('Native compute reservation changed')
        return
    totals = refresh(ledger)
    for key, value in costs.items():
        if totals[key] + value > ledger['limits']['max_' + key]:
            raise Exhausted(f'Shared {key} budget cannot admit the frozen native plan')
    ledger['compute'].append({'id': identifier, **costs, 'reserved_epoch': now})
    refresh(ledger)


def remaining(ledger: dict, now: float) -> dict:
    totals = _totals(ledger)
    return {'elapsed_seconds': max(0, ledger['deadline_epoch'] - now),
            **{key: max(0, ledger['limits']['max_' + key] - totals[key])
               for key in ('agent_calls', 'tokens', 'gpu_hours', 'cpu_hours')},
            'unknown_calls': totals['unknown_calls']}
