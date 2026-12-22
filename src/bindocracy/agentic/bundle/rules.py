"""Bounded JSON-pointer edits; workflow adapters must separately authorize scientific paths."""
from __future__ import annotations

from copy import deepcopy
import math
import re


class RuleError(ValueError):
    """A malformed rule, value, or template cannot be applied."""


def _require(condition, message):
    if not condition:
        raise RuleError(message)


def _tokens(path):
    _require(isinstance(path, str) and path.startswith('/') and path != '/',
             'Rule paths must be non-root JSON pointers')
    _require(re.search(r'~(?![01])', path) is None, 'Invalid JSON pointer escape')
    return tuple(part.replace('~1', '/').replace('~0', '~') for part in path[1:].split('/'))


def _child(value, token):
    if isinstance(value, dict):
        _require(token in value, f'Rule path does not exist: {token}')
        return token
    _require(isinstance(value, list) and re.fullmatch(r'0|[1-9][0-9]*', token) is not None,
             'Rule paths must traverse existing objects or array indices')
    index = int(token)
    _require(index < len(value), 'Rule array index does not exist')
    return index


def _location(template, tokens):
    value = template
    for token in tokens[:-1]:
        value = value[_child(value, token)]
    return value, _child(value, tokens[-1])


def _typed(value, kind):
    if kind == 'integer':
        return type(value) is int
    if kind == 'number':
        return type(value) is int or type(value) is float and math.isfinite(value)
    if kind == 'string':
        return isinstance(value, str)
    if kind == 'boolean':
        return type(value) is bool
    if kind == 'list':
        return isinstance(value, list) and all(
            type(item) in (str, bool, int, float) and
            (type(item) is not float or math.isfinite(item)) for item in value)
    return False


def _same(left, right):
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_same(a, b) for a, b in zip(left, right))
    return type(left) is type(right) and left == right


def _value(value, rule, name, *, bounded=True):
    _require(_typed(value, rule['type']), f'{name} has the wrong type or a nonfinite value')
    if not bounded:
        return
    if 'choices' in rule:
        _require(any(_same(value, choice) for choice in rule['choices']), f'{name} is outside approved choices')
    else:
        _require(rule['min'] <= value <= rule['max'], f'{name} exceeds approved bounds')


def validate(rules, template=None):
    """Validate finite rule domains and nonoverlapping, existing pointer destinations.

    A historical template may lie outside current search bounds. Extraction still checks
    types and mirror equality; only proposed values must belong to the reviewed domain.
    """
    _require(isinstance(rules, dict) and bool(rules), 'parameter_rules must be a nonempty object')
    paths = []
    for name, rule in rules.items():
        _require(isinstance(name, str) and re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', name) is not None,
                 'Parameter names must be safe identifiers')
        _require(isinstance(rule, dict), f'{name} rule must be an object')
        required = {'paths', 'type', 'choices'} if 'choices' in rule else {'paths', 'type', 'min', 'max'}
        _require(set(rule) == required, f'{name} requires paths, type, and choices or min/max')
        kind = rule['type']
        _require(kind in ('integer', 'number', 'string', 'boolean', 'list'), f'Unsupported rule type: {kind}')
        if 'choices' in rule:
            choices = rule['choices']
            _require(isinstance(choices, list) and bool(choices), f'{name} requires nonempty choices')
            for index, choice in enumerate(choices):
                _require(_typed(choice, kind), f'{name} has an invalid choice')
                _require(not any(_same(choice, other) for other in choices[:index]), f'{name} has duplicate choices')
        else:
            _require(kind in ('integer', 'number') and _typed(rule['min'], kind)
                     and _typed(rule['max'], kind) and rule['min'] <= rule['max'], f'{name} has invalid bounds')
        _require(isinstance(rule['paths'], list) and bool(rule['paths']), f'{name} requires paths')
        first_value = None
        for index, path in enumerate(rule['paths']):
            tokens = _tokens(path)
            _require(not any(tokens[:len(old)] == old or old[:len(tokens)] == tokens for old in paths),
                     'Duplicate or ancestor-overlapping rule paths')
            paths.append(tokens)
            if template is not None:
                parent, key = _location(template, tokens)
                _value(parent[key], rule, name, bounded=False)
                if index:
                    _require(_same(first_value, parent[key]), f'{name} mirrored values disagree')
                else:
                    first_value = parent[key]


def validate_values(values, rules):
    """Require exactly one bounded value for every reviewed parameter."""
    validate(rules)
    _require(isinstance(values, dict) and set(values) == set(rules), 'parameters must match parameter_rules exactly')
    for name, rule in rules.items():
        _value(values[name], rule, name)


def extract(template, rules):
    """Return every recorded value, requiring consistent mirrored settings."""
    validate(rules, template)
    result = {}
    for name, rule in rules.items():
        parent, key = _location(template, _tokens(rule['paths'][0]))
        result[name] = deepcopy(parent[key])
    return result


def apply(template, values, rules):
    """Apply a complete bounded proposal to a copy, never mutating its inputs."""
    validate(rules, template)
    validate_values(values, rules)
    result = deepcopy(template)
    for name, rule in rules.items():
        for path in rule['paths']:
            parent, key = _location(result, _tokens(path))
            parent[key] = deepcopy(values[name])
    return result
