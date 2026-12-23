"""Strict research YAML v2 loading. Loading never probes or launches executables."""
from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

import yaml

from bindocracy.launches.authoring import load_campaign
from bindocracy.onboarding.project import load_project

SAFE_TOOLS = ('read', 'write', 'edit', 'grep', 'glob', 'web_search')
NAME = re.compile(r'[A-Za-z][A-Za-z0-9_-]{0,63}\Z')
DEFAULT_LIMITS = {'max_elapsed_seconds': 43200, 'max_agent_calls': 30,
                  'max_tokens': 500000, 'tokens_per_call': 16000,
                  'max_gpu_hours': 12.0, 'max_cpu_hours': 48.0, 'max_roles': 8}
DEFAULT_PERMISSIONS = {'create_roles': False, 'install_tools': False,
                       'allow_build': False, 'accepted_licenses': []}
MAX_PARALLEL_ROLES = 32


class StrictLoader(yaml.SafeLoader):
    """Reject duplicate keys, including duplicates introduced by YAML merges."""


def _mapping(loader, node, deep=False):
    loader.flatten_mapping(node)
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, str) or key in result:
            raise ValueError(f'YAML mapping keys must be unique strings: {key!r}')
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def keys(value, allowed, label, required=()):
    if not isinstance(value, dict):
        raise ValueError(f'{label} must be a mapping')  # noqa: TRY004 - invalid YAML value, not API misuse
    unknown = set(value) - set(allowed)
    missing = set(required) - set(value)
    if unknown or missing:
        raise ValueError(f'{label}: unknown keys {sorted(unknown)}, missing keys {sorted(missing)}')


def text(value, label):
    if not isinstance(value, str) or not value.strip() or '\x00' in value:
        raise ValueError(f'{label} must be nonempty text without NUL')
    return value


def name(value, label):
    if not isinstance(value, str) or not NAME.fullmatch(value):
        raise ValueError(f'{label} must be a simple name (letters, digits, underscore, hyphen)')
    return value


def number(value, label, *, integer=False, zero=False):
    try:
        finite = math.isfinite(value) if type(value) in (int, float) else False
    except OverflowError:
        finite = False
    if (type(value) not in ((int,) if integer else (int, float))
            or not finite or value < 0 or (not zero and value == 0)):
        raise ValueError(f'{label} must be a finite {"nonnegative" if zero else "positive"} number'
                         + (' (integer)' if integer else ''))
    return value


def role(value, documents, label, *, dynamic=False, inherited=None):
    allowed = {'prompt', 'model', 'documents'} if dynamic else {
        'prompt', 'model', 'documents', 'tools', 'turn_timeout_seconds'}
    keys(value, allowed, label, {'prompt'})
    result = dict(value)
    text(result['prompt'], f'{label}.prompt')
    model = result.get('model')
    if model is not None:
        text(model, f'{label}.model')
        if model.startswith('-'):
            raise ValueError('Model must not be an option')
    result['model'] = model
    docs = result.get('documents', [])
    if (not isinstance(docs, list) or any(not isinstance(d, str) or d not in documents for d in docs)
            or len(set(docs)) != len(docs)):
        raise ValueError(f'{label}.documents must name unique known documents')
    result['documents'] = docs
    tools = inherited['tools'] if dynamic else result.get('tools', list(SAFE_TOOLS))
    if (not isinstance(tools, list) or not tools or
            any(not isinstance(t, str) or t not in SAFE_TOOLS for t in tools)
            or len(set(tools)) != len(tools) or 'write' not in tools):
        raise ValueError(f'{label}.tools must be a unique safe tool list including write; no shell/eval/task')
    result['tools'] = list(tools)
    result['turn_timeout_seconds'] = number(
        inherited['turn_timeout_seconds'] if dynamic else result.get('turn_timeout_seconds', 900),
        f'{label}.turn_timeout_seconds')
    return result


def parallel_tasks(value, roles, coordinator, cap, *, requester=None, allow_empty=False):
    """Validate discovery tasks against the current (including dynamic) role registry."""
    if not isinstance(value, list) or (not value and not allow_empty):
        raise ValueError('Parallel tasks must be a nonempty list')
    if len(value) > cap:
        raise ValueError('Parallel tasks exceed workflow.max_parallel_roles')
    seen = set()
    for task in value:
        keys(task, {'role', 'task'}, 'parallel task', {'role', 'task'})
        target = name(task['role'], 'parallel role')
        text(task['task'], 'parallel task text')
        if target in seen or target not in roles or target in {coordinator, requester}:
            raise ValueError('Parallel tasks must name unique known non-coordinator roles other than the requester')
        seen.add(target)
    return value


def load(path: Path) -> dict:
    path = Path(path).expanduser().resolve(strict=True)
    source_data = path.read_bytes()
    raw = yaml.load(source_data.decode('utf-8'), Loader=StrictLoader)
    fields = {'schema_version', 'name', 'workflow', 'project', 'campaign', 'goal',
              'documents', 'roles', 'limits', 'permissions', 'poll_seconds'}
    keys(raw, fields, 'research config', fields - {'documents', 'limits', 'permissions', 'poll_seconds'})
    if type(raw['schema_version']) is not int or raw['schema_version'] != 2:
        raise ValueError('Research schema_version must be 2')
    text(raw['name'], 'name')
    keys(raw['workflow'], {'kind', 'coordinator', 'max_parallel_roles', 'initial_tasks',
                           'completion_policy'}, 'workflow', {'kind', 'coordinator'})
    if raw['workflow']['kind'] != 'research-campaign':
        raise ValueError('workflow.kind must be research-campaign')
    coordinator = name(raw['workflow']['coordinator'], 'coordinator')
    hashes = {}

    def local(value, label):
        p = (path.parent / Path(text(value, label)).expanduser()).resolve(strict=True)
        if not p.is_file():
            raise ValueError(f'{label} must be a local regular file')
        data = p.read_bytes()
        hashes[str(p)] = hashlib.sha256(data).hexdigest()
        return p, data.decode('utf-8')

    project_path, _ = local(raw['project'], 'project')
    _, resolved_project = load_project(project_path, validate_installation=False)
    if resolved_project.resolve() != project_path:
        raise ValueError('project must name the exact project YAML file')
    campaign = (path.parent / Path(text(raw['campaign'], 'campaign')).expanduser()).resolve(strict=True)
    if not campaign.is_dir():
        raise ValueError('campaign must be an existing directory')
    campaign_document, campaign = load_campaign(campaign)
    if campaign_document.project_config.resolve() != project_path:
        raise ValueError('Research campaign belongs to a different project')
    _, goal = local(raw['goal'], 'goal')
    text(goal, 'goal contents')
    docs = raw.get('documents', {})
    keys(docs, docs if isinstance(docs, dict) else (), 'documents')
    documents = {name(key, 'document name'): local(value, f'document {key}')[1]
                 for key, value in docs.items()}
    roles = raw['roles']
    keys(roles, roles if isinstance(roles, dict) else (), 'roles')
    normalized_roles = {}
    for key, value in roles.items():
        name(key, 'role name')
        selected = role(value, documents, f'role {key}')
        selected['prompt'] = local(selected['prompt'], f'role {key} prompt')[1]
        text(selected['prompt'], f'role {key} prompt contents')
        normalized_roles[key] = selected
    if coordinator not in normalized_roles:
        raise ValueError('workflow.coordinator must name an existing role')
    supplied = raw.get('limits', {})
    keys(supplied, DEFAULT_LIMITS, 'limits')
    limits = DEFAULT_LIMITS | supplied
    for key, value in limits.items():
        number(value, key, integer=key in {'max_agent_calls', 'max_tokens', 'tokens_per_call', 'max_roles'},
               zero=key in {'max_gpu_hours', 'max_cpu_hours'})
    if limits['tokens_per_call'] > limits['max_tokens']:
        raise ValueError('tokens_per_call exceeds max_tokens')
    if len(normalized_roles) > limits['max_roles']:
        raise ValueError('Initial roles exceed max_roles')
    workflow = dict(raw['workflow'])
    cap = number(workflow.get('max_parallel_roles', 1), 'workflow.max_parallel_roles', integer=True)
    if cap > min(limits['max_roles'], MAX_PARALLEL_ROLES):
        raise ValueError(f'workflow.max_parallel_roles exceeds max_roles or controller cap {MAX_PARALLEL_ROLES}')
    workflow['max_parallel_roles'] = cap
    workflow['initial_tasks'] = parallel_tasks(workflow.get('initial_tasks', []), normalized_roles,
                                              coordinator, cap, allow_empty=True)
    policy = workflow.get('completion_policy', 'agent')
    if policy not in ('agent', 'deadline'):
        raise ValueError('workflow.completion_policy must be agent or deadline')
    workflow['completion_policy'] = policy
    supplied = raw.get('permissions', {})
    keys(supplied, DEFAULT_PERMISSIONS, 'permissions')
    permissions = DEFAULT_PERMISSIONS | supplied
    for key in ('create_roles', 'install_tools', 'allow_build'):
        if type(permissions[key]) is not bool:
            raise ValueError(f'permissions.{key} must be boolean')
    licenses = permissions['accepted_licenses']
    if (not isinstance(licenses, list) or any(not isinstance(v, str) or not v.strip() for v in licenses)
            or len(set(licenses)) != len(licenses)):
        raise ValueError('accepted_licenses must contain unique explicit license identifiers')
    hashes[str(path)] = hashlib.sha256(source_data).hexdigest()
    return dict(raw, workflow=workflow, project=str(project_path), campaign=str(campaign), goal=goal,
                documents=documents, roles=normalized_roles, limits=limits, permissions=permissions,
                poll_seconds=number(raw.get('poll_seconds', 30), 'poll_seconds'),
                source_path=str(path), input_hashes=hashes)
