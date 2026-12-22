"""Operator-authored run bundles: validate explicit local inputs before any side effects."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import yaml

from bindocracy.agentic.execution import state as store


class _Loader(yaml.SafeLoader):
    pass


def _mapping(loader, node):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=True)
        require(isinstance(key, str) and key not in result, 'YAML keys must be unique strings')
        result[key] = loader.construct_object(value_node, deep=True)
    return result


_Loader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def require(condition, message):
    if not condition:
        raise store.RunnerError(message)


def keys(value, expected, label):
    require(isinstance(value, dict) and set(value) == set(expected), f'{label} requires exactly {sorted(expected)}')


def identifier(value, label):
    require(isinstance(value, str) and re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]*', value) is not None,
            f'{label} must be a simple named identifier')


def positive(value, label):
    require(type(value) is int and value > 0, f'{label} must be a positive integer')


def source(root, value):
    require(isinstance(value, str) and bool(value.strip()) and '\x00' not in value,
            'Input references must be nonempty local paths')
    path = root / value
    require(not path.is_symlink() and path.is_file(), f'Input is not a regular local file: {path}')
    content = path.read_bytes()
    require(bool(content.strip()), f'Input is empty: {path}')
    return path.resolve(), content


def text(content, label):
    try:
        value = content.decode('utf-8')
    except UnicodeError as error:
        raise store.RunnerError(f'{label} must be UTF-8 text') from error
    require(bool(value.strip()), f'{label} must be nonempty text')
    return value


@dataclass
class Bundle:
    path: Path
    spec: dict
    campaign: Path
    runtime: dict
    files: dict[str, bytes]
    document_sources: dict[str, Path]


_PROFILES = {
    'document-relay': {
        'main': ({'read'}, {'read'}),
        'literature': ({'read'}, {'read'}),
    },
    'adaptive-campaign': {
        'planner': ({'read', 'write'}, {'read', 'write', 'grep', 'glob'}),
        'executor': ({'read', 'write', 'bash'}, {'read', 'write', 'edit', 'bash', 'grep', 'glob'}),
    },
}


def load(path: Path) -> Bundle:
    path, raw = source(Path.cwd(), str(path))
    try:
        spec = yaml.load(text(raw, 'run.yaml'), Loader=_Loader)
    except yaml.YAMLError as error:
        raise store.RunnerError(f'Invalid run YAML: {error}') from error
    keys(spec, {'schema_version', 'name', 'workflow', 'goal', 'campaign', 'documents', 'roles', 'limits'}, 'Run bundle')
    require(type(spec['schema_version']) is int and spec['schema_version'] == 1, 'Unsupported bundle schema')
    identifier(spec['name'], 'Run name')
    keys(spec['workflow'], {'kind', 'bindings'}, 'Workflow')
    kind = spec['workflow']['kind']
    require(isinstance(kind, str) and kind in _PROFILES, 'Unknown workflow kind')
    bindings = spec['workflow']['bindings']
    keys(bindings, _PROFILES[kind], 'Workflow bindings')
    require(isinstance(spec['roles'], dict) and bool(spec['roles']), 'Named roles are required')
    for slot, name in bindings.items():
        identifier(name, f'{slot} binding')
        require(name in spec['roles'], f'Unknown role binding: {name}')
    require(len(set(bindings.values())) == len(bindings) and set(bindings.values()) == set(spec['roles']),
            'Every role must be bound exactly once; dynamic/unbound roles are not supported')
    keys(spec['limits'], {'max_agent_calls', 'max_elapsed_seconds'}, 'Global limits')
    for name, value in spec['limits'].items():
        positive(value, name)
    if kind == 'document-relay':
        require(spec['limits']['max_agent_calls'] == 3, 'Document relay requires exactly three activations')
    files = {'bundle/run.yaml': raw}
    _, goal_bytes = source(path.parent, spec['goal'])
    goal = text(goal_bytes, 'Goal')
    files['bundle/GOAL.md'] = goal_bytes
    campaign, campaign_bytes = source(path.parent, spec['campaign'])
    files['bundle/campaign.json'] = campaign_bytes
    require(isinstance(spec['documents'], dict), 'Documents must be a named mapping')
    document_sources, document_paths = {}, {}
    for name, filename in spec['documents'].items():
        identifier(name, 'Document name')
        document, content = source(path.parent, filename)
        text(content, f'Document {name}')
        document_sources[name] = document
        document_paths[name] = f'bundle/documents/{name}.md'
        files[document_paths[name]] = content
    require(len(set(document_sources.values())) == len(document_sources), 'Duplicate document sources are not permitted')
    roles = {}
    assigned = set()
    for slot, name in bindings.items():
        role = spec['roles'][name]
        keys(role, {'prompt', 'model', 'tools', 'documents', 'turn_timeout_seconds'}, f'Role {name}')
        require(role['model'] is None or isinstance(role['model'], str) and bool(role['model'].strip()),
                f'{name}: model must be null or a nonempty name')
        positive(role['turn_timeout_seconds'], f'{name} turn timeout')
        require(role['turn_timeout_seconds'] <= spec['limits']['max_elapsed_seconds'], 'Role timeout exceeds global elapsed cap')
        tools = role['tools']
        require(isinstance(tools, list) and all(isinstance(tool, str) for tool in tools)
                and len(set(tools)) == len(tools), f'{name}: tools must be a unique list')
        minimum, maximum = _PROFILES[kind][slot]
        require(minimum <= set(tools) <= maximum, f'{name}: {slot} requires {sorted(minimum)} and permits only {sorted(maximum)}')
        documents = role['documents']
        require(isinstance(documents, list) and all(isinstance(doc, str) and doc in document_paths for doc in documents)
                and len(set(documents)) == len(documents), f'{name}: unknown or duplicate document assignment')
        assigned.update(documents)
        _, prompt = source(path.parent, role['prompt'])
        text(prompt, f'{name} role prompt')
        prompt_path = f'bundle/roles/{name}.md'
        files[prompt_path] = prompt
        roles[name] = dict(role, prompt=prompt_path, documents=[document_paths[doc] for doc in documents])
    require(assigned == set(document_paths), 'Every declared document must be assigned to at least one role')
    if kind == 'document-relay':
        require(not roles[bindings['main']]['documents'], 'Relay main must receive findings, not source documents')
        require(len(roles[bindings['literature']]['documents']) == 2, 'Relay literature requires exactly two source documents')
    runtime = {'schema_version': 1, 'name': spec['name'], 'goal': goal, 'bindings': bindings,
               'limits': spec['limits'], 'roles': roles}
    return Bundle(path, spec, campaign, runtime, files, document_sources)


def seal(work: Path, selected: Bundle) -> None:
    names = ['agent-config.json', *selected.files]
    metadata = {'schema_version': 1, 'name': selected.spec['name'], 'workflow': selected.spec['workflow']['kind'],
                'source': str(selected.path), 'sha256': {name: store.digest(work / name) for name in names}}
    store.atomic_json(work / 'bundle-metadata.json', metadata)
    (work / 'bundle-metadata.json').chmod(0o400)


def verify(work: Path) -> dict:
    metadata = store.load_json(work / 'bundle-metadata.json')
    keys(metadata, {'schema_version', 'name', 'workflow', 'source', 'sha256'}, 'Bundle metadata')
    require(type(metadata['schema_version']) is int and metadata['schema_version'] == 1, 'Unsupported bundle snapshot')
    require(isinstance(metadata['workflow'], str) and metadata['workflow'] in _PROFILES, 'Unknown saved workflow')
    hashes = metadata['sha256']
    require(isinstance(hashes, dict) and {'agent-config.json', 'bundle/run.yaml', 'bundle/GOAL.md', 'bundle/campaign.json'} <= set(hashes),
            'Bundle snapshot is incomplete')
    for name, expected in hashes.items():
        require(name == 'agent-config.json' or name.startswith('bundle/'), 'Unexpected bundle snapshot path')
        path = store.contained(work, name)
        require(not (work / name).is_symlink() and path.is_file() and store.digest(path) == expected,
                f'Bundle snapshot changed: {name}')
    return metadata
