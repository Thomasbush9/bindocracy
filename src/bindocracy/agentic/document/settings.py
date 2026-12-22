"""Validate and snapshot the complete CPU-only benchmark bundle."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path, PurePosixPath
import re
import time
import uuid

from bindocracy.agentic.execution import state as store
from . import evaluation

from bindocracy.agentic.bundle import roles

TEMPLATES = Path(__file__).resolve().parents[1] / 'templates' / 'document'
PHASES = (('main-request', 'main', 'request'), ('literature', 'literature', 'brief'),
          ('main-config', 'main', 'proposal'))


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise store.RunnerError(reason)


def keys(value: dict, names: set[str], label: str) -> None:
    require(isinstance(value, dict) and set(value) == names, f'Invalid {label} fields')


def _integer(value, label: str) -> None:
    require(type(value) is int and value > 0, f'{label} must be a positive integer')


def _input(root: Path, name: str) -> Path:
    require(isinstance(name, str) and bool(re.fullmatch(r'[A-Za-z0-9_./-]+', name)), 'Invalid input path')
    relative = PurePosixPath(name)
    require(not relative.is_absolute() and '..' not in relative.parts and name != '.'
            and str(relative) == name, 'Input path escapes bundle or is not canonical')
    path = root / name
    require(path.resolve().is_relative_to(root.resolve()) and path.is_file() and not path.is_symlink(),
            f'Input must be a local file inside its bundle: {name}')
    return path


def prepare(path: Path) -> tuple[dict, dict[str, bytes]]:
    config = store.load_json(path)
    keys(config, {'schema_version', 'test_id', 'fixture', 'goal', 'documents', 'template',
                  'expectations', 'allowed_parameters', 'roles', 'limits'}, 'configuration')
    require(type(config['schema_version']) is int and config['schema_version'] == 1, 'Unsupported schema')
    for name in ('test_id', 'fixture', 'goal'):
        require(isinstance(config[name], str) and bool(config[name].strip()), f'{name} must be nonempty text')
    require(isinstance(config['documents'], list) and len(config['documents']) == 2
            and all(isinstance(name, str) for name in config['documents']), 'Exactly two source documents required')
    names = [*config['documents'], config['template'], config['expectations']]
    require(all(isinstance(name, str) for name in names) and len(set(names)) == len(names), 'Inputs must be distinct')
    limits = config['limits']
    keys(limits, {'max_agent_calls', 'turn_timeout_seconds', 'max_elapsed_seconds'}, 'limits')
    for key, value in limits.items():
        _integer(value, key)
    require(limits['max_agent_calls'] == 3, 'This protocol has exactly three activations')
    require(limits['max_elapsed_seconds'] >= 3 * limits['turn_timeout_seconds'],
            'Elapsed limit must cover three bounded activations')
    keys(config['roles'], {'main', 'literature'}, 'roles')
    for role in config['roles'].values():
        keys(role, {'model'}, 'role')
        require(role['model'] is None or isinstance(role['model'], str) and bool(role['model'].strip()), 'Invalid model')
    allowed = config['allowed_parameters']
    keys(allowed, {'binder_length', 'seed_base'}, 'allowed parameters')
    require(isinstance(allowed['binder_length'], list) and bool(allowed['binder_length']), 'Missing allowed lengths')
    for length in allowed['binder_length']:
        _integer(length, 'binder length')
    require(len(set(allowed['binder_length'])) == len(allowed['binder_length']), 'Duplicate allowed lengths')
    keys(allowed['seed_base'], {'min', 'max'}, 'seed range')
    for value in allowed['seed_base'].values():
        _integer(value, 'seed bound')
    require(allowed['seed_base']['min'] <= allowed['seed_base']['max'], 'Reversed seed range')
    files = {'inputs/' + name: _input(path.parent, name).read_bytes() for name in names}
    documents = {name: files['inputs/' + name].decode('utf-8') for name in config['documents']}
    template = json.loads(files['inputs/' + config['template']])
    validate_template(template, config)
    expectations = json.loads(files['inputs/' + config['expectations']])
    evaluation.validate_expectations(expectations, documents, config)
    for directory, names in (('roles', ('main', 'literature')),
                             ('prompts', ('main-request', 'literature', 'main-config'))):
        for name in names:
            relative = f'{directory}/{name}.md'
            files[relative] = (TEMPLATES / relative).read_bytes()
    return config, files


def validate_template(template: dict, config: dict) -> None:
    keys(template, {'schema_version', 'kind', 'fixture', 'protocol', 'project_template'}, 'template')
    require(type(template['schema_version']) is int and template['schema_version'] == 1
            and template['kind'] == 'rfd4-configuration-only'
            and template['fixture'] == config['fixture'], 'Template must match this configuration-only fixture')
    protocol = template['protocol']
    keys(protocol, {'generator', 'binder_length', 'sampling', 'recycle_strategy'}, 'protocol')
    require(protocol['generator'] == 'rfd4_proteina' and protocol['recycle_strategy'] == 'thinking_medium',
            'Unsupported generator/recycling in this narrow test')
    require(type(protocol['binder_length']) is int and protocol['binder_length'] in config['allowed_parameters']['binder_length'],
            'Template length outside allowed choices')
    keys(template['project_template'], {'tools'}, 'project template')
    keys(template['project_template']['tools'], {'rfd4_proteina'}, 'template tools')
    tool = template['project_template']['tools']['rfd4_proteina']
    keys(tool, {'sampling'}, 'RFD4 fragment')
    sampling = protocol['sampling']
    keys(sampling, {'jobs', 'designs_per_job', 'batch_size', 'seed_base'}, 'sampling')
    for key, value in sampling.items():
        _integer(value, key)
    require(tool['sampling'] == sampling, 'Template sampling locations disagree')
    bounds = config['allowed_parameters']['seed_base']
    require(bounds['min'] <= sampling['seed_base'] <= bounds['max'], 'Template seed outside permitted range')


@contextmanager
def lock(work: Path):
    require(not work.is_symlink() and work.stat().st_uid == os.getuid() and not work.stat().st_mode & 0o077,
            'Workspace must be private (0700), owned by this user and not a symlink')
    descriptor = os.open(work, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise store.RunnerError('Another process holds the workspace lock') from error
        yield descriptor
    finally:
        os.close(descriptor)


def initialize(work: Path, prepared: tuple) -> dict:
    config, files = prepared
    runtime = roles.load(work)
    if runtime is not None:
        require(set(runtime['bindings']) == {'main', 'literature'}, 'Runtime bindings do not match relay')
        require(config['limits']['max_elapsed_seconds'] == runtime['limits']['max_elapsed_seconds'],
                'Relay elapsed limit must match the installed runtime before initialization')
        require(config['goal'] == runtime['goal'], 'Relay goal must match the installed runtime')
        roles.verify_budget(work)
    store.atomic_json(work / 'config.json', config)
    for name, content in files.items():
        path = store.contained(work, name)
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        path.write_bytes(content)
        path.chmod(0o400)
    (work / 'config.json').chmod(0o400)
    for directory in ('phases', 'messages'):
        (work / directory).mkdir(mode=0o700)
    now = time.time()
    metadata = {'schema_version': 2, 'runtime': store.runtime_provenance(),
                'run_id': str(uuid.uuid4()), 'started_at': store.stamp(now),
                'started_epoch': now, 'deadline_epoch': now + config['limits']['max_elapsed_seconds'],
                'sha256': {name: store.digest(work / name) for name in ('config.json', *files)}}
    metadata['sha256'].update(roles.hashes(work))
    store.atomic_json(work / 'run-metadata.json', metadata)
    store.atomic_json(work / 'run-state.json', {'status': 'ready', 'reason': 'Inputs snapshotted; no agents called yet', 'phases': []})
    return metadata


def verify(work: Path, hashes: dict) -> None:
    metadata = store.load_json(work / 'run-metadata.json')
    require(metadata.get('schema_version') == 2,
            'Unsupported document metadata; checkout-bound workspaces require a new run')
    require(metadata.get('runtime') == store.runtime_provenance(),
            'Installed runtime differs from immutable document metadata')
    for name, expected in hashes.items():
        path = store.contained(work, name)
        require(not path.is_symlink() and store.digest(path) == expected, f'Immutable input or handoff changed: {name}')
    require(roles.hashes(work).items() <= hashes.items(), 'Runtime snapshots missing from relay metadata')
    roles.verify_budget(work)
