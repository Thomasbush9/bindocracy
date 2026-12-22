"""Pinned role contexts and durable, process-locked global activation reservations."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import time
import uuid


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def _json(path: Path) -> dict:
    _require(not path.is_symlink() and path.is_file(), f'Missing or unsafe runtime file: {path}')
    value = json.loads(path.read_text(encoding='utf-8'))
    _require(isinstance(value, dict), f'Invalid runtime object: {path}')
    return value


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _path(root: Path, name: str) -> Path:
    _require(isinstance(name, str), 'Runtime paths must be strings')
    relative = PurePosixPath(name)
    _require(not relative.is_absolute() and '..' not in relative.parts
             and str(relative) == name and name != '.', 'Unsafe runtime path')
    current = root
    for part in relative.parts:
        current = current / part
        _require(not current.is_symlink(), f'Symlink runtime path: {name}')
    return current


def _atomic(path: Path, value: dict, mode: int = 0o600) -> None:
    temporary = path.with_name('.' + path.name + '.' + uuid.uuid4().hex)
    try:
        with temporary.open('x', encoding='utf-8') as stream:
            os.chmod(temporary, mode)
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)


def validate(runtime: dict) -> None:
    _require(isinstance(runtime, dict) and type(runtime.get('schema_version')) is int
             and runtime['schema_version'] == 1, 'Unsupported agent runtime schema')
    _require(set(runtime) in ({'schema_version', 'name', 'goal', 'bindings', 'limits', 'roles'},
                             {'schema_version', 'name', 'goal', 'bindings', 'limits', 'roles', 'snapshot_sha256'}),
             'Invalid agent runtime fields')
    _require(isinstance(runtime['name'], str) and bool(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', runtime['name'])),
             'Invalid runtime name')
    _require(isinstance(runtime['goal'], str) and bool(runtime['goal'].strip()), 'Missing runtime goal')
    limits = runtime['limits']
    _require(isinstance(limits, dict) and set(limits) == {'max_agent_calls', 'max_elapsed_seconds'}
             and all(type(value) is int and value > 0 for value in limits.values()), 'Invalid global agent limits')
    bindings, configured = runtime['bindings'], runtime['roles']
    _require(isinstance(bindings, dict) and set(bindings) in ({'main', 'literature'}, {'planner', 'executor'}),
             'Unsupported role bindings')
    _require(all(isinstance(name, str) for name in bindings.values()) and len(set(bindings.values())) == 2
             and isinstance(configured, dict) and set(configured) == set(bindings.values()), 'Invalid bound roles')
    for name, role in configured.items():
        _require(bool(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', name)), 'Invalid role name')
        _require(isinstance(role, dict) and set(role) == {'prompt', 'model', 'tools', 'documents', 'turn_timeout_seconds'},
                 'Invalid role fields')
        _require(role['prompt'] == f'bundle/roles/{name}.md', 'Role prompt must use its immutable bundle path')
        _require(role['model'] is None or isinstance(role['model'], str) and bool(role['model'].strip()), 'Invalid role model')
        _require(isinstance(role['tools'], list) and bool(role['tools'])
                 and all(isinstance(tool, str) and re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]*', tool) for tool in role['tools'])
                 and len(set(role['tools'])) == len(role['tools']), 'Invalid role tools')
        _require(isinstance(role['documents'], list)
                 and all(isinstance(doc, str) and re.fullmatch(r'bundle/documents/[A-Za-z0-9][A-Za-z0-9_-]*\.md', doc)
                         for doc in role['documents'])
                 and len(set(role['documents'])) == len(role['documents']), 'Invalid role documents')
        _require(type(role['turn_timeout_seconds']) is int and role['turn_timeout_seconds'] > 0,
                 'Invalid role timeout')


def install(work: Path, runtime: dict, files: dict[str, bytes]) -> None:
    """Install once, before engine initialization; never reset a resumed ledger."""
    validate(runtime)
    _require(not work.is_symlink() and work.is_dir(), 'Invalid runtime workspace')
    _require(all(not (work / name).exists() and not (work / name).is_symlink()
                 for name in ('agent-config.json', 'agent-budget.json', 'agent-calls', 'bundle')),
             'Agent runtime already installed or incomplete; refusing to overwrite')
    required = {'bundle/run.yaml', 'bundle/GOAL.md', 'bundle/campaign.json'}
    required.update(role['prompt'] for role in runtime['roles'].values())
    required.update(doc for role in runtime['roles'].values() for doc in role['documents'])
    _require(isinstance(files, dict) and required.issubset(files), 'Missing runtime snapshot inputs')
    for name, content in files.items():
        _path(work, name)
        _require(name.startswith('bundle/') and isinstance(content, bytes) and bool(content.strip()),
                 'Invalid runtime snapshot content')
    _require(files['bundle/GOAL.md'].decode('utf-8') == runtime['goal'], 'Goal differs from snapshot')
    snapshot = dict(runtime, snapshot_sha256={name: hashlib.sha256(content).hexdigest() for name, content in files.items()})
    for name, content in files.items():
        destination = _path(work, name)
        destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with destination.open('xb') as stream:
            os.chmod(destination, 0o400)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
    _atomic(work / 'agent-config.json', snapshot, 0o400)
    (work / 'agent-calls').mkdir(mode=0o700)
    _atomic(work / 'agent-budget.json', {'schema_version': 1, 'config_sha256': _digest(work / 'agent-config.json'),
                                       'max_agent_calls': runtime['limits']['max_agent_calls'], 'calls': []})


def load(work: Path) -> dict | None:
    """Read only the controller config; verify all immutable bundle inputs."""
    path = work / 'agent-config.json'
    if not path.exists() and not path.is_symlink():
        _require(not any((work / name).exists() for name in ('agent-budget.json', 'agent-calls', 'bundle')),
                 'Incomplete agent runtime installation')
        return None
    runtime = _json(path)
    validate(runtime)
    hashes = runtime.get('snapshot_sha256')
    _require(isinstance(hashes, dict), 'Missing runtime snapshot hashes')
    required = {'bundle/run.yaml', 'bundle/GOAL.md', 'bundle/campaign.json'}
    required.update(role['prompt'] for role in runtime['roles'].values())
    required.update(doc for role in runtime['roles'].values() for doc in role['documents'])
    _require(required.issubset(hashes), 'Incomplete runtime snapshot hashes')
    for name, expected in hashes.items():
        path = _path(work, name)
        _require(name.startswith('bundle/') and path.is_file() and _digest(path) == expected,
                 f'Immutable runtime input changed: {name}')
    _require((work / 'bundle/GOAL.md').read_bytes().decode('utf-8') == runtime['goal'], 'Goal differs from snapshot')
    return runtime


def hashes(work: Path) -> dict[str, str]:
    runtime = load(work)
    return {} if runtime is None else dict(runtime['snapshot_sha256'], **{'agent-config.json': _digest(work / 'agent-config.json')})


def role(work: Path, slot: str) -> dict | None:
    runtime = load(work)
    return None if runtime is None else runtime['roles'][runtime['bindings'][slot]]


def model(work: Path, slot: str, fallback: str | None) -> str | None:
    selected = role(work, slot)
    return fallback if selected is None else selected['model']


def context(work: Path, slot: str) -> dict:
    runtime = load(work)
    if runtime is None:
        return {}
    selected = runtime['roles'][runtime['bindings'][slot]]
    return {'goal': runtime['goal'], 'role': runtime['bindings'][slot],
            'documents': [str(work / name) for name in selected['documents']]}


def instructions(work: Path, slot: str) -> bytes | None:
    runtime = load(work)
    if runtime is None:
        return None
    selected = runtime['roles'][runtime['bindings'][slot]]
    prompt = (work / selected['prompt']).read_text(encoding='utf-8')
    return (prompt + '\n\nRun goal:\n' + runtime['goal']
            + '\n\nAssigned reference documents (only these bundle documents are authorized):\n'
            + '\n'.join(str(work / name) for name in selected['documents'])
            + '\nOther role prompts and agent-config.json are controller-only; do not read them.\n').encode('utf-8')


def bind(work: Path, slot: str, metadata: dict) -> dict:
    """Return role metadata for the controller; never include it in model facts."""
    runtime = load(work)
    if runtime is None:
        return metadata
    name = runtime['bindings'][slot]
    return dict(metadata, model=runtime['roles'][name]['model'], agent_runtime=str(work), agent_role=name,
                agent_runtime_sha256=_digest(work / 'agent-config.json'))


def _budget(work: Path, runtime: dict) -> dict:
    ledger = _json(work / 'agent-budget.json')
    _require(set(ledger) == {'schema_version', 'config_sha256', 'max_agent_calls', 'calls'}
             and type(ledger['schema_version']) is int and ledger['schema_version'] == 1
             and ledger['config_sha256'] == _digest(work / 'agent-config.json')
             and type(ledger['max_agent_calls']) is int
             and ledger['max_agent_calls'] == runtime['limits']['max_agent_calls']
             and isinstance(ledger['calls'], list) and len(ledger['calls']) <= ledger['max_agent_calls'],
             'Malformed or changed agent budget ledger')
    directory = _path(work, 'agent-calls')
    _require(directory.is_dir(), 'Missing durable agent reservation records')
    markers = {path.name for path in directory.iterdir()}
    _require(markers == {f'{index:06d}.json' for index in range(1, len(ledger['calls']) + 1)},
             'Agent budget ledger differs from durable reservations')
    invocations = {}
    for index, entry in enumerate(ledger['calls'], 1):
        _require(isinstance(entry, dict) and set(entry) == {'call', 'role', 'work', 'invocation', 'session_id', 'status', 'reserved_at'}
                 and type(entry['call']) is int and entry['call'] == index
                 and isinstance(entry['role'], str) and entry['role'] in runtime['roles']
                 and entry['status'] == 'reserved' and isinstance(entry['session_id'], str)
                 and type(entry['reserved_at']) in (int, float) and 0 < entry['reserved_at'] < float('inf'),
                 'Malformed durable agent reservation')
        area = _path(work, entry['work'])
        invocation = _path(work, entry['invocation'])
        _require(invocation.parent.parent == area / 'history/turns'
                 and invocation.name == 'invocation.json' and entry['invocation'] not in invocations,
                 'Invalid reserved invocation path')
        _require(_json(directory / f'{index:06d}.json') == entry, 'Changed durable agent reservation')
        invocations[entry['invocation']] = entry
        if invocation.exists():
            record = _json(invocation)
            _require(record.get('agent_call') == index and record.get('agent_role') == entry['role']
                     and record.get('agent_runtime') == str(work) and record.get('session_id') == entry['session_id'],
                     'Invocation differs from global agent reservation')
    # A ledger cannot be lowered/reset while invocation evidence remains. Baseline history is not ours.
    for name in ('phases', 'analyses', 'rounds'):
        directory = _path(work, name)
        if directory.exists():
            for path in directory.glob('*/history/turns/*/invocation.json'):
                record = _json(path)
                if record.get('agent_runtime') == str(work):
                    _require(path.relative_to(work).as_posix() in invocations,
                             'Uncharged invocation missing from global agent budget')
    return ledger


@contextmanager
def _budget_lock(work: Path):
    path = _path(work, '.agent-budget.lock')
    descriptor = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield descriptor
    except BlockingIOError as error:
        raise ValueError('Another agent invocation holds the global budget lock') from error
    finally:
        os.close(descriptor)


def read_budget(work: Path) -> dict | None:
    """Inspect the atomic ledger without taking or creating an execution lock."""
    runtime = load(work)
    return None if runtime is None else _budget(work, runtime)


def verify_budget(work: Path) -> dict | None:
    runtime = load(work)
    if runtime is None:
        return None
    with _budget_lock(work):
        return _budget(work, runtime)


def invocation_role(metadata: dict) -> tuple[Path, dict] | None:
    if 'agent_runtime' not in metadata:
        return None
    root = Path(metadata['agent_runtime'])
    _require(root.is_absolute() and not root.is_symlink(), 'Invalid agent runtime root')
    runtime = load(root)
    _require(runtime is not None and _digest(root / 'agent-config.json') == metadata.get('agent_runtime_sha256'),
             'Pinned agent runtime changed')
    name = metadata.get('agent_role')
    _require(name in runtime['roles'], 'Unknown agent role')
    selected = runtime['roles'][name]
    _require(metadata['model'] == selected['model'], 'Agent model differs from pinned role')
    return root, selected


@contextmanager
def reserve(work: Path, metadata: dict, invocation: Path, session_id: str):
    """Reserve before Popen; retain the lock in the child even if its controller dies."""
    selected = invocation_role(metadata)
    if selected is None:
        yield None, None
        return
    root, _ = selected
    runtime = load(root)
    with _budget_lock(root) as descriptor:
        ledger = _budget(root, runtime)
        _require(len(ledger['calls']) < ledger['max_agent_calls'], 'Global agent-call budget exhausted')
        entry = {'call': len(ledger['calls']) + 1, 'role': metadata['agent_role'],
                 'work': work.relative_to(root).as_posix(), 'invocation': invocation.relative_to(root).as_posix(),
                 'session_id': session_id, 'status': 'reserved', 'reserved_at': time.time()}
        # Marker first: an interruption between these two durable writes is rejected, never refunded.
        _atomic(root / 'agent-calls' / f'{entry["call"]:06d}.json', entry, 0o400)
        ledger['calls'].append(entry)
        _atomic(root / 'agent-budget.json', ledger)
        yield entry['call'], descriptor
