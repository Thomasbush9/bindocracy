"""Workspace snapshots and explicit handoff validation; no subprocesses or scheduling."""
from __future__ import annotations

import csv
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import sys
import time
import uuid
from datetime import datetime, timezone

TEMPLATES = Path(__file__).resolve().parents[1] / 'templates' / 'execution'
FILES = ('PLAN.md', 'STATUS.md', 'ROLE.md', 'campaign.json')
MAX_ELAPSED = 30 * 60 * 60
TURN_TIMEOUT = 900
POLL_SECONDS = 60
TOOLS = 'read,write,edit,bash,grep,glob'


class RunnerError(Exception):
    """A stopped run that needs human inspection before explicit resume."""


def stamp(seconds: float | None = None) -> str:
    return datetime.fromtimestamp(time.time() if seconds is None else seconds,
                                  timezone.utc).isoformat()


def json_text(value) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'


def atomic_json(path: Path, value) -> None:
    temporary = path.with_name(f'.{path.name}.{uuid.uuid4()}.tmp')
    try:
        with temporary.open('x', encoding='utf-8') as stream:
            stream.write(json_text(value))
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise RunnerError(f'Cannot read JSON {path}: {exc}') from exc


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def contained(work: Path, name: str) -> Path:
    if not isinstance(name, str) or not name.strip():
        raise RunnerError('Evidence paths must be nonempty strings')
    path = (work / name).resolve()
    if not path.is_relative_to(work) or path == work:
        raise RunnerError(f'Path escapes workspace: {name}')
    return path


def workspace_path(value: str | Path) -> Path:
    raw = Path(value)
    if not raw.is_absolute():
        raise RunnerError('Run directory must be absolute')
    if any(path.is_symlink() for path in (raw, *raw.parents)):
        raise RunnerError('Run directory cannot contain symlinks')
    work = raw.resolve()
    if work == Path(work.anchor):
        raise RunnerError('Run directory cannot be the filesystem root')
    if work.exists() and not work.is_dir():
        raise RunnerError('Run path must be a directory')
    return work


def runtime_provenance() -> dict[str, str]:
    """Identify the installed runtime without depending on a source checkout."""
    return {'bindocracy_version': version('bindocracy'),
            'python_executable': os.path.abspath(sys.executable)}


def request_for(work: Path, config: dict) -> dict:
    return {'schema_version': 2, 'runtime': runtime_provenance(), 'work': str(work),
            'candidate_count': config['candidate_count'],
            'config_path': str(work / 'instructions' / 'campaign.json'),
            'state_path': str(work / 'state.json')}


def execution_environment() -> dict[str, str]:
    environment = os.environ.copy()
    environment['PATH'] = str(Path(sys.executable).parent) + os.pathsep + environment.get('PATH', '')
    return environment


def _object_field(parent: dict, key: str) -> dict:
    value = parent.get(key)
    if not isinstance(value, dict):
        raise RunnerError(f'campaign.json {key} must contain an object')
    return value


def config_limits(config: dict) -> dict:
    if not isinstance(config, dict):
        raise RunnerError('campaign.json must contain an object')
    count = config.get('candidate_count')
    if type(count) is not int or count <= 0:
        raise RunnerError('candidate_count must be a positive integer')
    for key in ('campaign_id', 'pipeline_name'):
        value = config.get(key)
        if (not isinstance(value, str) or not value.strip() or value.startswith('-')
                or value in {'.', '..'} or '/' in value or '\\' in value):
            raise RunnerError(f'Invalid {key}')
    limits = config.get('limits', {})
    if not isinstance(limits, dict):
        raise RunnerError('campaign.json limits must contain an object')
    resolved = {}
    for key, default in (('agent_deadline_seconds', MAX_ELAPSED),
                         ('turn_timeout_seconds', TURN_TIMEOUT), ('poll_seconds', POLL_SECONDS),
                         ('observation_timeout_seconds', 30)):
        value = limits.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise RunnerError(f'Invalid policy limit: {key}')
        resolved[key] = value
    protocol = config.get('protocol', {})
    if (not isinstance(protocol, dict) or protocol.get('generator') != 'rfd4_proteina'
            or protocol.get('primary_metric') != 'esmfold2_iptm'
            or type(protocol.get('replicate')) is not int or protocol['replicate'] != 0
            or not isinstance(protocol.get('scoring_model'), dict)
            or protocol['scoring_model'].get('name') != 'esmfold2'):
        raise RunnerError('Only RFD4 generation and ESMFold2 replicate-0 scoring are supported')
    sampling = protocol.get('sampling', {})
    if (not isinstance(sampling, dict)
            or set(sampling) != {'jobs', 'designs_per_job', 'batch_size', 'seed_base'}
            or any(type(sampling[key]) is not int or sampling[key] < (0 if key == 'seed_base' else 1)
                   for key in sampling)
            or sampling['jobs'] * sampling['designs_per_job'] != count
            or sampling['batch_size'] > sampling['designs_per_job']
            or sampling['designs_per_job'] % sampling['batch_size']
            or sampling['seed_base'] + sampling['jobs'] - 1 > 2147483647):
        raise RunnerError('Generation sampling must allocate exactly the configured count with bounded seeds')
    project = _object_field(config, 'project_template')
    tools = _object_field(project, 'tools')
    generator = _object_field(tools, 'rfd4_proteina')
    runtime = _object_field(generator, 'runtime')
    project_sampling = _object_field(generator, 'sampling')
    site = _object_field(project, 'site')
    resources = _object_field(project, 'resources')
    if (project_sampling != sampling
            or any(type(project_sampling[key]) is not int for key in sampling)
            or runtime.get('recycle_strategy') != protocol.get('recycle_strategy')
            or runtime.get('compile_lengths') != protocol.get('compile_lengths')):
        raise RunnerError('Project generator settings disagree with protocol')
    for value in (limits.get('total_gpus'), limits.get('max_workers'),
                  site.get('max_workers'), site.get('max_total_gpus'), resources.get('gpus')):
        if type(value) is not int or value != 1:
            raise RunnerError('Generation jobs must run serially on one GPU')
    return resolved


def target_assets(config: dict) -> list[str]:
    target = config.get('target')
    if not isinstance(target, dict) or not isinstance(target.get('name'), str) or not target['name'].strip():
        raise RunnerError('A named target is required')
    names = []
    for key in ('structure', 'fasta', 'metadata'):
        name = target.get(key)
        if (not isinstance(name, str) or not name.startswith('assets/')
                or '..' in Path(name).parts or Path(name).is_absolute()):
            raise RunnerError(f'Target {key} must be a relative assets/ path')
        names.append(name)
    return names


def validate_sources(sources: dict[str, bytes]) -> tuple[dict, dict]:
    config = json.loads(sources['campaign.json'])
    limits = config_limits(config)
    for name in (*FILES, *target_assets(config)):
        if name not in sources or not sources[name].strip():
            raise RunnerError(f'Missing or empty instruction snapshot: {name}')
    for name, content in sources.items():
        if (Path(name).is_absolute() or '..' in Path(name).parts
                or name not in FILES and not name.startswith('assets/') or not content.strip()):
            raise RunnerError(f'Invalid snapshot path/content: {name}')
    for key in ('structure', 'fasta', 'metadata'):
        checksum = config['target'].get(key + '_sha256')
        if not isinstance(checksum, str) or hashlib.sha256(sources[config['target'][key]]).hexdigest() != checksum:
            raise RunnerError(f'Target {key} SHA-256 mismatch')
    return config, limits


def read_sources(config_path: Path) -> dict[str, bytes]:
    selected = Path(config_path)
    config = load_json(selected)
    if isinstance(config, dict) and config.get('kind') == 'bindocracy-project':
        from bindocracy.agentic import project
        sources = project.read_sources(selected)
        validate_sources(sources)
        return sources
    config_limits(config)
    sources = {name: (TEMPLATES / name).read_bytes() for name in FILES if name != 'campaign.json'}
    sources['campaign.json'] = selected.read_bytes()
    for name in target_assets(config):
        path = selected.parent / name
        if path.is_symlink() or not path.resolve().is_relative_to(selected.parent.resolve()):
            raise RunnerError(f'Asset snapshots cannot escape or be symlinks: {path}')
        sources[name] = path.read_bytes()
    validate_sources(sources)
    return sources


def initialize(work: Path, model: str | None, sources: dict[str, bytes], *,
               deadline_epoch: float | None = None) -> dict:
    config, limits = validate_sources(sources)
    now = time.time()
    deadline = now + limits['agent_deadline_seconds']
    if deadline_epoch is not None:
        if (isinstance(deadline_epoch, bool) or not isinstance(deadline_epoch, (int, float))
                or not math.isfinite(deadline_epoch) or deadline_epoch <= now):
            raise RunnerError('Parent deadline must be finite and in the future')
        deadline = min(deadline, deadline_epoch)
    for directory in ('instructions', 'instructions/assets', 'history', 'history/turns', 'history/sessions'):
        (work / directory).mkdir(mode=0o700)
    for name, content in sources.items():
        path = work / 'instructions' / name
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        path.write_bytes(content)
        path.chmod(0o400)
    atomic_json(work / 'request.json', request_for(work, config))
    (work / 'request.json').chmod(0o400)
    immutable = ['request.json'] + ['instructions/' + name for name in sources]
    metadata = {'schema_version': 2, 'run_id': str(uuid.uuid4()),
                'work': str(work), 'runtime': runtime_provenance(), 'model': model,
                'started_at': stamp(now), 'started_epoch': now,
                'deadline_epoch': deadline, 'limits': limits,
                'sha256': {name: digest(work / name) for name in immutable}}
    atomic_json(work / 'runner-metadata.json', metadata)
    (work / 'runner-metadata.json').chmod(0o400)
    return metadata


def resume_metadata(work: Path, model: str | None) -> dict:
    metadata = load_json(work / 'runner-metadata.json')
    if not isinstance(metadata, dict) or metadata.get('schema_version') != 2:
        raise RunnerError('Unsupported runner metadata; checkout-bound workspaces cannot be resumed by the installed runtime')
    if metadata.get('work') != str(work) or metadata.get('runtime') != runtime_provenance():
        raise RunnerError('Resume workspace or installed runtime differs from immutable metadata')
    if model is not None and model != metadata.get('model'):
        raise RunnerError('--model cannot change on resume')
    try:
        uuid.UUID(metadata['run_id'])
        start, deadline = metadata['started_epoch'], metadata['deadline_epoch']
        if (isinstance(start, bool) or isinstance(deadline, bool)
                or not math.isfinite(start) or not math.isfinite(deadline)
                or deadline <= start):
            raise ValueError('invalid original deadline')
    except (KeyError, TypeError, ValueError) as exc:
        raise RunnerError(f'Invalid runner metadata: {exc}') from exc
    expected = {'request.json', *('instructions/' + name for name in FILES)}
    hashes = metadata.get('sha256')
    if (not isinstance(hashes, dict) or not expected.issubset(hashes)
            or any(name not in expected and not name.startswith('instructions/assets/') for name in hashes)):
        raise RunnerError('Incomplete or invalid immutable snapshot hashes')
    for name, checksum in hashes.items():
        if digest(contained(work, name)) != checksum:
            raise RunnerError(f'Immutable snapshot changed: {name}')
    config, limits = validate_sources({
        name.removeprefix('instructions/'): contained(work, name).read_bytes()
        for name in hashes if name.startswith('instructions/')})
    if deadline > start + limits['agent_deadline_seconds'] or metadata.get('limits', limits) != limits:
        raise RunnerError('Original configured clock limits changed')
    if load_json(work / 'request.json') != request_for(work, config):
        raise RunnerError('Resolved request no longer matches workspace/runtime')
    for name in ('history', 'history/turns', 'history/sessions'):
        path = contained(work, name)
        if not path.is_dir() or path.stat().st_mode & 0o077:
            raise RunnerError(f'Missing or nonprivate history directory: {name}')
    return metadata


def csv_ids(path: Path, count: int = 100) -> set[str]:
    scores = path.name == 'scores.csv'
    required = {'candidate_id', 'metric', 'value', 'status', 'replicate'} if scores else {'candidate_id', 'sequence'}
    with path.open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise RunnerError(f'{path.name} requires columns: {", ".join(sorted(required))}')
        ids = []
        for row in reader:
            if None in row or any(cell is None for cell in row.values()):
                raise RunnerError(f'Malformed candidate row in {path.name}')
            value = row['candidate_id'].strip()
            if not value:
                raise RunnerError(f'Missing candidate_id in {path.name}')
            if scores:
                try:
                    score = float(row['value'])
                except ValueError as exc:
                    raise RunnerError('scores.csv requires finite numeric values') from exc
                if (not math.isfinite(score) or row['status'] != 'ok' or row['replicate'] != '0'
                        or row['metric'] != 'esmfold2_iptm'):
                    raise RunnerError('scores.csv requires finite esmfold2_iptm values, status ok, replicate 0')
            elif not row['sequence'].strip():
                raise RunnerError('candidates.csv requires nonempty sequences')
            ids.append(value)
    if len(ids) != count or len(set(ids)) != count:
        raise RunnerError(f'{path.name} requires exactly {count} unique candidate_id rows')
    return set(ids)


def validate_state(work: Path) -> dict:
    state = load_json(contained(work, 'state.json'))
    if not isinstance(state, dict) or state.get('status') not in {'monitoring', 'completed', 'blocked'}:
        raise RunnerError('state.json requires status monitoring, completed, or blocked')
    evidence = state.get('evidence', [])
    if not isinstance(evidence, list):
        raise RunnerError('state.evidence must be a list of workspace file paths')
    for name in evidence:
        if not contained(work, name).is_file():
            raise RunnerError(f'Missing evidence file: {name}')
    if state['status'] == 'blocked':
        if not isinstance(state.get('reason'), str) or not state['reason'].strip():
            raise RunnerError('Blocked state requires a reason')
        return state
    if not evidence:
        raise RunnerError('Monitoring/completed state requires evidence paths')
    if state['status'] == 'completed':
        for key in ('campaign_id', 'experiment_id'):
            if not isinstance(state.get(key), str) or not state[key].strip():
                raise RunnerError(f'Completed state requires {key}')
        required = ('REPORT.md', 'decisions.jsonl', 'artifacts.json', 'candidates.csv', 'scores.csv')
        for name in required:
            path = contained(work, name)
            if not path.is_file() or not path.read_text(encoding='utf-8').strip():
                raise RunnerError(f'Completion requires nonempty {name}')
        artifacts = load_json(work / 'artifacts.json')
        if not isinstance(artifacts, (dict, list)) or not artifacts:
            raise RunnerError('artifacts.json must contain a nonempty object or list')
        with (work / 'decisions.jsonl').open(encoding='utf-8') as stream:
            decisions = [json.loads(line) for line in stream if line.strip()]
        if not decisions or any(not isinstance(item, dict) or not item for item in decisions):
            raise RunnerError('decisions.jsonl requires nonempty JSON objects')
        config = load_json(work / 'instructions/campaign.json')
        config_limits(config)
        count = config['candidate_count']
        if csv_ids(work / 'candidates.csv', count) != csv_ids(work / 'scores.csv', count):
            raise RunnerError('Candidate and score IDs do not match')
    return state


