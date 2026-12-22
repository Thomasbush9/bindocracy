"""Immutable campaign inputs and read-only baseline provenance."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import time
import uuid

from bindocracy.agentic.execution import state as store
from bindocracy.agentic.bundle import roles
from . import policy

SOURCE = Path(__file__).resolve().parents[1] / 'templates/campaign'


def prepare(config_path: Path) -> tuple[dict, dict, dict, dict]:
    config = policy.load_policy(config_path)
    sources = store.read_sources(Path(config['experiment_config']))
    template = json.loads(sources['campaign.json'])
    policy.validate_template(config, template)
    evidence = (initial_context(config, template) if config['baseline_work'] is None
                else policy.evaluate_run(Path(config['baseline_work']), config,
                                         label='baseline', expected_config=template))
    return config, template, sources, evidence


def initial_context(config: dict, template: dict) -> dict:
    """Reviewed configuration is evidence for planning, never a measured cohort."""
    return {'schema_version': 1, 'kind': 'initial-context', 'label': 'Reviewed initial configuration',
            'description': 'No previous results; no candidates have been generated or measured.',
            'configuration_path': 'experiment.json', 'policy_path': 'campaign.json',
            'parameters': policy.parameters(template, config),
            'objective': config['objective'], 'filters': config['filters'],
            'measurements_available': False}


@contextmanager
def lock(work: Path):
    if work.is_symlink() or work.stat().st_uid != os.getuid() or work.stat().st_mode & 0o077:
        raise store.RunnerError('Workspace must be owned by this user, private (0700), and not a symlink')
    descriptor = os.open(work, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise store.RunnerError(f'Another runner holds the workspace lock: {work}') from error
        yield descriptor
    finally:
        os.close(descriptor)


def initialize(work: Path, prepared: tuple, model: str | None) -> dict:
    config, template, sources, _ = prepared
    fresh = config['baseline_work'] is None
    runtime = roles.load(work)
    if runtime is not None:
        if (set(runtime['bindings']) != {'planner', 'executor'}
                or runtime['limits']['max_elapsed_seconds'] != config['budget']['max_elapsed_seconds']):
            raise store.RunnerError('Campaign bindings/elapsed limit must match the installed runtime')
        roles.verify_budget(work)
    for directory in ('templates', 'planner', 'analyses', 'rounds'):
        (work / directory).mkdir(mode=0o700)
    store.atomic_json(work / 'campaign.json', config)
    store.atomic_json(work / 'experiment.json', template)
    for name, content in sources.items():
        path = store.contained(work, 'templates/' + name)
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        path.write_bytes(content)
    for name in ('ROLE.md', 'PLAN.md'):
        (work / 'planner' / name).write_bytes((SOURCE / name).read_bytes())
    now = time.time()
    metadata = {'schema_version': 1, 'run_id': str(uuid.uuid4()), 'work': str(work),
                **store.runtime_provenance(),
                'initial_evidence': 'initial-context.json' if fresh else 'baseline/evaluation.json',
                'model': model, 'started_at': store.stamp(now), 'started_epoch': now,
                'deadline_epoch': now + config['budget']['max_elapsed_seconds'], 'sha256': {}}
    store.atomic_json(work / 'campaign-metadata.json', metadata)
    store.atomic_json(work / 'campaign-state.json', {
        'schema_version': 1, 'status': 'initializing', 'reason': 'Freezing initial campaign evidence',
        'rounds': [], 'analyses': []})
    if fresh:
        context = initial_context(config, template)
        if runtime is not None:
            context['goal'] = runtime['goal']
        store.atomic_json(work / 'initial-context.json', context)
    else:
        baseline = policy.import_baseline(Path(config['baseline_work']), work / 'baseline', config, template)
        store.atomic_json(work / 'baseline/evaluation.json', baseline)
    inputs = [work / 'campaign.json', work / 'experiment.json']
    if fresh:
        inputs.append(work / 'initial-context.json')
    for directory in ('templates', 'planner', 'baseline'):
        inputs.extend(path for path in (work / directory).rglob('*') if path.is_file())
    for path in inputs:
        if path.is_symlink():
            raise store.RunnerError(f'Symlink cannot be a campaign input: {path}')
        metadata['sha256'][path.relative_to(work).as_posix()] = store.digest(path)
        path.chmod(0o400)
    metadata['sha256'].update(roles.hashes(work))
    store.atomic_json(work / 'campaign-metadata.json', metadata)
    (work / 'campaign-metadata.json').chmod(0o400)
    state = store.load_json(work / 'campaign-state.json')
    state.update(status='running', reason=('No previous results; ready for initial configuration review'
                                         if fresh else 'Baseline imported; ready for evidence review'))
    save(work, state)
    return metadata


def verify(work: Path, model: str | None = None, *, read_only: bool = False) -> dict:
    metadata = store.load_json(work / 'campaign-metadata.json')
    if (metadata.get('schema_version') != 1 or metadata.get('work') != str(work)
            or any(metadata.get(key) != value for key, value in store.runtime_provenance().items())):
        raise store.RunnerError('Campaign snapshot is incompatible with this workspace, installed version or Python')
    if model is not None and model != metadata['model']:
        raise store.RunnerError('--model cannot change on resume')
    config = store.load_json(work / 'campaign.json')
    initial_evidence = 'initial-context.json' if config['baseline_work'] is None else 'baseline/evaluation.json'
    if metadata.get('initial_evidence') != initial_evidence:
        raise store.RunnerError('Campaign initial evidence mode changed or snapshot is incompatible')
    hashes = metadata.get('sha256', {})
    required = {'campaign.json', 'experiment.json', initial_evidence,
                'templates/campaign.json', 'templates/PLAN.md', 'templates/ROLE.md',
                'templates/STATUS.md', 'planner/ROLE.md', 'planner/PLAN.md'}
    if not required.issubset(hashes):
        raise store.RunnerError('Campaign initialization is incomplete; no new work can be admitted')
    for name, checksum in hashes.items():
        path = store.contained(work, name)
        if path.is_symlink() or store.digest(path) != checksum:
            raise store.RunnerError(f'Immutable campaign input changed: {name}')
    if metadata['deadline_epoch'] - metadata['started_epoch'] != config['budget']['max_elapsed_seconds']:
        raise store.RunnerError('Campaign original deadline changed')
    runtime = roles.load(work)
    if runtime is not None:
        if (runtime['limits']['max_elapsed_seconds'] != config['budget']['max_elapsed_seconds']
                or not roles.hashes(work).items() <= hashes.items()):
            raise store.RunnerError('Campaign runtime hashes or elapsed limit changed')
        if read_only:
            roles.read_budget(work)
        else:
            roles.verify_budget(work)
    return metadata


def save(work: Path, state: dict) -> None:
    state['updated_at'] = store.stamp()
    store.atomic_json(work / 'campaign-state.json', state)


def sources(work: Path, config: dict, *, analysis: bool = False) -> dict[str, bytes]:
    metadata = store.load_json(work / 'campaign-metadata.json')
    snapshot = {name.removeprefix('templates/'): (work / name).read_bytes()
                for name in metadata['sha256'] if name.startswith('templates/')}
    snapshot['campaign.json'] = store.json_text(config).encode()
    if analysis:
        snapshot['ROLE.md'] = (work / 'planner/ROLE.md').read_bytes()
        snapshot['PLAN.md'] = snapshot['STATUS.md'] = (work / 'planner/PLAN.md').read_bytes()
    instructions = roles.instructions(work, 'planner' if analysis else 'executor')
    if instructions is not None:
        snapshot['ROLE.md'] = instructions
    return snapshot


def totals(state: dict, config: dict) -> tuple[int, float]:
    # Charges are reservations, never inferred usage; partial/failed rounds keep their charge.
    for index, item in enumerate(state['rounds'], 1):
        if (item['index'] != index or item['work'] != f'rounds/{index:03d}'
                or item['reserved_candidates'] != config['budget']['candidates_per_round']
                or item['reserved_gpu_hours'] != policy.reserved_gpu_hours(config, item['parameters'])):
            raise store.RunnerError('Invalid durable round reservation')
    if len(state['rounds']) > config['budget']['max_rounds']:
        raise store.RunnerError('Durable round count exceeds configured budget')
    return (sum(item['reserved_candidates'] for item in state['rounds']),
            sum(item['reserved_gpu_hours'] for item in state['rounds']))


def verify_records(work: Path, state: dict) -> None:
    for item in state['analyses']:
        if item['status'] == 'accepted':
            path = store.contained(work, item['proposal_path'])
            if store.digest(path) != item['proposal_sha256']:
                raise store.RunnerError('Accepted experiment proposal changed')
    for item in state['rounds']:
        if item['status'] in {'publishing', 'completed'}:
            path = store.contained(work, item['evaluation_path'])
            if store.digest(path) != item['evaluation_sha256']:
                raise store.RunnerError('Recorded round evaluation changed')
        if item['status'] == 'completed' and 'publication_path' in item:
            path = store.contained(work, item['publication_path'])
            if store.digest(path) != item['publication_sha256']:
                raise store.RunnerError('Completed round publication receipt changed')


def evaluations(work: Path, state: dict) -> list[dict]:
    """Actual measured cohorts only, including evaluated rounds awaiting publication."""
    config = store.load_json(work / 'campaign.json')
    paths = [] if config['baseline_work'] is None else ['baseline/evaluation.json']
    paths.extend(item['evaluation_path'] for item in state['rounds']
                 if item['status'] in {'publishing', 'completed'})
    return [dict(store.load_json(store.contained(work, name)), evidence_path=name) for name in paths]


def evidence(work: Path, state: dict) -> list[dict]:
    """Initial configuration can support only the first, as-yet unmeasured proposal."""
    measured = evaluations(work, state)
    if measured:
        return measured
    return [dict(store.load_json(work / 'initial-context.json'), evidence_path='initial-context.json')]
