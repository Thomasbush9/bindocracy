"""Offline admission, immutable baseline snapshots, and conservative score evaluation."""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import csv
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import statistics

from bindocracy.agentic.execution.state import RunnerError
from bindocracy.agentic.bundle import rules as parameter_rules

_POLICY_KEYS = {'schema_version', 'campaign_id', 'experiment_config', 'baseline_work',
                'objective', 'filters', 'budget', 'parameter_rules', 'round_limits'}
_PARAMETER_PATHS = {
    'binder_length': ['/protocol/binder_length'],
    'recycle_strategy': ['/protocol/recycle_strategy',
                         '/project_template/tools/rfd4_proteina/runtime/recycle_strategy'],
    **{name: [f'/protocol/sampling/{name}', f'/project_template/tools/rfd4_proteina/sampling/{name}']
       for name in ('seed_base', 'jobs', 'designs_per_job', 'batch_size')},
}
# Documented RFD4 composed groups, not arbitrary Hydra overrides.
_RECYCLE_STRATEGIES = {'thinking_low', 'thinking_medium', 'thinking_high',
                      *{f'{level}/{shape}' for level in ('low', 'medium', 'high')
                        for shape in ('flat', 'front_loaded', 'midpeak')}}
_LIMIT_KEYS = {'gpu_worker_walltime', 'pipeline_deadline_seconds', 'stage_deadline_seconds',
               'controller_walltime', 'agent_deadline_seconds', 'turn_timeout_seconds', 'poll_seconds'}
_AMINO_ACIDS = frozenset('ACDEFGHIKLMNPQRSTVWY')


def _require(condition, message: str) -> None:
    if not condition:
        raise RunnerError(message)


def _object(value, keys: set[str], name: str) -> None:
    _require(isinstance(value, dict) and set(value) == keys, f'{name} requires exactly {sorted(keys)}')


def _integer(value, name: str, minimum: int = 1, maximum: int | None = None) -> None:
    _require(type(value) is int and value >= minimum and (maximum is None or value <= maximum),
             f'{name} must be an integer in the permitted range')


def _number(value, name: str, minimum: float = 0) -> None:
    _require(type(value) in (int, float) and math.isfinite(value) and value > minimum,
             f'{name} must be finite and greater than {minimum}')


def _text(value, name: str) -> None:
    _require(isinstance(value, str) and bool(value.strip()), f'{name} must be nonempty text')


def _json(path: Path):
    try:
        return json.loads(path.read_text(encoding='utf-8'), parse_constant=lambda v: _invalid_json(v))
    except (OSError, ValueError, UnicodeError) as exc:
        raise RunnerError(f'Cannot read JSON {path}: {exc}') from exc


def _invalid_json(value):
    raise ValueError(f'Nonfinite JSON number: {value}')


def _hash(path: Path) -> str:
    try:
        with path.open('rb') as stream:
            return hashlib.file_digest(stream, 'sha256').hexdigest()
    except OSError as exc:
        raise RunnerError(f'Cannot hash {path}: {exc}') from exc


def _relative(name: str) -> PurePosixPath:
    _text(name, 'Evidence path')
    path = PurePosixPath(name)
    _require(not path.is_absolute() and '..' not in path.parts and '\\' not in name
             and str(path) == name and name != '.', 'Evidence paths must be normalized relative paths')
    return path


def _contained(root: Path, name: str) -> Path:
    _relative(name)
    path = root / name
    _require(path.resolve().is_relative_to(root.resolve()), f'Path escapes workspace: {name}')
    return path


def _walltime(value) -> int:
    _require(isinstance(value, str) and re.fullmatch(r'\d{2,}:\d{2}:\d{2}', value) is not None,
             'Walltime must use HH:MM:SS')
    hours, minutes, seconds = map(int, value.split(':'))
    _require(minutes < 60 and seconds < 60 and hours * 3600 + minutes * 60 + seconds > 0,
             'Invalid walltime')
    return hours * 3600 + minutes * 60 + seconds


def _validate_policy(policy: dict) -> None:
    _object(policy, _POLICY_KEYS, 'Policy')
    _require(type(policy['schema_version']) is int and policy['schema_version'] == 2,
             'Unsupported policy schema')
    _require(isinstance(policy['campaign_id'], str)
             and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', policy['campaign_id']) is not None,
             'campaign_id must be a safe identifier')
    for key in ('experiment_config', 'baseline_work'):
        if key == 'baseline_work' and policy[key] is None:
            continue
        _text(policy[key], key)
        _require('\x00' not in policy[key], f'Invalid {key}')
    objective = policy['objective']
    _object(objective, {'metric', 'replicate', 'operator', 'threshold', 'minimum_qualifying_candidates'}, 'objective')
    _require(objective['metric'] == 'esmfold2_iptm' and type(objective['replicate']) is int
             and objective['replicate'] == 0 and objective['operator'] == '>'
             and type(objective['threshold']) in (int, float) and 0 <= objective['threshold'] <= 1,
             'Objective requires replicate-zero esmfold2_iptm strictly above a threshold in [0, 1]')
    _integer(objective['minimum_qualifying_candidates'], 'minimum_qualifying_candidates')
    filters = policy['filters']
    _object(filters, {'canonical_sequence', 'require_expected_length', 'deduplicate_sequences', 'score_range'}, 'filters')
    _require(all(filters[k] is True for k in ('canonical_sequence', 'require_expected_length', 'deduplicate_sequences')),
             'All declared validity filters must remain enabled')
    _require(isinstance(filters['score_range'], list) and len(filters['score_range']) == 2
             and all(type(v) in (int, float) for v in filters['score_range'])
             and filters['score_range'] == [0, 1], 'ipTM score_range must be [0, 1]')
    budget = policy['budget']
    _object(budget, {'max_rounds', 'candidates_per_round', 'max_new_candidates', 'max_reserved_gpu_hours',
                     'max_elapsed_seconds', 'max_planner_calls'}, 'budget')
    for key in ('max_rounds', 'candidates_per_round', 'max_new_candidates',
                'max_elapsed_seconds', 'max_planner_calls'):
        _integer(budget[key], key)
    _number(budget['max_reserved_gpu_hours'], 'max_reserved_gpu_hours')
    _require(budget['candidates_per_round'] <= budget['max_new_candidates']
             <= budget['max_rounds'] * budget['candidates_per_round'], 'Inconsistent candidate budgets')
    _require(objective['minimum_qualifying_candidates'] <= budget['max_new_candidates'],
             'Qualifying candidate requirement exceeds new-candidate budget')
    rules = policy['parameter_rules']
    try:
        parameter_rules.validate(rules)
    except parameter_rules.RuleError as exc:
        raise RunnerError(str(exc)) from exc
    _object(rules, set(_PARAMETER_PATHS), 'parameter_rules')
    for name, paths in _PARAMETER_PATHS.items():
        rule = rules[name]
        _require(set(rule['paths']) == set(paths), f'{name} must use exactly its supported scientific paths')
        if name == 'recycle_strategy':
            _require(rule['type'] == 'string' and 'choices' in rule
                     and set(rule['choices']).issubset(_RECYCLE_STRATEGIES),
                     'Unsupported RFD4 recycle strategy')
        else:
            _require(rule['type'] == 'integer', f'{name} must be integer-valued')
            lower, upper = _bounds(rule)
            _integer(lower, name, minimum=0 if name == 'seed_base' else 1)
            _integer(upper, name, minimum=0 if name == 'seed_base' else 1,
                     maximum=2147483647 if name == 'seed_base' else None)
    _require(_bounds(rules['seed_base'])[1] + _bounds(rules['jobs'])[1] - 1 <= 2147483647,
             'Effective per-job seed exceeds the supported range')
    limits = policy['round_limits']
    _object(limits, _LIMIT_KEYS, 'round_limits')
    worker = _walltime(limits['gpu_worker_walltime'])
    controller = _walltime(limits['controller_walltime'])
    for key in _LIMIT_KEYS - {'gpu_worker_walltime', 'controller_walltime'}:
        _integer(limits[key], key)
    _require(_bounds(rules['jobs'])[1] * worker <= limits['stage_deadline_seconds']
             and 2 * limits['stage_deadline_seconds'] <= limits['pipeline_deadline_seconds']
             <= controller <= limits['agent_deadline_seconds'] <= budget['max_elapsed_seconds'],
             'Round stage, pipeline, controller, agent and campaign clocks are inconsistent')
    _require(limits['poll_seconds'] <= limits['turn_timeout_seconds'] <= limits['stage_deadline_seconds'],
             'Polling/turn clocks exceed stage deadline')
    _require((_minimum_jobs(policy) + 1) * worker / 3600 <= budget['max_reserved_gpu_hours'],
             'Budget cannot reserve one complete round')


def load_policy(path: Path) -> dict:
    """Validate and resolve policy paths without modifying the source configuration."""
    policy = _json(Path(path))
    _validate_policy(policy)
    for name in ('experiment_config', 'baseline_work'):
        if policy[name] is not None:
            policy[name] = str((Path(path).resolve().parent / policy[name]).resolve())
    return policy


def _bounds(rule: dict) -> tuple:
    return (min(rule['choices']), max(rule['choices'])) if 'choices' in rule else (rule['min'], rule['max'])


def _contains(rule: dict, value: int) -> bool:
    return value in rule['choices'] if 'choices' in rule else rule['min'] <= value <= rule['max']


def _divisors(value: int) -> list[int]:
    result = set()
    for divisor in range(1, math.isqrt(value) + 1):
        if value % divisor == 0:
            result.update((divisor, value // divisor))
    return sorted(result)


def _minimum_jobs(policy: dict) -> int:
    rules = policy['parameter_rules']
    count = policy['budget']['candidates_per_round']
    jobs = sorted(rules['jobs']['choices']) if 'choices' in rules['jobs'] else _divisors(count)
    for job_count in jobs:
        if count % job_count or not _contains(rules['jobs'], job_count):
            continue
        designs = count // job_count
        if not _contains(rules['designs_per_job'], designs):
            continue
        batch_rule = rules['batch_size']
        batches = batch_rule['choices'] if 'choices' in batch_rule else _divisors(designs)
        if any(batch <= designs and designs % batch == 0 and _contains(batch_rule, batch) for batch in batches):
            return job_count
    raise RunnerError('Parameter rules admit no allocation with the fixed candidate count')


def parameters(config: dict, policy: dict) -> dict:
    """Extract the full recorded map, including historical values outside proposal bounds."""
    try:
        return parameter_rules.extract(config, policy['parameter_rules'])
    except (parameter_rules.RuleError, KeyError, TypeError) as exc:
        raise RunnerError(f'Invalid recorded generation parameters: {exc}') from exc


def _allocation(values: dict, count: int) -> None:
    for name in ('binder_length', 'jobs', 'designs_per_job', 'batch_size'):
        _integer(values[name], name)
    _integer(values['seed_base'], 'seed_base', minimum=0, maximum=2147483647)
    _require(values['seed_base'] + values['jobs'] - 1 <= 2147483647, 'Effective per-job seed exceeds the supported range')
    _require(values['recycle_strategy'] in _RECYCLE_STRATEGIES, 'Unsupported RFD4 recycle strategy')
    _require(values['jobs'] * values['designs_per_job'] == count,
             'jobs * designs_per_job must equal the fixed candidate count')
    _require(values['batch_size'] <= values['designs_per_job']
             and values['designs_per_job'] % values['batch_size'] == 0,
             'batch_size must divide designs_per_job without extra samples')


def _fingerprint(config: dict) -> dict:
    """Paths may relocate; target bytes and complete scoring configuration may not."""
    try:
        target = config['target']
        protocol = config['protocol']
        identity = {key: target[key] for key in ('name', 'chain', 'hotspots', 'structure_sha256', 'fasta_sha256', 'metadata_sha256')}
        for key in ('structure_sha256', 'fasta_sha256', 'metadata_sha256'):
            _require(isinstance(identity[key], str) and re.fullmatch('[0-9a-f]{64}', identity[key]) is not None,
                     f'Target requires pinned {key}')
        scoring = {key: value for key, value in protocol.items()
                   if key not in {'binder_length', 'sampling', 'recycle_strategy', 'ranking_note'}}
        return {'target': identity, 'protocol': scoring,
                'scorer': config['project_template']['tools']['scorer'],
                'required_weight_snapshots': config['required_weight_snapshots']}
    except (KeyError, TypeError) as exc:
        raise RunnerError('Incomplete target/scoring fingerprint') from exc


def validate_template(policy: dict, template: dict) -> None:
    _validate_policy(policy)
    try:
        _require(isinstance(template, dict) and type(template['schema_version']) is int
                 and template['schema_version'] == 1, 'Unsupported experiment schema')
        _integer(template['candidate_count'], 'Template candidate_count')
        _text(template['campaign_id'], 'Template campaign_id')
        _text(template['pipeline_name'], 'Template pipeline_name')
        protocol = template['protocol']
        _allocation(parameters(template, policy), template['candidate_count'])
        _fingerprint(template)
        _require(protocol['generator'] == 'rfd4_proteina' and protocol['primary_metric'] == policy['objective']['metric']
                 and type(protocol['replicate']) is int and protocol['replicate'] == policy['objective']['replicate']
                 and protocol['rank_direction'] == 'descending', 'Template generator, metric or ranking differs')
        model = protocol['scoring_model']
        _require(model['name'] == 'esmfold2', 'ESMFold2 scoring is required')
        for key in ('recycling_steps', 'num_samples', 'sampling_steps'):
            _integer(model[key], f'scoring_model.{key}')
        _integer(model['seed'], 'Scoring seed', minimum=0)
        _require(type(model['use_target_msa']) is bool, 'Invalid scoring MSA setting')
        _require(protocol['scoring_readers'] == {'complex': True, 'monomer': False, 'epitope': False, 'inverse_folding': False}
                 and type(protocol['scoring_shards']) is int and protocol['scoring_shards'] == 1,
                 'Exactly one complex scoring stage is required')
        _text(protocol['scoring_preset'], 'scoring_preset')
        _require(type(protocol['save_structures']) is bool, 'Invalid save_structures setting')
        _object(protocol['sampling'], {'jobs', 'designs_per_job', 'batch_size', 'seed_base'}, 'Protocol sampling')
        for key, value in protocol['sampling'].items():
            _integer(value, f'Protocol sampling {key}', minimum=0 if key == 'seed_base' else 1)
        limits = template['limits']
        project = template['project_template']
        for value in (limits['total_gpus'], limits['max_workers'], project['site']['max_workers'],
                      project['site']['max_total_gpus'], project['resources']['gpus']):
            _require(type(value) is int and value == 1, 'Only one GPU and one worker are permitted')
        _require(type(limits['scientific_retries']) is int and limits['scientific_retries'] == 0,
                 'Scientific retries are prohibited')
        _require(type(project['site']['controller']['gpus']) is int and project['site']['controller']['gpus'] == 0,
                 'Controller must not reserve a GPU')
        for key in ('allow_downloads', 'allow_installation', 'allow_shared_asset_modification'):
            _require(limits[key] is False, f'{key} must remain disabled')
        for key in ('generation_memory_gb', 'scoring_memory_gb', 'worker_cpus'):
            _integer(limits[key], key)
        project_backed = template.get('project_context') is not None
        _text(limits['gpu_partition'], 'GPU partition')
        if not project_backed:
            _require('h100' in limits['gpu_partition'].lower(), 'An H100 partition is required')
        _require(project['cluster']['default_partition'] == limits['gpu_partition'], 'GPU partition mismatch')
        generator = project['tools']['rfd4_proteina']
        _require(set(project['tools']) == {'rfd4_proteina', 'scorer'}, 'Only generation and scoring tools are permitted')
        _object(generator['sampling'], {'jobs', 'designs_per_job', 'batch_size', 'seed_base'}, 'Project sampling')
        for key, value in generator['sampling'].items():
            _integer(value, f'Project sampling {key}', minimum=0 if key == 'seed_base' else 1)
        _require(generator['sampling'] == protocol['sampling']
                 and generator['runtime']['recycle_strategy'] == protocol['recycle_strategy']
                 and generator['runtime']['compile_lengths'] == protocol['compile_lengths'],
                 'Project generator settings disagree with protocol')
        if project_backed:
            compiled = protocol['compile_lengths']
            _require(compiled is None or (isinstance(compiled, list)
                     and all(type(value) is int and value > 0 and value % 16 == 0 for value in compiled)),
                     'Native compile lengths must be positive multiples of 16')
        else:
            _require(protocol['compile_lengths'] is None, 'Fixed compiled lengths do not support the bounded length search')
        target = template['target']
        for key in ('name', 'chain', 'structure', 'fasta', 'metadata'):
            _text(target[key], f'target.{key}')
        _require(isinstance(target['hotspots'], list), 'Target hotspots must be a list')
        scorer = project['tools']['scorer']
        _require(isinstance(scorer, dict) and isinstance(scorer.get('runtime'), dict),
                 'Scorer requires a fixed runtime')
        for key in ('container', 'weights', 'exec_wrapper'):
            _text(scorer['runtime'][key], f'scorer.runtime.{key}')
        if project_backed:
            _text(scorer['runtime']['scratch'], 'scorer.runtime.scratch')
            if scorer['runtime'].get('dev_source') is not None:
                _text(scorer['runtime']['dev_source'], 'scorer.runtime.dev_source')
        else:
            _text(scorer['runtime']['dev_source'], 'scorer.runtime.dev_source')
        snapshots = template['required_weight_snapshots']
        _require(isinstance(snapshots, dict), 'Weight snapshots must be an object')
        if not project_backed:
            _require({'esmfold2', 'esmc6b'}.issubset(snapshots),
                     'Both ESMFold2 and ESMC weight snapshots must be pinned')
        for value in snapshots.values():
            _text(value, 'Weight snapshot')
    except (KeyError, TypeError, AttributeError) as exc:
        raise RunnerError(f'Incomplete experiment template: {exc}') from exc


def validate_proposal(proposal: dict, policy: dict, *, prior_parameters: list[dict], evidence_paths: set[str]) -> dict:
    _validate_policy(policy)
    _require(isinstance(proposal, dict), 'Proposal must be an object')
    action = proposal.get('action')
    _require(action in ('run', 'stop'), 'Proposal action must be run or stop')
    keys = {'schema_version', 'action', 'observation', 'hypothesis', 'rationale', 'expected_outcome', 'evidence'}
    _object(proposal, keys | ({'parameters'} if action == 'run' else set()), 'Proposal')
    _require(type(proposal['schema_version']) is int and proposal['schema_version'] == 1, 'Unsupported proposal schema')
    result = deepcopy(proposal)
    for key in ('observation', 'hypothesis', 'rationale', 'expected_outcome'):
        _text(proposal[key], key)
        result[key] = proposal[key].strip()
    evidence = proposal['evidence']
    _require(isinstance(evidence, list) and bool(evidence), 'Proposal requires reviewed campaign evidence')
    for path in evidence:
        _relative(path)
        _require((path == 'initial-context.json'
                  or re.fullmatch(r'(?:baseline|rounds/\d{3})/evaluation\.json', path) is not None)
                 and path in evidence_paths, 'Proposal evidence must refer to known campaign evidence')
    _require(len(evidence) == len(set(evidence)), 'Duplicate proposal evidence')
    if action == 'run':
        values = proposal['parameters']
        try:
            parameter_rules.validate_values(values, policy['parameter_rules'])
        except parameter_rules.RuleError as exc:
            raise RunnerError(str(exc)) from exc
        _allocation(values, policy['budget']['candidates_per_round'])
        _require(values not in prior_parameters, 'Repeated full parameter tuple is prohibited')
    return result


def minimum_reserved_gpu_hours(policy: dict) -> float:
    """Minimum feasible charge for deciding whether another proposal can be requested."""
    _validate_policy(policy)
    return (_minimum_jobs(policy) + 1) * _walltime(policy['round_limits']['gpu_worker_walltime']) / 3600


def reserved_gpu_hours(policy: dict, parameter_values: dict | None = None) -> float:
    """Charge all serial generation workers and the one all-candidate scoring worker."""
    _validate_policy(policy)
    jobs = _bounds(policy['parameter_rules']['jobs'])[1]
    if parameter_values is not None:
        try:
            parameter_rules.validate_values(parameter_values, policy['parameter_rules'])
        except parameter_rules.RuleError as exc:
            raise RunnerError(str(exc)) from exc
        _allocation(parameter_values, policy['budget']['candidates_per_round'])
        jobs = parameter_values['jobs']
    return (jobs + 1) * _walltime(policy['round_limits']['gpu_worker_walltime']) / 3600


def round_config(policy: dict, template: dict, proposal: dict, index: int) -> dict:
    validate_template(policy, template)
    _integer(index, 'Round index', maximum=policy['budget']['max_rounds'])
    # Evidence existence and prior-round uniqueness are enforced at admission; validate the entire shape here too.
    evidence = proposal.get('evidence', []) if isinstance(proposal, dict) else []
    known = {path for path in evidence if isinstance(path, str)} if isinstance(evidence, list) else set()
    validated = validate_proposal(proposal, policy, prior_parameters=[], evidence_paths=known)
    _require(validated['action'] == 'run', 'Cannot materialize a stop proposal')
    try:
        result = parameter_rules.apply(template, validated['parameters'], policy['parameter_rules'])
    except parameter_rules.RuleError as exc:
        raise RunnerError(str(exc)) from exc
    result['campaign_id'] = f"{policy['campaign_id']}-r{index:03d}"
    result['pipeline_name'] = f'screen-r{index:03d}'
    result['candidate_count'] = policy['budget']['candidates_per_round']
    result['limits'].update(policy['round_limits'])
    result['limits'].update(total_gpus=1, max_workers=1, scientific_retries=0)
    project = result['project_template']
    project['site'].update(max_workers=1, max_total_gpus=1)
    project['site']['controller'].update(walltime=policy['round_limits']['controller_walltime'], gpus=0)
    project['resources'].update(gpus=1, walltime=policy['round_limits']['gpu_worker_walltime'],
                                cpus=result['limits']['worker_cpus'], memory_gb=result['limits']['generation_memory_gb'])
    validate_template(policy, result)
    return result


def _rows(path: Path, required: set[str]) -> list[dict]:
    try:
        with path.open(newline='', encoding='utf-8') as stream:
            reader = csv.DictReader(stream)
            _require(reader.fieldnames is not None and required.issubset(reader.fieldnames)
                     and len(reader.fieldnames) == len(set(reader.fieldnames)), f'Invalid columns in {path.name}')
            rows = list(reader)
            _require(all(None not in row and all(value is not None for value in row.values()) for row in rows),
                     f'Malformed CSV rows in {path.name}')
            return rows
    except (OSError, UnicodeError, csv.Error) as exc:
        raise RunnerError(f'Cannot read {path}: {exc}') from exc


def _completed(work: Path, config: dict) -> tuple[dict, dict]:
    receipt = _json(_contained(work, 'runner-result.json'))
    state = _json(_contained(work, 'state.json'))
    _require(isinstance(receipt, dict) and receipt.get('status') == 'completed'
             and isinstance(state, dict) and state.get('status') == 'completed', 'A completed runner and handoff are required')
    _require(state.get('campaign_id') == config['campaign_id'], 'Handoff campaign identity differs from recorded config')
    _text(state.get('experiment_id'), 'Handoff experiment_id')
    nested = receipt.get('state')
    _require(isinstance(nested, dict) and nested.get('status') == 'completed'
             and nested.get('campaign_id') == state['campaign_id']
             and nested.get('experiment_id') == state['experiment_id'], 'Runner receipt and handoff identities disagree')
    evidence = state.get('evidence')
    _require(isinstance(evidence, list) and bool(evidence), 'Completed handoff requires public evidence')
    for name in evidence:
        _require(_contained(work, name).is_file(), f'Missing handoff evidence: {name}')
    return receipt, state


def evaluate_run(work: Path, policy: dict, *, label: str, expected_config: dict) -> dict:
    """Keep every candidate row; never infer a missing or ambiguous numerical score."""
    validate_template(policy, expected_config)
    work = Path(work).resolve()
    manifest_path = _contained(work, 'manifest.json')
    manifest = None
    if manifest_path.exists():
        manifest = _json(manifest_path)
        _require(isinstance(manifest, dict) and manifest.get('schema_version') == 1
                 and isinstance(manifest.get('files'), dict), 'Invalid baseline snapshot manifest')
        _text(manifest.get('source'), 'Baseline manifest source')
        for name, expected in manifest['files'].items():
            _require(_hash(_contained(work, name)) == expected, f'Baseline snapshot changed: {name}')
        _require({'instructions/campaign.json', 'runner-result.json', 'state.json', 'candidates.csv', 'scores.csv'}
                 .issubset(manifest['files']), 'Incomplete baseline snapshot manifest')
    config_path = _contained(work, 'instructions/campaign.json')
    config = _json(config_path)
    validate_template(policy, config)
    _require(_fingerprint(config) == _fingerprint(expected_config), 'Recorded target/scoring fingerprint mismatch')
    if label != 'baseline':
        _require(config == expected_config, 'Recorded round configuration differs from its admitted configuration')
    receipt, state = _completed(work, config)
    metadata_path = _contained(work, 'runner-metadata.json')
    if metadata_path.exists():
        metadata = _json(metadata_path)
        _require(isinstance(metadata, dict) and isinstance(metadata.get('sha256'), dict)
                 and metadata['sha256'].get('instructions/campaign.json') == _hash(config_path),
                 'Recorded immutable configuration hash mismatch')
        if 'run_id' in receipt:
            _require(metadata.get('run_id') == receipt['run_id'], 'Runner metadata identity mismatch')
    candidates = _rows(_contained(work, 'candidates.csv'), {'candidate_id', 'sequence'})
    scores = _rows(_contained(work, 'scores.csv'), {'candidate_id', 'metric', 'replicate', 'value', 'status'})
    _require(len(candidates) == config['candidate_count'], 'Candidate row count differs from recorded configuration')
    ids = Counter(row['candidate_id'] for row in candidates)
    _require(all(candidate_id and candidate_id == candidate_id.strip() for candidate_id in ids), 'Invalid candidate identity')
    _require(all(row['candidate_id'] in ids for row in scores), 'Score contains an unknown candidate identity')
    grouped = defaultdict(list)
    for row in scores:
        grouped[row['candidate_id']].append(row)
    objective = policy['objective']
    recorded_parameters = parameters(config, policy)
    length = config['protocol']['binder_length']
    normalized = []
    finite_scores = []
    exclusions = Counter()
    for row in candidates:
        candidate_id, sequence = row['candidate_id'], row['sequence']
        reasons = []
        if ids[candidate_id] > 1:
            reasons.append('duplicate_candidate_id')
        if not sequence or not set(sequence).issubset(_AMINO_ACIDS):
            reasons.append('invalid_sequence')
        if len(sequence) != length:
            reasons.append('unexpected_length')
        entries = grouped[candidate_id]
        matching = [entry for entry in entries if entry['metric'] == objective['metric']
                    and entry['replicate'] == str(objective['replicate'])]
        score = None
        if not matching:
            reasons.append('missing_score')
            if entries:
                reasons.append('metric_or_replicate_mismatch')
        elif len(matching) > 1:
            reasons.append('duplicate_score')
        else:
            entry = matching[0]
            if entry['status'] != 'ok':
                reasons.append('failed_score')
            try:
                number = float(entry['value'])
            except ValueError:
                reasons.append('invalid_score')
            else:
                if not math.isfinite(number):
                    reasons.append('nonfinite_score')
                else:
                    score = number
                    if not policy['filters']['score_range'][0] <= number <= policy['filters']['score_range'][1]:
                        reasons.append('score_out_of_range')
                    if entry['status'] == 'ok' and ids[candidate_id] == 1:
                        finite_scores.append(number)
        normalized.append({'candidate_id': candidate_id, 'sequence': sequence, 'score': score,
                           'passed': not reasons, 'qualifies': not reasons and score > objective['threshold'],
                           'reasons': reasons})
    # Exclude every member of a duplicate-sequence group: do not choose a favorable replicate.
    sequences = Counter(row['sequence'] for row in normalized)
    for row in normalized:
        if row['sequence'] and sequences[row['sequence']] > 1:
            row['reasons'].append('duplicate_sequence')
            row['passed'] = row['qualifies'] = False
        exclusions.update(row['reasons'])
    passed = sum(row['passed'] for row in normalized)
    qualifying = sum(row['qualifies'] for row in normalized)
    fingerprint = _fingerprint(config)
    return {'schema_version': 1, 'kind': 'evaluation', 'label': label, 'candidate_count': len(candidates),
            'scored_count': len(finite_scores), 'passed_count': passed, 'qualifying_count': qualifying,
            'goal_reached': qualifying >= objective['minimum_qualifying_candidates'],
            'best_score': max(finite_scores) if finite_scores else None,
            'median_score': statistics.median(finite_scores) if finite_scores else None,
            'parameters': recorded_parameters, 'metric': objective['metric'], 'threshold': objective['threshold'],
            'candidates': normalized, 'exclusions': dict(exclusions),
            'provenance': {'work': str(work), **({'source': manifest['source'], 'manifest': 'manifest.json'} if manifest else {}),
                           'campaign_id': config['campaign_id'],
                           'experiment_id': state['experiment_id'], 'run_id': receipt.get('run_id'),
                           'fingerprint': fingerprint,
                           'sha256': {name: _hash(_contained(work, name)) for name in
                                      ('instructions/campaign.json', 'runner-result.json', 'state.json', 'candidates.csv', 'scores.csv')},
                           'distribution': 'Unique finite status-ok metric/replicate scores, before sequence and range filters'}}


def _public_evidence(name: str) -> bool:
    path = _relative(name)
    if name in {'approval.json', 'artifacts.json', 'candidates.csv', 'scores.csv', 'REPORT.md', 'REPORT.html',
                'decisions.jsonl', 'conversation.md', 'conversation.jsonl', 'state.json', 'runner-result.json',
                'runner-metadata.json', 'instructions/campaign.json'}:
        return True
    return (len(path.parts) == 2 and path.parts[0] == 'evidence' and path.suffix in {'.json', '.csv'}) or (
        len(path.parts) == 3 and path.parts[:2] == ('history', 'observations') and path.suffix == '.json')


def import_baseline(source: Path, destination: Path, policy: dict, template: dict) -> dict:
    """Snapshot only public completion evidence; never write to or traverse native job/session trees."""
    _require(not Path(destination).is_symlink(), 'Baseline destination must not be a symlink')
    source, destination = Path(source).resolve(), Path(destination).resolve()
    _require(source.is_dir(), 'Baseline source is not a directory')
    _require(not destination.is_relative_to(source) and not source.is_relative_to(destination),
             'Baseline snapshot and source must be disjoint')
    _require(not destination.exists() or (destination.is_dir() and not any(destination.iterdir())),
             'Baseline destination must be empty; existing snapshots are immutable')
    evaluate_run(source, policy, label='baseline', expected_config=template)
    config = _json(_contained(source, 'instructions/campaign.json'))
    metadata_path = _contained(source, 'runner-metadata.json')
    source_hashes = {}
    if metadata_path.exists():
        metadata = _json(metadata_path)
        for name, expected in metadata['sha256'].items():
            source_hashes[name] = _hash(_contained(source, name))
            _require(source_hashes[name] == expected, f'Baseline immutable source changed: {name}')
    for asset in ('structure', 'fasta', 'metadata'):
        asset_name = config['target'][asset]
        _relative(asset_name)
        asset_path = _contained(source, 'instructions/' + asset_name)
        _require(_hash(asset_path) == config['target'][asset + '_sha256'], f'Baseline target asset mismatch: {asset}')
    state = _json(_contained(source, 'state.json'))
    required = {'instructions/campaign.json', 'runner-result.json', 'state.json', 'candidates.csv', 'scores.csv',
                'REPORT.md', 'decisions.jsonl', 'artifacts.json', *state['evidence']}
    observation = _json(_contained(source, 'runner-result.json')).get('observation')
    if observation is not None:
        required.add(observation)
    for name in required:
        _require(_public_evidence(name), f'Handoff references nonpublic snapshot evidence: {name}')
        _require(_contained(source, name).is_file(), f'Missing public baseline evidence: {name}')
    for name in ('REPORT.html', 'conversation.md', 'conversation.jsonl', 'runner-metadata.json', 'approval.json'):
        if _contained(source, name).exists():
            required.add(name)
    hashes = {name: _hash(_contained(source, name)) for name in sorted(required)}
    try:
        destination.mkdir(parents=True, exist_ok=True)
        for name in sorted(required):
            original, copied = _contained(source, name), _contained(destination, name)
            copied.parent.mkdir(parents=True, exist_ok=True)
            with original.open('rb') as src, copied.open('xb') as dst:
                while chunk := src.read(1024 * 1024):
                    dst.write(chunk)
            _require(_hash(copied) == hashes[name], f'Baseline source changed during copy: {name}')
        manifest = {'schema_version': 1, 'source': str(source), 'files': hashes, 'source_hashes': source_hashes}
        with (destination / 'manifest.json').open('x', encoding='utf-8') as stream:
            json.dump(manifest, stream, indent=2, allow_nan=False)
            stream.write('\n')
    except OSError as exc:
        raise RunnerError(f'Cannot snapshot baseline: {exc}') from exc
    result = evaluate_run(destination, policy, label='baseline', expected_config=template)
    result['provenance']['source'] = str(source)
    result['provenance']['manifest'] = 'manifest.json'
    return result
