"""Create an editable agent bundle referencing existing native project inputs."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import yaml

from bindocracy.agentic import project as adapter
from bindocracy.agentic.execution import state
from bindocracy.launches.authoring import find_campaign, load_campaign
from bindocracy.launches.models import LaunchConfig, safe_name
from bindocracy.onboarding.project import _read_yaml, load_project
from bindocracy.onboarding.templates import merge
from bindocracy.publication import publish_directory


def _campaign(project, explicit: Path | None) -> Path:
    if explicit is not None:
        return find_campaign(explicit)
    try:
        return find_campaign(Path.cwd())
    except ValueError as error:
        # An existing malformed/symlinked document is not an absent campaign.
        if not str(error).startswith('No campaign.yaml found'):
            raise
    registry = project.project_dir / '.bindocracy/campaigns.json'
    if not registry.exists():
        raise state.RunnerError('No campaign found; pass --campaign PATH to an existing campaign')
    if registry.is_symlink():
        raise state.RunnerError('Campaign registry must not be a symlink')
    roots = json.loads(registry.read_text())
    if (not isinstance(roots, list) or any(not isinstance(root, str) or not Path(root).is_absolute() for root in roots)):
        raise state.RunnerError('Campaign registry must contain a list of absolute campaign paths')
    roots = list(dict.fromkeys(roots))
    if len(roots) != 1:
        raise state.RunnerError('Campaign selection is ambiguous or empty; pass --campaign PATH explicitly')
    return find_campaign(Path(roots[0]))


def _select(root: Path, project, design: str | None, scorer: str | None) -> tuple[Path, Path]:
    campaign, _ = load_campaign(root)

    def supported(path: Path, stage: str) -> bool:
        launch = LaunchConfig.model_validate(_read_yaml(path))
        if stage == 'design':
            return launch.stage == 'design' and launch.tool == 'rfd4_proteina'
        if launch.stage != 'score' or launch.tool != 'scorer':
            return False
        settings = merge(merge(project.tools.get('scorer', {}), campaign.tools.get('scorer', {})), launch.settings)
        return settings.get('model', {}).get('name') == 'esmfold2'

    if design is not None:
        safe_name(design)
        selected_design = root / 'launches' / design / 'config.yaml'
        if not selected_design.is_file() or not supported(selected_design, 'design'):
            raise state.RunnerError('--design must name an existing RFD4 design launch')
    else:
        designs = [path for path in sorted((root / 'launches').glob('*/config.yaml')) if supported(path, 'design')]
        if len(designs) != 1:
            raise state.RunnerError('Select one RFD4 launch with --design NAME; configure missing launches with '
                                    'bindocracy launch-add NAME --tool rfd4_proteina')
        selected_design = designs[0]
    if scorer is not None:
        safe_name(scorer)
        selected_scorer = root / 'launches' / scorer / 'config.yaml'
        if not os.path.lexists(selected_scorer):
            selected_scorer = project.project_dir / 'scorers' / scorer / 'config.yaml'
        if not selected_scorer.is_file() or not supported(selected_scorer, 'score'):
            raise state.RunnerError('--scorer must name an existing ESMFold2 campaign launch or project scorer')
    else:
        scorers = [path for path in sorted((root / 'launches').glob('*/config.yaml')) if supported(path, 'score')]
        if not scorers:
            scorers = [path for path in sorted((project.project_dir / 'scorers').glob('*/config.yaml'))
                       if supported(path, 'score')]
        if len(scorers) != 1:
            raise state.RunnerError('Select one ESMFold2 scorer with --scorer NAME; configure missing scorers with '
                                    'bindocracy add scorer NAME --preset esmfold2-smoke')
        selected_scorer = scorers[0]
    return selected_design, selected_scorer


def _policy(config: dict) -> dict:
    protocol, limits = config['protocol'], config['limits']
    sampling = protocol['sampling']
    count = config['candidate_count']
    rounds = 3
    rules = {
        'binder_length': {'paths': ['/protocol/binder_length'], 'type': 'integer',
                          'min': max(1, protocol['binder_length'] - 10), 'max': protocol['binder_length'] + 10},
        'recycle_strategy': {'paths': ['/protocol/recycle_strategy', '/project_template/tools/rfd4_proteina/runtime/recycle_strategy'],
                             'type': 'string', 'choices': [protocol['recycle_strategy']]},
    }
    for name in ('seed_base', 'jobs', 'designs_per_job', 'batch_size'):
        rule = {'paths': [f'/protocol/sampling/{name}', f'/project_template/tools/rfd4_proteina/sampling/{name}'], 'type': 'integer'}
        if name == 'seed_base':
            rule.update(min=sampling[name], max=min(2147483647 - sampling['jobs'] + 1, sampling[name] + 1000))
        else:
            rule['choices'] = [sampling[name]]
        rules[name] = rule
    from bindocracy.config.models import slurm_walltime_seconds
    hours = (sampling['jobs'] + 1) * slurm_walltime_seconds(limits['gpu_worker_walltime']) / 3600
    return {'schema_version': 2, 'campaign_id': config['campaign_id'], 'experiment_config': 'project.json', 'baseline_work': None,
            'objective': {'metric': 'esmfold2_iptm', 'replicate': 0, 'operator': '>', 'threshold': 0.8,
                          'minimum_qualifying_candidates': 1},
            'filters': {'canonical_sequence': True, 'require_expected_length': True,
                        'deduplicate_sequences': True, 'score_range': [0, 1]},
            'budget': {'max_rounds': rounds, 'candidates_per_round': count, 'max_new_candidates': rounds * count,
                       'max_reserved_gpu_hours': rounds * hours,
                       'max_elapsed_seconds': rounds * limits['agent_deadline_seconds'], 'max_planner_calls': rounds + 1},
            'parameter_rules': rules,
            'round_limits': {key: limits[key] for key in ('gpu_worker_walltime', 'pipeline_deadline_seconds',
                             'stage_deadline_seconds', 'controller_walltime', 'agent_deadline_seconds',
                             'turn_timeout_seconds', 'poll_seconds')}}


def _context(project: Path | None, campaign: Path | None):
    """Resolve ownership without requiring installed tools or selected launches."""
    # An explicit campaign can locate its own project even when invoked outside
    # both trees. Explicit --project is still checked against campaign ownership.
    if project is None and campaign is not None:
        document, _ = load_campaign(campaign)
        project = document.project_config
    if project is None:
        try:
            document, _ = load_campaign(Path.cwd())
        except ValueError as error:
            if not str(error).startswith('No campaign.yaml found'):
                raise
        else:
            project = document.project_config
    settings, project_path = load_project(project, validate_installation=False)
    root = _campaign(settings, campaign)
    document, _ = load_campaign(root)
    if document.project_config.resolve() != project_path.resolve():
        raise state.RunnerError('Selected campaign belongs to another project; use its referenced --project')
    return settings, project_path, root, document


def _destination(root: Path, output: Path | None) -> Path:
    raw_destination = Path(output).expanduser().absolute() if output is not None else root / 'agent'
    if os.path.lexists(raw_destination):
        raise state.RunnerError(f'Agent destination already exists; choose another --output: {raw_destination}')
    destination = raw_destination.parent.resolve() / raw_destination.name
    if not destination.parent.is_dir():
        raise state.RunnerError('The --output parent must be an existing directory')
    return destination


def initialize(project: Path | None = None, campaign: Path | None = None, output: Path | None = None,
               *, workflow: str = 'research-campaign', goal: Path | None = None,
               design: str | None = None, scorer: str | None = None) -> dict:
    """Publish agent-first instructions; initialization never qualifies tools or submits jobs."""
    if workflow == 'adaptive-campaign':
        if goal is not None:
            raise state.RunnerError('--goal is for research campaigns; edit the adaptive GOAL.md after init')
        return _initialize_adaptive(project, campaign, output, design=design, scorer=scorer)
    if workflow != 'research-campaign':
        raise state.RunnerError('Workflow must be research-campaign or adaptive-campaign')
    if design is not None or scorer is not None:
        raise state.RunnerError('--design/--scorer require --workflow adaptive-campaign; '
                                'research agents choose their own tools and launches')
    _, project_path, root, document = _context(project, campaign)
    destination = _destination(root, output)
    templates = Path(__file__).parent / 'templates' / 'research'
    goal_text = (goal.expanduser() if goal is not None else templates / 'GOAL.md').read_text(encoding='utf-8')
    if not goal_text.strip():
        raise state.RunnerError('The goal must be nonempty UTF-8 text')
    roles = {}
    for name in ('lead', 'target', 'methods', 'tools', 'reviewer'):
        roles[name] = {'prompt': f'roles/{name}.md', 'model': None,
                       'documents': ['protocol'],
                       'tools': ['read', 'write', 'edit', 'grep', 'glob', 'web_search'],
                       'turn_timeout_seconds': 900}
    run = {
        'schema_version': 2, 'name': 'agent-' + document.name,
        'workflow': {
            'kind': workflow, 'coordinator': 'lead',
            'max_parallel_roles': 3, 'completion_policy': 'agent',
            'initial_tasks': [
                {'role': 'target', 'task': 'Inspect the campaign target and assigned sources. '
                 'Establish construct/chain provenance, biological assumptions and informative controls.'},
                {'role': 'methods', 'task': 'Review the supplied references and version-specific method '
                 'documentation. Compare plausible approaches and connect evidence to configuration choices. '
                 'Record absent or inaccessible sources explicitly.'},
                {'role': 'tools', 'task': 'Inspect project configuration and local Bindocracy documentation. '
                 'Inventory versions, assets, supported options and unresolved readiness checks. '
                 'Propose managed qualification actions; do not install or execute tools.'},
            ],
        },
        'project': os.path.relpath(project_path, destination),
        'campaign': os.path.relpath(root, destination),
        'goal': 'GOAL.md', 'documents': {'protocol': 'documents/protocol.md'},
        'roles': roles,
        'limits': {'max_elapsed_seconds': 43200, 'max_agent_calls': 30,
                   'max_tokens': 500000, 'tokens_per_call': 16000,
                   'max_gpu_hours': 12.0, 'max_cpu_hours': 48.0, 'max_roles': 8},
        'permissions': {'create_roles': True, 'install_tools': True,
                        'allow_build': False, 'accepted_licenses': []},
        'poll_seconds': 30,
    }
    with tempfile.TemporaryDirectory(prefix='.agent-init-', dir=destination.parent) as temporary:
        staging = Path(temporary)
        for directory in ('roles', 'documents', 'runs'):
            (staging / directory).mkdir(mode=0o700)
        (staging / 'run.yaml').write_text(yaml.safe_dump(run, sort_keys=False))
        (staging / 'GOAL.md').write_text(goal_text, encoding='utf-8')
        for name in [*(f'roles/{role}.md' for role in roles), 'documents/protocol.md']:
            (staging / name).write_bytes((templates / name).read_bytes())
        publish_directory(staging, destination)
    return {'directory': destination, 'config': destination / 'run.yaml', 'project': project_path,
            'workflow': workflow, 'campaign': root / 'campaign.yaml',
            'database': root / 'campaign.duckdb', 'submitted': False,
            'next': f'bindocracy agent run --config {destination / "run.yaml"}'}


def _initialize_adaptive(project: Path | None, campaign: Path | None, output: Path | None,
                         *, design: str | None, scorer: str | None) -> dict:
    settings, project_path, root, _ = _context(project, campaign)
    design_path, scorer_path = _select(root, settings, design, scorer)
    destination = _destination(root, output)
    descriptor = {'schema_version': 1, 'kind': 'bindocracy-project',
                  **{key: os.path.relpath(path, destination) for key, path in {
                      'project': project_path, 'campaign': root / 'campaign.yaml', 'design': design_path,
                      'scorer': scorer_path, 'database': root / 'campaign.duckdb'}.items()}}
    # Validate real references in memory, without freezing their revisions at init.
    config = json.loads(adapter._read_references({
        key: (destination / value).resolve() for key, value in descriptor.items()
        if key not in {'schema_version', 'kind'}
    })['campaign.json'])
    policy = _policy(config)
    run = {'schema_version': 1, 'name': 'agent-' + config['campaign_id'],
           'workflow': {'kind': 'adaptive-campaign', 'bindings': {'planner': 'scientist', 'executor': 'operator'}},
           'goal': 'GOAL.md', 'campaign': 'policy.json', 'documents': {},
           'limits': {'max_agent_calls': policy['budget']['max_planner_calls'] + 2 * policy['budget']['max_rounds'],
                      'max_elapsed_seconds': policy['budget']['max_elapsed_seconds']},
           'roles': {}}
    for name, tools in (('scientist', ['read', 'write', 'grep', 'glob']),
                        ('operator', ['read', 'write', 'edit', 'bash', 'grep', 'glob'])):
        run['roles'][name] = {'prompt': f'roles/{name}.md', 'model': None, 'tools': tools,
                              'documents': [], 'turn_timeout_seconds': config['limits']['turn_timeout_seconds']}
    with tempfile.TemporaryDirectory(prefix='.agent-init-', dir=destination.parent) as temporary:
        staging = Path(temporary)
        for directory in ('roles', 'documents', 'runs'):
            (staging / directory).mkdir(mode=0o700)
        (staging / 'run.yaml').write_text(yaml.safe_dump(run, sort_keys=False))
        for name, value in (('policy.json', policy), ('project.json', descriptor)):
            (staging / name).write_text(state.json_text(value))
        for name in ('GOAL.md', 'roles/scientist.md', 'roles/operator.md'):
            (staging / name).write_bytes((adapter.TEMPLATES / name).read_bytes())
        publish_directory(staging, destination)
    return {'directory': destination, 'config': destination / 'run.yaml', 'project': project_path,
            'campaign': root / 'campaign.yaml', 'database': root / 'campaign.duckdb',
            'submitted': False, 'next': f'bindocracy agent run --config {destination / "run.yaml"}'}
