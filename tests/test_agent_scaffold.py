"""Offline project references, immutable science snapshots and native DB publication."""
import hashlib
import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import duckdb
import pytest
import yaml

from bindocracy.agentic import project, scaffold
from bindocracy.agentic.execution import state as store
from bindocracy.agentic.execution import supervisor
from bindocracy.agentic.execution.state import RunnerError

adaptive_scaffold = partial(scaffold.initialize, workflow='adaptive-campaign')


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(value, sort_keys=False))


@pytest.fixture
def native_project(tmp_path):
    root = tmp_path / 'native'
    root.mkdir()
    cluster = {'executor': 'slurm', 'account': 'lab', 'default_partition': 'gpu'}
    resources = {'gpus': 1, 'cpus': 2, 'memory_gb': 16, 'walltime': '00:10:00'}
    site = {'controller': {'account': 'lab', 'partition': 'cpu', 'cpus': 1,
                           'memory_gb': 2, 'walltime': '01:00:00', 'gpus': 0},
            'max_workers': 2, 'max_total_gpus': 2}
    runtime = {'container': str(root / 'rfd4.sif'), 'checkpoint_dir': str(root / 'checkpoint'),
               'checkpoint_revision': 'reviewed-revision', 'recycle_strategy': 'thinking_low',
               'compile_lengths': [256], 'torch_deterministic': True}
    scorer_runtime = {'container': str(root / 'scorer.sif'), 'weights': str(root / 'weights'),
                      'exec_wrapper': str(root / 'exec.sh'), 'scratch': '/tmp/scorer'}
    document = {'schema_version': 1, 'project_dir': str(root), 'images_dir': str(root / 'images'),
                'cluster': cluster, 'site': site, 'resources': resources,
                'tools': {'rfd4_proteina': {'runtime': runtime,
                          'sampling': {'jobs': 1, 'designs_per_job': 2, 'batch_size': 1, 'seed_base': 17}},
                          'scorer': {'runtime': scorer_runtime}}}
    save(root / 'bindocracy.yaml', document)
    (root / 'target.fasta').write_text('>target\nACDEFGHIKLMNPQRSTVWY\n')
    (root / 'target.cif').write_text('data_target\n# frozen user structure\n')
    campaign = root / 'campaign'
    save(campaign / 'campaign.yaml', {'schema_version': 1, 'name': 'campaign',
        'project_config': str(root / 'bindocracy.yaml'), 'cluster': cluster, 'site': site,
        'resources': resources, 'tools': {'rfd4_proteina': {'sampling': {'seed_base': 23}}},
        'target': {'name': 'target', 'sequence_fasta': str(root / 'target.fasta'),
                   'structure_cif': str(root / 'target.cif'), 'chain_id': 'A', 'hotspots': ['A3']}})
    save(campaign / 'launches/design/config.yaml', {'schema_version': 1, 'tool': 'rfd4_proteina',
        'stage': 'design', 'binder_length': 80, 'cluster': cluster, 'resources': resources,
        'settings': {'sampling': {'seed_base': 29}, 'runtime': {'recycle_strategy': 'thinking_high'}}})
    save(root / 'scorers/selected/config.yaml', {'schema_version': 1, 'tool': 'scorer', 'stage': 'score',
        'cluster': cluster, 'resources': {**resources, 'memory_gb': 32},
        'settings': {'model': {'name': 'esmfold2', 'recycling_steps': 7, 'sampling_steps': 31,
                               'num_samples': 1, 'seed': 53, 'use_target_msa': False},
                     'readers': {'complex': True}, 'save_structures': False}})
    (root / '.bindocracy').mkdir()
    (root / '.bindocracy/campaigns.json').write_text(json.dumps([str(campaign)]))
    return root, campaign


@pytest.fixture
def native_runtime(native_project):
    root, campaign = native_project
    # Filesystem fixtures only: no executable container or model weights.
    (root / 'scorer.sif').write_bytes(b'fixture')
    (root / 'exec.sh').write_text('# fixture, never executed\n')
    (root / 'weights').mkdir()
    source = root / 'source'
    (source / 'mosaic').mkdir(parents=True)
    (source / 'mosaic/__init__.py').write_text('# source fingerprint fixture\n')
    document = yaml.safe_load((root / 'bindocracy.yaml').read_text())
    document['tools']['scorer']['runtime']['dev_source'] = str(source)
    save(root / 'bindocracy.yaml', document)
    return root, campaign


@pytest.fixture
def round_workspace(native_runtime, tmp_path):
    root, campaign = native_runtime
    bundle = adaptive_scaffold(project=root, campaign=campaign)
    sources = project.read_sources(bundle['directory'] / 'project.json')
    work = tmp_path / 'round'
    work.mkdir()
    metadata = store.initialize(work, None, sources)
    return work, metadata, root


def preflight_round_scoring(local, design_set):
    from bindocracy.config.models import GeneralConfig
    from bindocracy.launches.authoring import load_campaign, load_launch
    from bindocracy.tools.scorer.config import ScorerConfig
    from bindocracy.tools.scorer.preflight import preflight_scorer

    campaign, _ = load_campaign(local)
    launch = load_launch(local, 'agent-screen-prediction')
    general = GeneralConfig(schema_version=1, campaign={'name': campaign.name},
                            target=campaign.target, cluster=launch.cluster)
    model = ScorerConfig.model_validate({
        **launch.settings, 'schema_version': 1, 'name': 'scoring', 'tool': 'scorer',
        'resources': launch.resources.model_dump(mode='json'), 'design_set': str(design_set),
    })
    return preflight_scorer(general, model)


def tree_bytes(root):
    return {str(path.relative_to(root)): path.read_bytes() for path in root.rglob('*') if path.is_file()}


def test_init_discovers_campaign_and_never_mutates_science(native_project, monkeypatch):
    root, campaign = native_project
    monkeypatch.chdir(campaign)
    before = tree_bytes(root)
    result = adaptive_scaffold()
    destination = campaign / 'agent'
    assert result['config'] == destination / 'run.yaml'
    assert all((root / path).read_bytes() == content for path, content in before.items())
    assert not (campaign / 'campaign.duckdb').exists()
    assert list((destination / 'runs').iterdir()) == []
    assert list((destination / 'documents').iterdir()) == []
    policy = json.loads((destination / 'policy.json').read_text())
    assert policy['baseline_work'] is None
    assert policy['objective']['threshold'] == 0.8
    assert policy['parameter_rules']['seed_base']['min'] == 29
    assert policy['parameter_rules']['recycle_strategy']['choices'] == ['thinking_high']
    from bindocracy.agentic.bundle.bundle import load
    from bindocracy.agentic.campaign.policy import load_policy
    bundle = load(destination / 'run.yaml')
    assert bundle.runtime['bindings'] == {'planner': 'scientist', 'executor': 'operator'}
    assert load_policy(destination / 'policy.json')['baseline_work'] is None


def test_reference_snapshot_preserves_edited_native_science(native_project, monkeypatch):
    root, campaign = native_project
    monkeypatch.chdir(root)
    result = adaptive_scaffold()
    scorer = root / 'scorers/selected/config.yaml'
    edited = yaml.safe_load(scorer.read_text())
    edited['settings']['model']['recycling_steps'] = 9
    save(scorer, edited)
    before = tree_bytes(root)
    sources = project.read_sources(result['directory'] / 'project.json')
    config = json.loads(sources['campaign.json'])
    assert tree_bytes(root) == before
    assert config['protocol']['scoring_model']['recycling_steps'] == 9
    assert config['protocol']['scoring_model']['sampling_steps'] == 31
    assert config['protocol']['scoring_model']['seed'] == 53
    assert config['protocol']['save_structures'] is False
    assert config['protocol']['sampling']['seed_base'] == 29
    assert config['protocol']['compile_lengths'] == [256]
    assert config['project_template']['tools']['rfd4_proteina']['runtime']['torch_deterministic'] is True
    assert config['project_context']['effective_scorer']['resources']['memory_gb'] == 32
    assert sources['assets/original-scorer.yaml'] == scorer.read_bytes()
    edited['settings']['model']['seed'] = 99
    save(scorer, edited)
    assert json.loads(sources['campaign.json'])['protocol']['scoring_model']['seed'] == 53


def test_generation_edits_do_not_change_target_identity(native_project):
    root, campaign = native_project
    result = adaptive_scaffold(project=root, campaign=campaign)
    before = json.loads(project.read_sources(result['directory'] / 'project.json')['campaign.json'])
    path = campaign / 'launches/design/config.yaml'
    document = yaml.safe_load(path.read_text())
    document['settings']['sampling']['seed_base'] = 101
    document['binder_length'] = 88
    save(path, document)
    after = json.loads(project.read_sources(result['directory'] / 'project.json')['campaign.json'])
    from bindocracy.agentic.campaign.policy import _fingerprint
    assert after['target'] == before['target']
    assert _fingerprint(after) == _fingerprint(before)
    assert after['protocol']['binder_length'] == 88
    assert after['protocol']['sampling']['seed_base'] == 101
    assert after['project_context']['provenance']['design'] != before['project_context']['provenance']['design']


@pytest.mark.parametrize('kind', ['directory', 'file', 'symlink'])
def test_init_never_overwrites_existing_destination(native_project, tmp_path, kind):
    root, campaign = native_project
    destination = tmp_path / 'occupied'
    if kind == 'directory':
        destination.mkdir()
    elif kind == 'file':
        destination.write_text('user content')
    else:
        destination.symlink_to(tmp_path / 'missing')
    before = tree_bytes(root)
    with pytest.raises(RunnerError, match='already exists'):
        adaptive_scaffold(project=root, campaign=campaign, output=destination)
    assert tree_bytes(root) == before
    assert destination.is_symlink() if kind == 'symlink' else destination.exists()


def test_ambiguous_registry_requires_explicit_campaign(native_project, monkeypatch):
    root, campaign = native_project
    monkeypatch.chdir(root)
    (root / '.bindocracy/campaigns.json').write_text(json.dumps([str(campaign), str(root / 'other')]))
    with pytest.raises(RunnerError, match='--campaign'):
        adaptive_scaffold()
    assert not (campaign / 'agent').exists()


@pytest.mark.parametrize('field,value', [('spec', {'contents': {'target': {'custom': True}}}),
                                        ('objective', {'script': '/custom.py'}),
                                        ('driver', {'script': '/custom.py'})])
def test_custom_science_is_rejected_not_discarded(native_project, tmp_path, field, value):
    root, campaign = native_project
    path = campaign / 'launches/design/config.yaml' if field == 'spec' else root / 'scorers/selected/config.yaml'
    document = yaml.safe_load(path.read_text())
    document['settings'][field] = value
    save(path, document)
    destination = tmp_path / 'agent'
    with pytest.raises(RunnerError, match='unsupported custom science'):
        adaptive_scaffold(project=root, campaign=campaign, output=destination)
    assert not destination.exists()
    assert not list(tmp_path.glob('.agent-init-*'))


def test_unique_supported_launches_ignore_other_models(native_project):
    root, campaign = native_project
    other_design = yaml.safe_load((campaign / 'launches/design/config.yaml').read_text())
    other_design['tool'] = 'boltzgen'
    save(campaign / 'launches/unrelated/config.yaml', other_design)
    other_scorer = yaml.safe_load((root / 'scorers/selected/config.yaml').read_text())
    other_scorer['settings']['model']['name'] = 'boltz2'
    save(campaign / 'launches/boltz/config.yaml', other_scorer)
    save(root / 'scorers/boltz/config.yaml', other_scorer)
    before = tree_bytes(root)
    result = adaptive_scaffold(project=root, campaign=campaign)
    descriptor = json.loads((result['directory'] / 'project.json').read_text())
    assert Path(descriptor['design']).parts[-2] == 'design'
    assert Path(descriptor['scorer']).parts[-2] == 'selected'
    assert all((root / name).read_bytes() == content for name, content in before.items())


def test_explicit_supported_names_resolve_ambiguity(native_project, tmp_path):
    root, campaign = native_project
    alternative = yaml.safe_load((campaign / 'launches/design/config.yaml').read_text())
    alternative['settings']['sampling']['seed_base'] = 61
    save(campaign / 'launches/alternative/config.yaml', alternative)
    second = yaml.safe_load((root / 'scorers/selected/config.yaml').read_text())
    second['settings']['model']['seed'] = 71
    save(root / 'scorers/second/config.yaml', second)
    before = tree_bytes(root)
    with pytest.raises(RunnerError, match='--design'):
        adaptive_scaffold(project=root, campaign=campaign)
    with pytest.raises(RunnerError, match='--scorer'):
        adaptive_scaffold(project=root, campaign=campaign, design='alternative')
    result = adaptive_scaffold(project=root, campaign=campaign, design='alternative', scorer='second',
                                 output=tmp_path / 'selected-agent')
    config = json.loads(project.read_sources(result['directory'] / 'project.json')['campaign.json'])
    assert config['protocol']['sampling']['seed_base'] == 61
    assert config['protocol']['scoring_model']['seed'] == 71
    assert tree_bytes(root) == before
    with pytest.raises(ValueError, match='Names'):
        adaptive_scaffold(project=root, campaign=campaign, design='../escape')


def test_source_failure_leaves_no_partial_bundle(native_project, tmp_path):
    root, campaign = native_project
    (root / 'target.fasta').unlink()
    with pytest.raises(RunnerError, match='regular source'):
        adaptive_scaffold(project=root, campaign=campaign, output=tmp_path / 'agent')
    assert not (tmp_path / 'agent').exists()


def test_round_materialization_preserves_protocol_and_proposal(native_runtime, tmp_path, write_design_set):
    root, campaign = native_runtime
    result = adaptive_scaffold(project=root, campaign=campaign)
    sources = project.read_sources(result['directory'] / 'project.json')
    config = json.loads(sources['campaign.json'])
    config['protocol']['binder_length'] = 84
    config['protocol']['sampling']['seed_base'] = 41
    config['project_template']['tools']['rfd4_proteina']['sampling']['seed_base'] = 41
    sources['campaign.json'] = json.dumps(config).encode()
    work = tmp_path / 'round'
    for name, content in sources.items():
        path = work / 'instructions' / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    before = tree_bytes(root)
    materialized = project.materialize_round(work)
    local = Path(materialized['campaign'])
    from bindocracy.launches.authoring import load_launch
    design = load_launch(local, 'rfd4_proteina')
    scoring = load_launch(local, 'agent-screen-prediction')
    assert design.binder_length == 84 and design.settings['sampling']['seed_base'] == 41
    assert design.settings['runtime']['compile_lengths'] == [256]
    assert scoring.settings['model']['recycling_steps'] == 7
    assert scoring.settings['save_structures'] is False
    assert scoring.resources.memory_gb == 32
    assert tree_bytes(root) == before
    pipeline = yaml.safe_load(Path(materialized['pipeline']).read_text())
    assert [stage['launch'] for stage in pipeline['stages']] == [
        'rfd4_proteina', 'agent-screen-prediction', 'agent-screen-ranking']
    assert pipeline['stages'][2]['metric_inputs']['confidence']['metric'] == 'esmfold2_iptm'
    assert Path(scoring.settings['runtime']['scratch']) == work / 'scratch/mosaic'
    assert (work / 'scratch').stat().st_mode & 0o777 == 0o700
    preflight = preflight_round_scoring(local, write_design_set(['ACDEFGHIK', 'LMNPQRSTV']))
    assert preflight.n_designs == 2
    assert preflight.dev_source_sha256 is not None


@pytest.mark.parametrize('existing', ['fresh', 'missing-scratch', 'existing-scratch'])
def test_execution_prepares_scratch_before_agent_and_preserves_existing_round(
    round_workspace, write_design_set, monkeypatch, existing,
):
    work, metadata, root = round_workspace
    config = store.load_json(work / 'instructions/campaign.json')
    local = work / 'project' / config['campaign_id']
    resume = existing != 'fresh'
    if resume:
        project.materialize_round(work)
        # An existing plan and generated candidates must survive recovery untouched.
        (local / 'approved-plan.json').write_text('{"digest": "fixture-plan"}\n')
        (local / 'generated.cif').write_text('data_generated_fixture\n')
        store.atomic_json(work / 'state.json', {'status': 'blocked', 'reason': 'scratch missing'})
        if existing == 'missing-scratch':
            (work / 'scratch').rmdir()
        else:
            (work / 'scratch/mosaic').mkdir()
            (work / 'scratch/mosaic/cache').write_bytes(b'keep')
    original = tree_bytes(root)
    frozen = tree_bytes(work / 'instructions')
    authored = tree_bytes(work / 'project') if resume else None
    metadata_bytes = (work / 'runner-metadata.json').read_bytes()
    design_set = write_design_set(['ACDEFGHIK', 'LMNPQRSTV'])
    checked = []

    def activation(area, *_args):
        # The boundary replaces OMP only; authoring and scorer preflight are real.
        assert (area / 'scratch').is_dir()
        if not resume:
            project.materialize_round(area)
        preflight = preflight_round_scoring(local, design_set)
        checked.append(preflight.n_designs)
        return {'status': 'blocked', 'reason': 'CPU-only preflight complete'}

    monkeypatch.setattr(supervisor, 'activate', activation)
    assert supervisor.run_loop(work, metadata, resume, -1) == 1
    assert checked == [2]
    assert store.load_json(work / 'runner-result.json')['reason'] == 'CPU-only preflight complete'
    assert tree_bytes(root) == original
    assert tree_bytes(work / 'instructions') == frozen
    assert (work / 'runner-metadata.json').read_bytes() == metadata_bytes
    if resume:
        assert tree_bytes(work / 'project') == authored
    if existing == 'existing-scratch':
        assert (work / 'scratch/mosaic/cache').read_bytes() == b'keep'


@pytest.mark.parametrize('missing,fragment', [
    ('scorer.sif', 'scorer container not found'),
    ('weights', 'scorer weights not found'),
    ('exec.sh', 'scorer exec_wrapper not found'),
    ('source/mosaic', 'dev_source has no mosaic/ subdirectory'),
])
def test_execution_rejects_missing_scorer_assets_before_agent(
    round_workspace, monkeypatch, missing, fragment,
):
    work, metadata, root = round_workspace
    path = root / missing
    path.rename(path.with_name(path.name + '.unavailable'))

    def forbidden(*_args, **_kwargs):
        pytest.fail('Missing scorer assets must fail before OMP or scheduler access')

    monkeypatch.setattr(supervisor, 'activate', forbidden)
    monkeypatch.setattr(supervisor.monitor, 'observe', forbidden)
    assert supervisor.run_loop(work, metadata, False, -1) == 1
    result = store.load_json(work / 'runner-result.json')
    assert result['status'] == 'resumable'
    assert fragment in result['reason']
    assert not (work / 'project').exists()


@pytest.mark.parametrize('conflict', ['file', 'escaping-symlink'])
def test_execution_refuses_unsafe_scratch_without_activation(round_workspace, monkeypatch, conflict):
    work, metadata, root = round_workspace
    if conflict == 'file':
        (work / 'scratch').write_bytes(b'preserve')
    else:
        (work / 'scratch').symlink_to(root, target_is_directory=True)

    def forbidden(*_args, **_kwargs):
        pytest.fail('Invalid owned scratch must stop before OMP or scheduler access')

    monkeypatch.setattr(supervisor, 'activate', forbidden)
    monkeypatch.setattr(supervisor.monitor, 'observe', forbidden)
    assert supervisor.run_loop(work, metadata, False, -1) == 1
    result = store.load_json(work / 'runner-result.json')
    assert result['status'] == 'resumable'
    assert not (work / 'project').exists()
    if conflict == 'file':
        assert (work / 'scratch').read_bytes() == b'preserve'
        assert 'File exists' in result['reason']
    else:
        assert 'Path escapes workspace' in result['reason']
        assert not (root / 'mosaic').exists()


def test_publication_namespaces_native_runs_and_retries_idempotently(tmp_path, monkeypatch):
    """Mock completion boundary only; publication and DuckDB ingestion are real."""
    from bindocracy.runs.inputs import TargetDigest
    from bindocracy.runs.staging import write_collected
    from bindocracy.runs.ingest import ingest_collected
    from bindocracy.store.records import CollectedRun, ConfigRecord, RunRecord
    original = tmp_path / 'original'
    original.mkdir()
    database = original / 'campaign.duckdb'
    target = TargetDigest.of('target', 'ACDE')
    config_record = ConfigRecord(general_name='campaign', general_schema_version=1,
        general_config_json={'target': {'name': 'target'}}, model_name='rfd4_proteina',
        tool='rfd4_proteina', model_schema_version=1, model_config_json={'seed': 42})
    native = CollectedRun(run=RunRecord(name='r0001', tool='rfd4_proteina', kind='generate',
                                       model_config_id=config_record.model_config_id, status='succeeded'))
    ingest_collected(database, native, config=config_record,
                     target=(target.name, target.sequence_sha256))
    manifests = {}
    monkeypatch.setattr('bindocracy.runs.manifest.RunManifest.read', lambda path: manifests[str(path)])
    monkeypatch.setattr('bindocracy.agentic.execution.monitor._identity',
                        lambda work, status: ('screen', 'sha256:approved', work / 'project/campaign', ['design']))
    monkeypatch.setattr('bindocracy.launches.execution.completed_run',
                        lambda root, run_id: {'result_directory': str(root / 'results/r0001')})
    receipts = []
    for index in range(2):
        work = tmp_path / f'round-{index}'
        result = work / 'project/campaign/results/r0001'
        result.mkdir(parents=True)
        run_id = str(uuid4())
        collected = CollectedRun(run=RunRecord(run_id=run_id, name='r0001', tool='rfd4_proteina', kind='generate',
                    model_config_id=config_record.model_config_id, status='succeeded', output_uri=str(result)))
        write_collected(collected, result / 'collected.json')
        manifests[str(result / 'run.json')] = SimpleNamespace(run_id=run_id, name='r0001',
            parent_run_id=None, target=target, config=config_record)
        config = {'target': {'name': 'target', 'fasta': 'assets/target.fasta'},
                  'project_context': {'schema_version': 1, 'kind': 'bindocracy-project',
                                     'database': str(database), 'campaign': str(original / 'campaign.yaml'), 'provenance': {}}}
        (work / 'instructions/assets').mkdir(parents=True)
        (work / 'instructions/assets/target.fasta').write_text('>target\nACDE\n')
        (work / 'instructions/campaign.json').write_text(json.dumps(config))
        (work / 'state.json').write_text(json.dumps({'status': 'completed'}))
        (work / 'runner-result.json').write_text('{}')
        (work / 'candidates.csv').write_text('candidate_id,sequence\n')
        (work / 'scores.csv').write_text('candidate_id,value\n')
        (work / 'evaluation.json').write_text(json.dumps({'kind': 'evaluation', 'provenance': {'sha256': {
            name: hashlib.sha256((work / name).read_bytes()).hexdigest() for name in (
                'instructions/campaign.json', 'runner-result.json', 'state.json', 'candidates.csv', 'scores.csv')}}}))
        (work / 'approval.json').write_text(json.dumps({'plan': 'project/campaign/plan.json'}))
        plan_dir = work / 'project/campaign'
        (plan_dir / 'plan.json').write_text(json.dumps({'plan_dir': str(plan_dir)}))
        (plan_dir / 'control').mkdir()
        (plan_dir / 'control/journal.json').write_text(json.dumps({'digest': 'sha256:approved',
                  'stages': {'design': {'state': 'COMPLETED', 'run_id': 'r0001'}}}))
        receipt = project.publish_results(work, config)
        assert project.publish_results(work, config) == receipt
        assert receipt['bundles'][0]['original_name'] == 'r0001'
        assert receipt['bundles'][0]['published_name'] == 'agent-' + run_id
        receipts.append(receipt)
        original_export = (work / 'scores.csv').read_bytes()
        (work / 'scores.csv').write_text('candidate_id,value\nforged,0.99\n')
        with pytest.raises(RunnerError, match='artifact changed'):
            project.publish_results(work, config)
        (work / 'scores.csv').write_bytes(original_export)
        # Frozen source digests protect even metadata-only changes on retry.
        changed = collected.model_copy(update={'run': collected.run.model_copy(update={'error': {'changed': True}})})
        write_collected(changed, result / 'collected.json')
        with pytest.raises(RunnerError, match='receipt differs'):
            project.publish_results(work, config)
    with duckdb.connect(str(database), read_only=True) as connection:
        assert connection.execute('SELECT count(*) FROM runs').fetchone() == (3,)
        # This is the exact native completed_run identity lookup. Aggregation
        # must not make an original r0001 suddenly match three different UUIDs.
        assert connection.execute('SELECT run_id FROM runs WHERE run_id = ? OR name = ?',
                                  [native.run.run_id, 'r0001']).fetchall() == [(native.run.run_id,)]
        assert set(connection.execute("SELECT name FROM runs WHERE name LIKE 'agent-%'").fetchall()) == {
            (receipt['bundles'][0]['published_name'],) for receipt in receipts}
    assert project.publish_results(tmp_path / 'unused', {}) is None
