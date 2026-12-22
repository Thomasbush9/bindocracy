"""Reference-backed, offline science snapshots and explicit result publication."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile

import yaml

from bindocracy.agentic.execution import state
from bindocracy.launches.authoring import effective_target, load_campaign
from bindocracy.launches.models import LaunchConfig
from bindocracy.onboarding.project import _model_paths, _read_yaml, load_project
from bindocracy.onboarding.templates import merge
from bindocracy.publication import publish_directory
from bindocracy.tools import plugin_for

TEMPLATES = Path(__file__).parent / 'templates' / 'project'
DESCRIPTOR_KEYS = {'schema_version', 'kind', 'project', 'campaign', 'design', 'scorer', 'database'}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise state.RunnerError(message)


def _bytes(path: Path) -> bytes:
    _require(path.is_file() and not path.is_symlink(), f'Expected a regular source file: {path}')
    content = path.read_bytes()
    _require(bool(content.strip()), f'Empty source file: {path}')
    return content


def _json(value) -> bytes:
    return state.json_text(value).encode('utf-8')


def _hash(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _descriptor(path: Path) -> dict[str, Path]:
    value = json.loads(_bytes(path))
    _require(isinstance(value, dict) and set(value) == DESCRIPTOR_KEYS
             and value['schema_version'] == 1 and value['kind'] == 'bindocracy-project',
             'Unsupported project descriptor; expected schema 1 bindocracy-project references')
    result = {}
    for key in DESCRIPTOR_KEYS - {'schema_version', 'kind'}:
        name = value[key]
        _require(isinstance(name, str) and bool(name.strip()) and '\x00' not in name,
                 f'project.json {key} must be a local path')
        raw = path.parent / Path(name).expanduser()
        _require(not raw.is_symlink(), f'Project references cannot be symlinks: {raw}')
        result[key] = raw.resolve()
    return result


def _launch(path: Path, campaign, project) -> LaunchConfig:
    raw = _read_yaml(path)
    launch = LaunchConfig.model_validate(raw)
    settings = deepcopy(launch.settings)
    _model_paths(plugin_for(launch.tool).config_type, settings, path.parent)
    settings = merge(merge(project.tools.get(launch.tool, {}), campaign.tools.get(launch.tool, {})), settings)
    # Unlike native authoring_settings, do not silently discard custom native
    # geometry, candidate selectors, or protocol fields outside this profile.
    rejected = set(settings) & {'spec', 'design_set', 'database', 'objective', 'functions', 'driver'}
    _require(not rejected, f'{path}: unsupported custom science fields {sorted(rejected)}; '
             'use the native launch workflow for custom specs, objectives, drivers or candidate selections')
    for key in ('name', 'tool', 'resources', 'schema_version'):
        settings.pop(key, None)
    return launch.model_copy(update={'settings': settings})


def read_sources(descriptor_path: Path) -> dict[str, bytes]:
    """Resolve native precedence in memory; never author files or probe executables."""
    return _read_references(_descriptor(Path(descriptor_path).absolute()))


def _read_references(refs: dict[str, Path]) -> dict[str, bytes]:
    from bindocracy.tools.rfd4_proteina.config import RFD4ProteinaConfig
    from bindocracy.tools.scorer.config import ScorerConfig
    originals = {key: _bytes(refs[key]) for key in ('project', 'campaign', 'design', 'scorer')}
    project, project_path = load_project(refs['project'], validate_installation=False)
    campaign, root = load_campaign(refs['campaign'])
    _require(refs['campaign'] == root / 'campaign.yaml', 'Campaign reference must name campaign.yaml')
    _require(campaign.project_config.resolve() == project_path.resolve(),
             'Campaign belongs to another project; select its referenced --project')
    _require(refs['database'] == root / 'campaign.duckdb', 'Database must be the original campaign/campaign.duckdb')
    _require(not refs['database'].exists() or refs['database'].is_file(), 'Campaign database must be a regular file')
    design, scorer = (_launch(refs[key], campaign, project) for key in ('design', 'scorer'))
    _require(design.tool == 'rfd4_proteina' and design.stage == 'design', 'Select an RFD4 design launch')
    _require(scorer.tool == 'scorer' and scorer.stage == 'score', 'Select an ESMFold2 scorer launch')
    for label, launch in (('design', design), ('scorer', scorer)):
        _require(launch.resources.gpus == 1, f'{label}: only single-GPU workers are supported')
    _require(campaign.site.max_workers >= 1 and campaign.site.max_total_gpus >= 1,
             'Campaign must admit one GPU worker')
    target = effective_target(campaign, design)
    _require(scorer.hotspots is None or scorer.hotspots == target.hotspots,
             'Scorer hotspot overrides cannot differ from the selected design target')
    _require(target.structure_cif is not None, 'RFD4 requires the campaign target structure_cif')
    generator = RFD4ProteinaConfig.model_validate({
        'schema_version': 1, 'name': 'agent-design', 'tool': 'rfd4_proteina',
        **design.settings, 'resources': design.resources.model_dump(mode='json'),
        'spec': {'template': 'generated-at-execution.yaml'},
    })
    scoring = ScorerConfig.model_validate({
        'schema_version': 1, 'name': 'agent-scoring', 'tool': 'scorer',
        **scorer.settings, 'resources': scorer.resources.model_dump(mode='json'),
        'design_set': 'assigned-at-execution.json',
    })
    _require(scoring.model.name == 'esmfold2' and scoring.model.num_samples == 1,
             'Only full ESMFold2 with one sample (replicate zero) is supported')
    _require(scoring.readers.complex and not any((scoring.readers.monomer, scoring.readers.epitope,
                                                scoring.readers.inverse_folding)),
             'Only ESMFold2 complex scoring is supported; additional readers are not silently ignored')
    _require(scoring.sharding.jobs == 1, 'This profile requires one scoring shard')
    _require(not scoring.model.use_target_msa, 'Target-MSA scoring is not supported by this offline agent profile')
    _require(not scoring.allow_deprecated, 'Deprecated scorer overrides are not supported')
    sampling = generator.sampling.model_dump(mode='json')
    runtime = generator.runtime.model_dump(mode='json')
    count = sampling['jobs'] * sampling['designs_per_job']
    _require(sampling['designs_per_job'] % sampling['batch_size'] == 0,
             'RFD4 batch_size must divide designs_per_job exactly')
    seconds = max(design.resources.walltime_seconds, scorer.resources.walltime_seconds)
    _require(0 < seconds <= 12 * 3600, 'Agent worker walltime must be positive and at most 12 hours; edit the selected launches')
    _require(sampling['jobs'] <= 8 and count <= 1000,
             'Agent profile admits at most eight serial generation jobs and 1000 candidates per round')
    walltime = f'{seconds // 3600:02}:{seconds % 3600 // 60:02}:{seconds % 60:02}'
    stage_seconds = max(600, sampling['jobs'] * seconds + 300)
    pipeline_seconds = 2 * stage_seconds + 600
    controller_seconds = pipeline_seconds + 300
    controller_walltime = f'{controller_seconds // 3600:02}:{controller_seconds % 3600 // 60:02}:{controller_seconds % 60:02}'
    limits = {'total_gpus': 1, 'max_workers': 1, 'gpu_worker_walltime': walltime,
              'pipeline_deadline_seconds': pipeline_seconds, 'stage_deadline_seconds': stage_seconds,
              'controller_walltime': controller_walltime, 'agent_deadline_seconds': controller_seconds + 600,
              'turn_timeout_seconds': 300, 'poll_seconds': 30, 'scientific_retries': 0,
              'allow_downloads': False, 'allow_installation': False, 'allow_shared_asset_modification': False,
              'generation_memory_gb': design.resources.memory_gb, 'scoring_memory_gb': scorer.resources.memory_gb,
              'worker_cpus': design.resources.cpus, 'gpu_partition': design.cluster.default_partition}
    sources = {f'assets/original-{key}.yaml': content for key, content in originals.items()}
    provenance = {key: {'path': str(refs[key]), 'sha256': _hash(content),
                        'snapshot': f'assets/original-{key}.yaml'} for key, content in originals.items()}
    target_data = {'name': target.name, 'chain': target.chain_id, 'hotspots': list(target.hotspots),
                   'structure_kind': 'User-provided campaign structure; experimental status is not inferred'}
    for label, source in (('structure', target.structure_cif), ('fasta', target.sequence_fasta)):
        name = f'assets/target{source.suffix}' if label == 'structure' else 'assets/target.fasta'
        content = _bytes(source)
        sources[name] = content
        target_data.update({label: name, label + '_sha256': _hash(content)})
    metadata = _json({'schema_version': 1, 'kind': 'project-target-provenance',
                      'target': target.model_dump(mode='json'),
                      'campaign': str(refs['campaign']),
                      'structure_sha256': target_data['structure_sha256'],
                      'fasta_sha256': target_data['fasta_sha256']})
    sources['assets/target-metadata.json'] = metadata
    target_data.update(metadata='assets/target-metadata.json', metadata_sha256=_hash(metadata))
    generator_settings = {'sampling': sampling, 'runtime': runtime}
    scorer_settings = scoring.model_dump(mode='json', exclude={'schema_version', 'name', 'tool', 'resources', 'design_set', 'driver', 'objective'})
    site = campaign.site.model_dump(mode='json')
    site.update(max_workers=1, max_total_gpus=1)
    site['controller']['walltime'] = controller_walltime
    project_template = project.model_dump(mode='json')
    project_template.update(site=site, resources=design.resources.model_dump(mode='json'),
                            cluster=design.cluster.model_dump(mode='json'),
                            tools={'rfd4_proteina': generator_settings, 'scorer': scorer_settings})
    # Complete effective launch documents are frozen alongside their original
    # bytes; proposals only overlay the six explicitly supported parameters.
    effective_design = design.model_dump(mode='json')
    effective_design['settings'] = generator_settings
    effective_scorer = scorer.model_dump(mode='json')
    effective_scorer['settings'] = scorer_settings
    context = {'schema_version': 1, 'kind': 'bindocracy-project', 'database': str(refs['database']),
               'campaign': str(refs['campaign']), 'project': str(refs['project']), 'provenance': provenance,
               'effective_campaign': campaign.model_dump(mode='json'),
               'effective_design': effective_design, 'effective_scorer': effective_scorer}
    config = {'schema_version': 1, 'campaign_id': campaign.name, 'pipeline_name': 'agent-screen',
              'candidate_count': count, 'target': target_data, 'limits': limits, 'required_weight_snapshots': {},
              'project_template': project_template, 'project_context': context,
              'protocol': {'generator': 'rfd4_proteina', 'binder_length': design.binder_length,
                           'sampling': sampling, 'recycle_strategy': runtime['recycle_strategy'],
                           'compile_lengths': runtime['compile_lengths'], 'scoring_model': scorer_settings['model'],
                           'scoring_readers': scorer_settings['readers'], 'scoring_shards': 1,
                           'save_structures': scorer_settings['save_structures'], 'scoring_preset': 'esmfold2-smoke',
                           'primary_metric': 'esmfold2_iptm', 'replicate': 0, 'rank_direction': 'descending',
                           'scoring_configuration': scorer_settings}}
    sources['campaign.json'] = _json(config)
    sources['assets/provenance.json'] = _json(provenance)
    sources['PLAN.md'] = (TEMPLATES / 'PLAN.md').read_bytes()
    for name in ('ROLE.md', 'STATUS.md'):
        sources[name] = (TEMPLATES.parent / 'execution' / name).read_bytes()
    # Catch source edits during resolution instead of freezing mixed revisions.
    _require(all(_bytes(refs[key]) == content for key, content in originals.items()),
             'Project source changed while preparing snapshot; retry after saving edits')
    state.validate_sources(sources)
    return sources


def prepare_round_runtime(round_work: Path, config: dict) -> Path | None:
    """Prepare owned scratch and check scorer assets on execute/resume, never preview.

    Existing plans are immutable; only the ephemeral scratch parent is restored.
    Legacy explicit-input workflows retain their own runtime setup.
    """
    if config.get('project_context') is None:
        return None
    from bindocracy.tools.scorer.config import ScorerRuntime
    from bindocracy.tools.scorer.preflight import validate_runtime_paths

    work = Path(round_work).resolve()
    scratch = state.contained(work, 'scratch/mosaic')
    runtime = ScorerRuntime.model_validate({
        **config['project_template']['tools']['scorer']['runtime'],
        'scratch': str(scratch),
    })
    scratch.parent.mkdir(mode=0o700, exist_ok=True)
    validate_runtime_paths(runtime)
    return scratch


def materialize_round(round_work: Path) -> dict:
    """Author an isolated native campaign from immutable inputs, without submission.

    Called by the explicitly authorized execution turn, never by preview/init.
    """
    from bindocracy.onboarding.scorers import preset_settings
    from bindocracy.launches.authoring import publish_launch
    from bindocracy.pipelines.planning import init_pipeline

    work = Path(round_work).resolve()
    config = state.load_json(work / 'instructions/campaign.json')
    context = config.get('project_context')
    _require(isinstance(context, dict), 'Project materialization needs a frozen project context')
    destination = work / 'project'
    _require(not destination.exists() and not destination.is_symlink(),
             'Round project already exists; reconcile its saved plans, never recreate it')
    campaign_dir = destination / config['campaign_id']
    project = deepcopy(config['project_template'])
    project['project_dir'] = str(destination)
    project['tools']['scorer']['runtime']['scratch'] = str(prepare_round_runtime(work, config))
    campaign = deepcopy(context['effective_campaign'])
    campaign.update(name=config['campaign_id'], project_config=str(destination / 'bindocracy.yaml'),
                    tools={}, site=project['site'], resources=project['resources'])
    campaign['target'].update(sequence_fasta=str(work / 'instructions' / config['target']['fasta']),
                              structure_cif=str(work / 'instructions' / config['target']['structure']),
                              structure_pdb=None, msa=None, hotspots=config['target']['hotspots'])
    design = deepcopy(context['effective_design'])
    design.update(binder_length=config['protocol']['binder_length'], hotspots=config['target']['hotspots'])
    design['settings'] = deepcopy(project['tools']['rfd4_proteina'])
    scorer = deepcopy(context['effective_scorer'])
    scorer['settings'] = deepcopy(project['tools']['scorer'])
    scorer['hotspots'] = None
    for launch in (design, scorer):
        launch['resources']['walltime'] = config['limits']['gpu_worker_walltime']
    cpu = campaign['site']['controller']
    ranking_tool, ranking_settings = preset_settings('weighted-objective')
    ranking_settings['function'].update(args=['--term', 'confidence=-1.0'], required_metrics=['confidence'])
    ranking = LaunchConfig(tool=ranking_tool, stage='score', settings=ranking_settings,
                           cluster={'executor': 'slurm', 'account': cpu['account'], 'default_partition': cpu['partition']},
                           resources={'gpus': 0, 'cpus': 1, 'memory_gb': 1, 'walltime': '00:10:00'})
    # Publish only after every frozen document has been assembled. Native
    # pipeline authoring follows publication because it resolves absolute paths.
    with tempfile.TemporaryDirectory(prefix='.agent-project-', dir=work) as temporary:
        staging = Path(temporary)
        (staging / 'bindocracy.yaml').write_text(yaml.safe_dump(project, sort_keys=False))
        local_campaign = staging / config['campaign_id']
        local_campaign.mkdir()
        (local_campaign / 'campaign.yaml').write_text(yaml.safe_dump(campaign, sort_keys=False))
        publish_launch(local_campaign / 'launches/rfd4_proteina', LaunchConfig.model_validate(design))
        publish_launch(local_campaign / f"launches/{config['pipeline_name']}-prediction", LaunchConfig.model_validate(scorer))
        publish_launch(local_campaign / f"launches/{config['pipeline_name']}-ranking", ranking)
        publish_directory(staging, destination)
    pipeline = init_pipeline(campaign_dir, config['pipeline_name'],
                             [config['pipeline_name'] + '-prediction', config['pipeline_name'] + '-ranking'],
                             design='rfd4_proteina')
    path = Path(pipeline['config'])
    document = yaml.safe_load(path.read_text())
    document.update(concurrency=1, deadline_seconds=config['limits']['pipeline_deadline_seconds'],
                    poll_seconds=config['limits']['poll_seconds'])
    for stage in document['stages']:
        stage['deadline_seconds'] = min(1800, config['limits']['stage_deadline_seconds']) if stage['launch'].endswith('-ranking') else config['limits']['stage_deadline_seconds']
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    return {'campaign': str(campaign_dir), 'pipeline': str(path), 'submitted': False}


def publish_results(round_work: Path, frozen_config: dict) -> dict | None:
    """Validate completed native bundles, then idempotently ingest the original DB."""
    context = frozen_config.get('project_context')
    if context is None:
        return None
    from bindocracy.agentic.execution.monitor import _identity
    from bindocracy.launches.execution import completed_run
    from bindocracy.runs.ingest import ingest_collected
    from bindocracy.store.store import IngestConflictError, TargetMismatchError
    import duckdb
    from bindocracy.runs.manifest import RunManifest
    from bindocracy.runs.staging import read_collected, staged_digest
    from bindocracy.config.preflight import read_single_fasta
    from bindocracy.runs.inputs import TargetDigest

    work = Path(round_work).resolve()
    _require(context.get('kind') == 'bindocracy-project' and context.get('schema_version') == 1,
             'Unsupported frozen project provenance')
    saved = state.load_json(work / 'instructions/campaign.json')
    _require(saved == frozen_config, 'Publication configuration differs from the immutable round snapshot')
    evaluation = state.load_json(work / 'evaluation.json')
    hashes = evaluation.get('provenance', {}).get('sha256')
    expected = {'instructions/campaign.json', 'runner-result.json', 'state.json', 'candidates.csv', 'scores.csv'}
    _require(evaluation.get('kind') == 'evaluation' and isinstance(hashes, dict) and expected <= set(hashes),
             'Publication requires an independently evaluated round with frozen artifact hashes')
    for name, checksum in hashes.items():
        _require(state.digest(state.contained(work, name)) == checksum,
                 f'Evaluated publication artifact changed: {name}')
    for record in context['provenance'].values():
        path = state.contained(work / 'instructions', record['snapshot'])
        _require(_hash(_bytes(path)) == record['sha256'], 'Frozen project provenance hash mismatch')
    status = state.load_json(work / 'state.json')
    _require(status.get('status') == 'completed', 'Only independently completed rounds may publish')
    _, digest, root, stage_names = _identity(work, status)
    approval = state.load_json(work / 'approval.json')
    plan = state.load_json(state.contained(work, approval['plan']))
    # The immutable pipeline journal binds exact run IDs, unlike a directory
    # scan that could accidentally publish unrelated or partially prepared runs.
    journal = state.load_json(Path(plan['plan_dir']) / 'control/journal.json')
    _require(journal.get('digest') == digest, 'Pipeline journal differs from approved digest')
    expected_target = TargetDigest.of(frozen_config['target']['name'],
                                      read_single_fasta(work / 'instructions' / frozen_config['target']['fasta']))
    bundles = []
    for name in stage_names:
        entry = journal['stages'][name]
        _require(entry.get('state') == 'COMPLETED', f'Pipeline stage {name} is not completed')
        identity = completed_run(root, entry['run_id'])
        result = Path(identity['result_directory'])
        _require(result.resolve().is_relative_to(root), 'Collected results escape the round campaign')
        manifest = RunManifest.read(result / 'run.json')
        collected_path = result / 'collected.json'
        collected = read_collected(collected_path)
        _require(manifest.target == expected_target and collected.run.run_id == manifest.run_id
                 and Path(collected.run.output_uri).resolve() == result.resolve(), 'Collected result provenance mismatch')
        _require(collected.run.name == manifest.name, 'Collected run name differs from native manifest')
        parent = manifest.parent_run_id
        _require(collected.run.parent_run_id in (None, parent), 'Collected parent differs from frozen execution')
        published_name = 'agent-' + manifest.run_id
        published = collected.model_copy(update={'run': collected.run.model_copy(
            update={'name': published_name, 'parent_run_id': parent})})
        bundles.append((collected_path, manifest, collected, published, staged_digest(collected_path)))
    database = Path(context['database'])
    _require(database.is_absolute() and not database.is_symlink()
             and database == Path(context['campaign']).parent / 'campaign.duckdb',
             'Original campaign database provenance mismatch')
    receipt_path = work / 'project-publication.json'
    receipt = {'schema_version': 1, 'database': str(database), 'pipeline_digest': digest,
               'bundles': [{'path': str(path), 'run_id': manifest.run_id, 'digest': bundle_digest,
                            'original_name': original.run.name, 'published_name': published.run.name}
                           for path, manifest, original, published, bundle_digest in bundles]}
    intent_path = work / 'project-publication-intent.json'
    for path in (intent_path, receipt_path):
        if path.exists():
            _require(state.load_json(path) == receipt, 'Publication receipt differs from completed results')
    if not intent_path.exists():
        state.atomic_json(intent_path, receipt)
    for _, manifest, _, published, _ in bundles:
        try:
            ingest_collected(database, published, config=manifest.config,
                             target=(manifest.target.name, manifest.target.sequence_sha256))
        except (IngestConflictError, TargetMismatchError, duckdb.Error) as error:
            raise state.RunnerError(f'Original campaign publication failed: {error}') from error
    state.atomic_json(receipt_path, receipt)
    return receipt
