"""One public proposal/review per experiment boundary; never a polling agent."""
from __future__ import annotations

from pathlib import Path

from bindocracy.agentic.execution import harness, transcript
from bindocracy.agentic.execution import state as store
from . import policy, workspace

TOOLS = 'read,write,grep,glob'


def _accept(work: Path, metadata: dict, state: dict, item: dict, config: dict,
            evidence: list[dict], mandatory_stop: str | None) -> dict:
    area = work / item['work']
    workspace.verify(work, metadata['model'])
    analysis_metadata = store.resume_metadata(area, workspace.roles.model(work, 'planner', metadata['model']))
    if analysis_metadata != workspace.roles.bind(work, 'planner', analysis_metadata):
        raise store.RunnerError('Planner runtime binding changed')
    warnings = transcript.export_conversation(area)
    if warnings:
        raise store.RunnerError('Planner public history is incomplete: ' + '; '.join(warnings))
    proposal = policy.validate_proposal(store.load_json(area / 'proposal.json'), config,
                                       prior_parameters=[entry['parameters'] for entry in evidence
                                                         if entry.get('kind') != 'initial-context'],
                                       evidence_paths={entry['evidence_path'] for entry in evidence})
    if mandatory_stop and proposal['action'] != 'stop':
        raise store.RunnerError('Planner proposed a run despite the mandatory stop: ' + mandatory_stop)
    item.update(status='accepted', proposal_sha256=store.digest(area / 'proposal.json'),
                finished_at=store.stamp())
    workspace.save(work, state)
    return proposal


def decide(work: Path, metadata: dict, state: dict, root_lock: int,
           mandatory_stop: str | None) -> dict:
    config = store.load_json(work / 'campaign.json')
    evidence = workspace.evidence(work, state)
    reviewed_after = len(state['rounds'])
    pending = [item for item in state['analyses'] if item['reviewed_after'] == reviewed_after]
    if pending:
        latest = pending[-1]
        if latest['status'] == 'accepted':
            path = store.contained(work, latest['proposal_path'])
            if store.digest(path) != latest['proposal_sha256']:
                raise store.RunnerError('Accepted proposal changed')
            return policy.validate_proposal(store.load_json(path), config,
                                            prior_parameters=[entry['parameters'] for entry in evidence
                                                              if entry.get('kind') != 'initial-context'],
                                            evidence_paths={entry['evidence_path'] for entry in evidence})
        if latest['status'] in {'reserved', 'running'}:
            # Reuse a fully recorded successful invocation after a controller crash.
            records = sorted((work / latest['work'] / 'history/turns').glob('*/invocation.json'))
            if records and store.load_json(records[-1]).get('status') == 'exited':
                return _accept(work, metadata, state, latest, config, evidence, mandatory_stop)
            latest.update(status='interrupted', reason='No successful recorded invocation to adopt')
            workspace.save(work, state)
    if len(state['analyses']) >= config['budget']['max_planner_calls']:
        raise store.RunnerError('Planner-call budget exhausted; no further activation permitted')
    index = len(state['analyses']) + 1
    relative = f'analyses/{index:03d}'
    item = {'index': index, 'work': relative, 'status': 'reserved',
            'event': {'kind': 'review' if mandatory_stop else 'plan',
                      'reason': mandatory_stop or 'Evidence boundary: plan one next experiment'},
            'proposal_path': relative + '/proposal.json', 'reviewed_after': reviewed_after,
            'started_at': store.stamp()}
    state['analyses'].append(item)
    workspace.save(work, state)  # Reserve the activation before creating or calling the harness.
    area = work / relative
    area.mkdir(mode=0o700)
    template = store.load_json(work / 'experiment.json')
    template['limits'].update(config['round_limits'])
    analysis_metadata = store.initialize(area, workspace.roles.model(work, 'planner', metadata['model']),
                                        workspace.sources(work, template, analysis=True),
                                        deadline_epoch=metadata['deadline_epoch'])
    analysis_metadata = workspace.roles.bind(work, 'planner', analysis_metadata)
    store.atomic_json(area / 'runner-metadata.json', analysis_metadata)
    (area / 'runner-metadata.json').chmod(0o400)
    candidates, gpu_hours = workspace.totals(state, config)
    context = {'schema_version': 1, 'campaign_root': str(work),
               'objective': config['objective'], 'filters': config['filters'],
               'parameter_rules': config['parameter_rules'], 'evidence': evidence,
               'evaluations': [entry for entry in evidence if entry.get('kind') != 'initial-context'],
               'initial_context': next((entry for entry in evidence
                                        if entry.get('kind') == 'initial-context'), None),
               'remaining_budget': {
                   'rounds': config['budget']['max_rounds'] - len(state['rounds']),
                   'new_candidates': config['budget']['max_new_candidates'] - candidates,
                   'reserved_gpu_hours': config['budget']['max_reserved_gpu_hours'] - gpu_hours},
               'deadline_epoch': metadata['deadline_epoch'], 'mandatory_stop_reason': mandatory_stop,
               'proposal_output': str(area / 'proposal.json')}
    context.update(workspace.roles.context(work, 'planner'))
    store.atomic_json(area / 'campaign-context.json', context)
    context_hash = store.digest(area / 'campaign-context.json')
    item['status'] = 'running'
    workspace.save(work, state)
    state_hash = store.digest(work / 'campaign-state.json')
    record = harness.invoke(area, analysis_metadata, root_lock,
                            {'kind': item['event']['kind'], 'campaign_root': str(work),
                             'context_path': str(area / 'campaign-context.json'),
                             'mandatory_stop_reason': mandatory_stop}, tools=TOOLS)
    if (store.digest(work / 'campaign-state.json') != state_hash
            or store.digest(area / 'campaign-context.json') != context_hash):
        raise store.RunnerError('Planner modified supervisor-owned state or context')
    workspace.verify_records(work, state)
    if record['status'] != 'exited':
        item.update(status=record['status'], reason=record.get('error', 'Planner did not exit successfully'))
        workspace.save(work, state)
        transcript.export_conversation(area)
        raise store.RunnerError(item['reason'])
    return _accept(work, metadata, state, item, config, evidence, mandatory_stop)
