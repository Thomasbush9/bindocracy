"""Admission, resume and stop decisions in code; scientific execution stays in Bindocracy."""
from __future__ import annotations

from pathlib import Path
import time

from bindocracy.agentic.execution import supervisor
from bindocracy.agentic.execution import state as store
from . import history, planner, policy, report, workspace

TERMINAL = {'goal_reached', 'budget_exhausted', 'stopped'}


def finish(work: Path, metadata: dict, state: dict, status: str, reason: str) -> int:
    state.update(status=status, reason=reason)
    workspace.save(work, state)
    config = store.load_json(work / 'campaign.json')
    candidates, gpu_hours = workspace.totals(state, config)
    result = {'schema_version': 1, 'run_id': metadata['run_id'], 'status': status, 'reason': reason,
              'finished_at': store.stamp(), 'deadline_epoch': metadata['deadline_epoch'],
              'reserved_new_candidates': candidates, 'reserved_gpu_hours': gpu_hours,
              'resumable': status not in TERMINAL and time.time() < metadata['deadline_epoch'],
              'jobs_cancelled_by_runner': False}
    store.atomic_json(work / 'campaign-result.json', result)
    result['history_warnings'] = history.export(work, state)
    store.atomic_json(work / 'campaign-result.json', result)
    result['html_report'] = str(report.generate_report(work))
    store.atomic_json(work / 'campaign-result.json', result)
    return 0 if status in TERMINAL else 1


def stop_condition(state: dict, config: dict, evidence: list[dict], metadata: dict,
                   parameters: dict | None = None) -> tuple[str, str] | None:
    if any(item.get('kind') != 'initial-context' and item.get('goal_reached') is True for item in evidence):
        return 'goal_reached', 'Fixed objective and filters satisfied by recorded evidence'
    candidates, gpu_hours = workspace.totals(state, config)
    budget = config['budget']
    if len(state['rounds']) >= budget['max_rounds']:
        return 'budget_exhausted', 'Maximum additional rounds reached'
    if candidates + budget['candidates_per_round'] > budget['max_new_candidates']:
        return 'budget_exhausted', 'Insufficient candidate budget for another whole round'
    charge = (policy.minimum_reserved_gpu_hours(config) if parameters is None
              else policy.reserved_gpu_hours(config, parameters))
    if gpu_hours + charge > budget['max_reserved_gpu_hours']:
        return 'budget_exhausted', 'Insufficient reserved GPU-hour budget for another whole round'
    if metadata['deadline_epoch'] - time.time() < config['round_limits']['agent_deadline_seconds']:
        return 'budget_exhausted', 'Insufficient elapsed-time budget for another whole round'
    return None


def _execute_round(work: Path, metadata: dict, state: dict, item: dict) -> None:
    config = store.load_json(work / 'campaign.json')
    template = store.load_json(work / 'experiment.json')
    proposal = store.load_json(store.contained(work, item['proposal_path']))
    frozen = policy.round_config(config, template, proposal, item['index'])
    area = store.contained(work, item['work'])
    if not area.exists():
        area.mkdir(mode=0o700)
        round_metadata = store.initialize(area, workspace.roles.model(work, 'executor', metadata['model']),
                                          workspace.sources(work, frozen), deadline_epoch=metadata['deadline_epoch'])
        round_metadata = workspace.roles.bind(work, 'executor', round_metadata)
        store.atomic_json(area / 'runner-metadata.json', round_metadata)
        (area / 'runner-metadata.json').chmod(0o400)
        resume = False
    else:
        if not (area / 'runner-metadata.json').is_file():
            raise store.RunnerError('Incomplete round initialization; refusing a blind resubmission')
        round_metadata = store.resume_metadata(area, workspace.roles.model(work, 'executor', metadata['model']))
        expected = workspace.roles.bind(work, 'executor', round_metadata)
        if round_metadata != expected:
            raise store.RunnerError('Executor runtime binding changed')
        if store.load_json(area / 'instructions/campaign.json') != frozen:
            raise store.RunnerError('Round configuration differs from its accepted proposal')
        resume = True
    with workspace.lock(area) as descriptor:
        if item['status'] != 'publishing':
            result_path = area / 'runner-result.json'
            outcome = store.load_json(result_path) if result_path.is_file() else {}
            # A crash after a completed execution must not reactivate the executor.
            if outcome.get('status') != 'completed':
                item['status'] = 'running'
                workspace.save(work, state)
                state_hash = store.digest(work / 'campaign-state.json')
                code = supervisor.run_loop(area, round_metadata, resume, descriptor)
                if store.digest(work / 'campaign-state.json') != state_hash:
                    raise store.RunnerError('Round agent modified supervisor-owned campaign state')
                workspace.verify(work, metadata['model'])
                workspace.verify_records(work, state)
                outcome = store.load_json(result_path)
                if code != 0 or outcome.get('status') != 'completed':
                    item.update(status='resumable', reason=outcome.get('reason', 'Round did not complete'))
                    workspace.save(work, state)
                    raise store.RunnerError('Round stopped; no new scientific round admitted: ' + item['reason'])
            evaluation = policy.evaluate_run(area, config, label=f'round-{item["index"]:03d}', expected_config=frozen)
            if frozen.get('project_context') is not None:
                evaluation['provenance']['publication_path'] = 'publication.json'
            path = work / item['evaluation_path']
            store.atomic_json(path, evaluation)
            path.chmod(0o400)
            item.update(status='publishing', evaluation_sha256=store.digest(path))
            workspace.save(work, state)
        workspace.verify_records(work, state)
        if frozen.get('project_context') is not None:
            from bindocracy.agentic import project

            receipt = project.publish_results(area, frozen)
            if not isinstance(receipt, dict):
                raise store.RunnerError('Project publication did not return a receipt')
            path = area / 'publication.json'
            store.atomic_json(path, receipt)
            path.chmod(0o400)
            item.update(publication_path=path.relative_to(work).as_posix(),
                        publication_sha256=store.digest(path))
        item.update(status='completed', finished_at=store.stamp())
        item.pop('reason', None)
        workspace.save(work, state)


def run(work: Path, metadata: dict, root_lock: int) -> int:
    state = store.load_json(work / 'campaign-state.json')
    try:
        workspace.verify(work, metadata['model'])
        workspace.verify_records(work, state)
        config = store.load_json(work / 'campaign.json')
        candidates, hours = workspace.totals(state, config)
        if candidates > config['budget']['max_new_candidates'] or hours > config['budget']['max_reserved_gpu_hours']:
            raise store.RunnerError('Existing reservations exceed campaign budget')
        if len(state['analyses']) > config['budget']['max_planner_calls']:
            raise store.RunnerError('Existing activations exceed planner budget')
        if state['status'] in TERMINAL:
            return finish(work, metadata, state, state['status'], state['reason'])
        while time.time() < metadata['deadline_epoch']:
            unfinished = [item for item in state['rounds'] if item['status'] != 'completed']
            if unfinished:
                if len(unfinished) != 1 or unfinished[0] is not state['rounds'][-1]:
                    raise store.RunnerError('Invalid campaign state: multiple or out-of-order unfinished rounds')
                _execute_round(work, metadata, state, unfinished[0])
                continue
            evidence = workspace.evaluations(work, state)
            stop = stop_condition(state, config, evidence, metadata)
            reviewed = any(item['reviewed_after'] == len(state['rounds']) and item['status'] == 'accepted'
                           for item in state['analyses'])
            if len(state['analyses']) >= config['budget']['max_planner_calls'] and not reviewed:
                status, reason = stop or ('budget_exhausted', 'Planner-call budget exhausted')
                return finish(work, metadata, state, status, reason)
            proposal = planner.decide(work, metadata, state, root_lock, stop[1] if stop else None)
            workspace.verify(work, metadata['model'])
            workspace.verify_records(work, state)
            # Recheck the exact allocation after planning, before reserving any scientific work.
            stop = stop_condition(state, config, evidence, metadata, proposal.get('parameters'))
            if stop:
                return finish(work, metadata, state, *stop)
            if proposal['action'] == 'stop':
                return finish(work, metadata, state, 'stopped', proposal['rationale'])
            index = len(state['rounds']) + 1
            # Pure materialization must succeed before recording any scientific admission.
            policy.round_config(config, store.load_json(work / 'experiment.json'), proposal, index)
            item = {'index': index, 'work': f'rounds/{index:03d}', 'status': 'reserved',
                    'parameters': proposal['parameters'],
                    'proposal_path': state['analyses'][-1]['proposal_path'],
                    'evaluation_path': f'rounds/{index:03d}/evaluation.json',
                    'reserved_candidates': config['budget']['candidates_per_round'],
                    'reserved_gpu_hours': policy.reserved_gpu_hours(config, proposal['parameters']),
                    'started_at': store.stamp()}
            state['rounds'].append(item)
            workspace.save(work, state)
        return finish(work, metadata, state, 'deadline', 'Original campaign deadline reached; jobs were not cancelled')
    except (store.RunnerError, OSError, ValueError, KeyboardInterrupt) as error:
        return finish(work, metadata, state, 'resumable', str(error) or 'Campaign interrupted')
