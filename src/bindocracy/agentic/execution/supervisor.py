"""Wait with code; activate OMP only for preparation or a terminal observation."""
from __future__ import annotations

import csv
from pathlib import Path
import sys
import time

from . import harness, monitor, report, transcript
from . import state as store

OBSERVATION_TIMEOUT = 30
MAX_OBSERVATION_ERRORS = 3


def finish(work: Path, metadata: dict, status: str, reason: str, **details) -> int:
    value = {'schema_version': 1, 'run_id': metadata['run_id'], 'status': status,
             'reason': reason, 'finished_at': store.stamp(),
             'deadline_epoch': metadata['deadline_epoch'],
             'resumable': status != 'completed' and time.time() < metadata['deadline_epoch'],
             'jobs_cancelled_by_runner': False, **details}
    # Keep a usable closeout even if OMP stopped before writing its own report.
    for name, key in (('state.json', 'last_agent_state'), ('supervisor.json', 'supervisor')):
        if (work / name).exists():
            try:
                value[key] = store.load_json(work / name)
            except store.RunnerError as error:
                value[key + '_error'] = str(error)
    store.atomic_json(work / 'runner-result.json', value)
    try:
        path = report.generate_report(work)
        value['html_report'] = path.relative_to(work).as_posix()
    except (OSError, ValueError, csv.Error) as error:
        value.update(status='resumable', reason=f'{reason}; HTML report failed: {error}',
                     campaign_outcome=status, resumable=time.time() < metadata['deadline_epoch'])
    store.atomic_json(work / 'runner-result.json', value)
    return 0 if value['status'] == 'completed' else 1


def activate(work: Path, metadata: dict, lock_fd: int, event: dict) -> dict:
    store.resume_metadata(work, metadata['model'])
    record = harness.invoke(work, metadata, lock_fd, event)
    warnings = transcript.export_conversation(work)
    if record['status'] != 'exited':
        raise store.RunnerError(record.get('error') or
                                f'OMP exited {record["exit_code"]}; no automatic retry')
    if warnings:
        raise store.RunnerError('; '.join(warnings))
    store.resume_metadata(work, metadata['model'])
    return store.validate_state(work)


def completed(work: Path, metadata: dict, state: dict, observation: dict) -> int:
    if (observation['kind'] != 'completed'
            or state['experiment_id'] != observation['result']['digest']):
        raise store.RunnerError('Agent completion does not match a successful pipeline observation')
    return finish(work, metadata, 'completed', 'Pipeline and completion contract validated',
                  state=state, observation=observation['path'])


def run_loop(work: Path, metadata: dict, resume: bool, lock_fd: int) -> int:
    try:
        if time.time() >= metadata['deadline_epoch']:
            return finish(work, metadata, 'deadline', 'Original runner deadline reached')
        state = store.validate_state(work) if resume and (work / 'state.json').exists() else None
        if state and state['status'] == 'completed':
            warnings = transcript.export_conversation(work)
            if warnings:
                raise store.RunnerError('; '.join(warnings))
        else:
            from bindocracy.agentic.project import prepare_round_runtime

            store.resume_metadata(work, metadata['model'])
            prepare_round_runtime(work, store.load_json(work / 'instructions/campaign.json'))
        if (state is None or state['status'] == 'blocked'
                or not state.get('experiment_id') or not state.get('campaign_id')):
            state = activate(work, metadata, lock_fd, {
                'kind': 'resume' if resume else 'prepare',
                'reason': 'Explicit recovery of the same run' if resume else 'Prepare and submit once'})
        if state['status'] == 'blocked':
            return finish(work, metadata, 'blocked', state['reason'], state=state)
        if not state.get('experiment_id') or not state.get('campaign_id'):
            raise store.RunnerError('Preparation has no approved pipeline handoff; inspect it before explicit resume')

        journal_path = work / 'supervisor.json'
        journal = store.load_json(journal_path) if journal_path.exists() else {
            'schema_version': 1, 'observation_errors': 0, 'activations': []}
        # Explicit resume may reconcile a prior failed activation, but never starts a new campaign.
        journal['observation_errors'] = 0
        previous = None
        while time.time() < metadata['deadline_epoch']:
            remaining = metadata['deadline_epoch'] - time.time()
            observation = monitor.observe(work, state, timeout=min(
                metadata.get('limits', {}).get('observation_timeout_seconds', OBSERVATION_TIMEOUT), remaining),
                                          environment=store.execution_environment())
            kind = observation['kind']
            journal['last_observation'] = observation
            journal['observed_at'] = store.stamp()
            journal['observation_errors'] = journal['observation_errors'] + 1 if kind == 'observation_error' else 0
            store.atomic_json(journal_path, journal)
            signature = (kind, observation['reason'])
            if signature != previous:
                print(f'[{store.stamp()}] {kind}: {observation["reason"]}', file=sys.stderr, flush=True)
                previous = signature
            if state['status'] == 'completed':
                return completed(work, metadata, state, observation)
            ready = kind in {'completed', 'failed'} or journal['observation_errors'] >= MAX_OBSERVATION_ERRORS
            if ready:
                if time.time() >= metadata['deadline_epoch']:
                    break
                event = {'kind': kind, 'reason': observation['reason'],
                         'path': observation['path'], 'experiment_id': state['experiment_id']}
                journal['activations'].append(event)
                store.atomic_json(journal_path, journal)
                identity = (state['campaign_id'], state['experiment_id'])
                state = activate(work, metadata, lock_fd, event)
                if state['status'] == 'blocked':
                    return finish(work, metadata, 'blocked', state['reason'], state=state)
                if kind == 'completed' and state['status'] == 'completed':
                    if (state['campaign_id'], state['experiment_id']) != identity:
                        raise store.RunnerError('Terminal review changed the approved campaign identity')
                    return completed(work, metadata, state, observation)
                # A terminal wake is delivered once, not retried every polling interval.
                raise store.RunnerError('Terminal review did not close the run; inspect before explicit resume')
            remaining = metadata['deadline_epoch'] - time.time()
            if remaining > 0:
                time.sleep(min(metadata.get('limits', {}).get('poll_seconds', store.POLL_SECONDS), remaining))
        return finish(work, metadata, 'deadline', 'Original runner deadline reached; jobs were not cancelled')
    except (store.RunnerError, OSError, ValueError, csv.Error, KeyboardInterrupt) as error:
        return finish(work, metadata, 'resumable', str(error) or 'Runner interrupted; jobs were not cancelled')
