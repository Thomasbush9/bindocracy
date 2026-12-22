"""Read-only pipeline observations with durable, complete command receipts."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time


_FAILURE = {
    'FAILED', 'BLOCKED', 'DEADLINE', 'PREPARATION_FAILED', 'CANCELLED',
    'TIMEOUT', 'OUT_OF_MEMORY', 'STOPPED', 'NODE_FAIL', 'BOOT_FAIL',
    'PREEMPTED', 'REVOKED', 'SPECIAL_EXIT', 'PARTIAL', 'INCOMPLETE',
}
_PENDING = {
    'WAITING', 'PENDING', 'RUNNING', 'COMPLETING', 'CONFIGURING',
    'SUSPENDED', 'RESIZING', 'REQUEUED', 'SUBMITTED', 'SUBMITTING',
    'PREPARING', 'CANCELLING',
}


def _object(value, label):
    if not isinstance(value, dict):
        raise ValueError(f'{label} must be an object')
    return value


def _objects(value, label):
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise ValueError(f'{label} must be a list of objects')
    return value


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{label} must be a nonempty string')
    return value


def _load(path):
    return _object(json.loads(path.read_text(encoding='utf-8')), str(path))


def _contained(root, path):
    resolved = path.resolve()
    if not resolved.is_relative_to(root) or resolved == root:
        raise ValueError(f'Path escapes required directory: {path}')
    return resolved


def _identity(work, state):
    campaign = _load(work / 'instructions' / 'campaign.json')
    campaign_id = _text(campaign.get('campaign_id'), 'campaign_id')
    name = _text(campaign.get('pipeline_name'), 'pipeline_name')
    if state.get('campaign_id') != campaign_id:
        raise ValueError('state.campaign_id does not match campaign instructions')
    # Identifiers are single path components, not arbitrary filesystem paths.
    if campaign_id in {'.', '..'} or '/' in campaign_id or '\\' in campaign_id:
        raise ValueError('campaign_id must be a single directory name')
    if name.startswith('-') or '/' in name or '\\' in name or name in {'.', '..'}:
        raise ValueError('Invalid pipeline_name')
    project = _contained(work, work / 'project')
    directory = _contained(project, project / campaign_id)
    approval = _load(work / 'approval.json')
    digest = _text(approval.get('digest'), 'approval digest')
    if approval.get('approved') is not True:
        raise ValueError('Pipeline is not approved')
    if state.get('experiment_id') != digest:
        raise ValueError('state.experiment_id does not match approved digest')
    if approval.get('campaign_id', campaign_id) != campaign_id:
        raise ValueError('Approval campaign identity mismatch')
    plan_path = _contained(directory, work / _text(approval.get('plan'), 'approved plan'))
    plan = _load(plan_path)
    if plan.get('digest') != digest or plan.get('name') != name:
        raise ValueError('Frozen plan identity does not match approval and instructions')
    stages = _objects(_object(plan.get('pipeline'), 'frozen pipeline').get('stages'), 'frozen stages')
    names = [_text(stage.get('name'), 'frozen stage name') for stage in stages]
    if not names or len(set(names)) != len(names):
        raise ValueError('Frozen stages must have unique names')
    if len(stages) != 3:
        raise ValueError('Frozen plan requires exactly design, prediction and ranking stages')
    design, prediction, ranking = stages
    if (design.get('launch') != 'rfd4_proteina' or design.get('source') is not None
            or prediction.get('source') != design['name']
            or ranking.get('source') != design['name']
            or _object(ranking.get('metric_inputs', {}), 'ranking metric inputs').get('confidence') != {
                'stage': prediction['name'], 'metric': 'esmfold2_iptm', 'replicate': 0}
            or prediction.get('launch') != name + '-prediction'
            or ranking.get('launch') != name + '-ranking'):
        raise ValueError('Frozen stages do not form the required design/prediction/ranking chain')
    return name, digest, directory, names


def _classify(result, digest, name, expected_stages):
    _object(result, 'pipeline result')
    if type(result.get('schema_version')) is not int or result['schema_version'] != 1:
        raise ValueError('Unsupported pipeline result schema')
    if result.get('digest') != digest or result.get('name') != name:
        raise ValueError('Observed pipeline identity does not match approved digest/name')
    stages = _objects(result.get('stages'), 'stages')
    names = [_text(stage.get('name'), 'stage name') for stage in stages]
    if len(names) != len(expected_stages) or set(names) != set(expected_stages):
        raise ValueError('Observed stages do not match the frozen plan')
    if type(result.get('outstanding')) is not bool:
        raise ValueError('outstanding must be a boolean')
    attempts = _objects(result.get('attempts'), 'controller attempts')
    states = [('pipeline', result.get('state'))]
    controller_jobs = []
    for attempt in attempts:
        jobs = _objects(attempt.get('jobs'), 'controller jobs')
        controller_jobs.extend(jobs)
        states.extend(('controller job', job.get('state')) for job in jobs)
    for stage in stages:
        label = 'stage ' + stage['name']
        states.append((label, stage.get('state')))
        if 'execution_state' in stage:
            states.append((label + ' execution', stage['execution_state']))
        execution = stage.get('execution')
        if execution is not None:
            _object(execution, label + ' execution')
            states.append((label + ' execution', execution.get('state')))
            jobs = _objects(execution.get('jobs'), label + ' jobs')
            states.extend((label + ' job', job.get('state')) for job in jobs)
    for label, status in states:
        _text(status, label + ' state')
    for label, status in states:
        if status in _FAILURE:
            return 'failed', f'{label}: {status}'
    for label, status in states:
        if status not in _PENDING | {'COMPLETED'}:
            raise ValueError(f'{label}: unconfirmed or unsupported state {status}')
    if result['state'] != 'COMPLETED' or any(status != 'COMPLETED' for _, status in states):
        return 'pending', 'Pipeline or owned jobs are not terminal-success'
    if result['outstanding']:
        return 'pending', 'Pipeline still reports outstanding work'
    if not controller_jobs or not any(job.get('role') == 'controller' for job in controller_jobs):
        raise ValueError('Terminal pipeline has no confirmed controller job')
    for stage in stages:
        _text(stage.get('run_id'), 'completed stage run_id')
        _text(stage.get('database_run_id'), 'completed stage database_run_id')
        execution = _object(stage.get('execution'), 'completed stage execution')
        if execution.get('run_id') != stage['run_id']:
            raise ValueError('Completed stage execution identity mismatch')
        artifacts = _objects(execution.get('artifacts'), 'completed execution artifacts')
        if not artifacts or any(artifact.get('ingested') is not True or
                                artifact.get('generation_complete') is not True or
                                artifact.get('task_state') != 'succeeded' for artifact in artifacts):
            raise ValueError('Completed stage collection and ingestion are not confirmed')
        if not execution['jobs']:
            raise ValueError('Completed execution has no confirmed jobs')
    return 'completed', 'Approved pipeline, controller and all frozen stages completed and ingested'


def _timestamp():
    return datetime.now(timezone.utc).isoformat()


def _output(value):
    return value.decode('utf-8', errors='replace') if isinstance(value, bytes) else value or ''


def _save(path, receipt):
    """Publish only complete JSON and sync both data and directory entry."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         prefix='.' + path.name, delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(receipt, handle, indent=2, ensure_ascii=True)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def observe(work: Path, state: dict, *, timeout: float, environment: dict) -> dict:
    """Perform one bounded status command; never submit, retry, sleep or call an agent."""
    work = Path(work).resolve()
    history = _contained(work, work / 'history' / 'observations')
    history.mkdir(parents=True, exist_ok=True)
    sequence = max((int(path.stem) for path in history.glob('*.json')
                    if path.stem.isdecimal()), default=0) + 1
    path = history / f'{sequence:06d}.json'
    started = time.monotonic()
    receipt = {
        'schema_version': 1, 'sequence': sequence, 'started_at': _timestamp(),
        'finished_at': None, 'duration_seconds': None, 'argv': [], 'cwd': str(work),
        'timeout_seconds': timeout, 'stdout': '', 'stderr': '', 'exit_code': None,
        'kind': 'observation_error', 'reason': 'Observation interrupted before completion',
        'path': path.relative_to(work).as_posix(), 'result': None,
    }
    _save(path, receipt)
    try:
        if not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('Observation timeout must be finite and positive')
        name, digest, directory, names = _identity(work, _object(state, 'state'))
        receipt['argv'] = ['bindocracy', '--json', 'pipeline-status', name,
                           '--directory', str(directory), '--digest', digest]
        _save(path, receipt)
        process = subprocess.run(receipt['argv'], cwd=work, env=environment,
                                 capture_output=True, text=True, encoding='utf-8',
                                 errors='replace', timeout=timeout, check=False, shell=False)
        receipt.update(stdout=process.stdout, stderr=process.stderr, exit_code=process.returncode)
        if process.returncode != 0:
            raise ValueError(f'pipeline-status exited with code {process.returncode}')
        envelope = _object(json.loads(process.stdout), 'CLI envelope')
        if type(envelope.get('schema_version')) is not int or envelope['schema_version'] != 1:
            raise ValueError('Unsupported CLI envelope schema')
        if envelope.get('ok') is not True:
            raise ValueError('CLI envelope does not report success')
        receipt['result'] = _object(envelope.get('result'), 'pipeline result')
        receipt['kind'], receipt['reason'] = _classify(receipt['result'], digest, name, names)
    except subprocess.TimeoutExpired as error:
        receipt.update(stdout=_output(error.stdout), stderr=_output(error.stderr),
                       reason=f'pipeline-status timed out after {timeout} seconds')
    except (OSError, ValueError, TypeError, RecursionError) as error:
        receipt['reason'] = f'{type(error).__name__}: {error}'
    receipt.update(finished_at=_timestamp(), duration_seconds=time.monotonic() - started)
    _save(path, receipt)
    return {key: receipt[key] for key in ('kind', 'reason', 'path', 'result')}
