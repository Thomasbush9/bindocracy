#!/usr/bin/env python3
"""Afterany controller: retry unfinished worker partitions, never scientific nulls."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
from pathlib import Path

from common import DURABLE, ROOT, WORKSPACE, allocated, atomic_json, digest, load, now, require


def remaining(root, workers):
    prepared = load(root / 'prepared.json')
    require(digest(root / 'shards.json') == prepared['shards_sha256'], 'Frozen shard map changed')
    require(digest(root / 'protocol.json') == prepared['protocol_sha256'], 'Frozen protocol changed')
    shards = load(root / 'shards.json')
    pending, problems = set(), []
    failed_predictions = 0
    for position, item in enumerate(shards):
        path = root / 'results' / item['shard_id'] / 'receipt.json'
        try:
            receipt = load(path)
            require(receipt.get('terminal') is True, 'Nonterminal receipt')
            require(receipt['manifest_sha256'] == item['manifest_sha256'], 'Manifest mismatch')
            require(receipt['protocol_sha256'] == prepared['protocol_sha256'], 'Protocol mismatch')
            archive = (root / receipt['archive']).resolve()
            require(archive.is_relative_to(root.resolve()) and archive.is_file(), 'Missing/unsafe archive')
            failed_predictions += receipt.get('failed_predictions', 0)
        except (OSError, ValueError, KeyError) as exc:
            pending.add(position % workers)
            problems.append({'shard_id': item['shard_id'], 'error': str(exc)})
    return sorted(pending), problems, failed_predictions


def submit(root, label, argv):
    receipt_path = root / 'control' / (label + '-launch.json')
    require(not receipt_path.exists(), 'Submission already attempted: ' + str(receipt_path))
    atomic_json(receipt_path, {'state': 'submitting', 'argv': argv, 'at': now()})
    result = subprocess.run(argv, capture_output=True, text=True, timeout=45, check=False)
    receipt = {'state': 'submitted' if result.returncode == 0 else 'failed', 'argv': argv,
               'at': now(), 'returncode': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr}
    if result.returncode == 0:
        job = result.stdout.strip().split(';')[0]
        require(job.isdigit(), 'Unexpected sbatch response: ' + result.stdout)
        receipt['job_id'] = job
    atomic_json(receipt_path, receipt)
    require(result.returncode == 0, 'Submission failed: ' + result.stderr)
    return receipt['job_id']


def collector_dependency(job):
    """Do not attach dependencies to completed jobs retired from Slurm's cache."""
    queue = subprocess.run(['squeue', '--noheader', '--jobs', job, '--format=%T'],
                           capture_output=True, text=True, timeout=30, check=False)
    if queue.returncode == 0 and queue.stdout.strip():
        return ['--dependency=afterany:' + job]
    history = subprocess.run(['sacct', '-X', '--noheader', '--parsable2', '--jobs', job,
                              '--format=JobIDRaw,State'], capture_output=True, text=True, timeout=30, check=True)
    states = [line.split('|')[1].split()[0].rstrip('+') for line in history.stdout.splitlines()
              if line.split('|')[0] == job]
    terminal = {'BOOT_FAIL', 'CANCELLED', 'COMPLETED', 'DEADLINE', 'FAILED', 'NODE_FAIL',
                'OUT_OF_MEMORY', 'PREEMPTED', 'REVOKED', 'TIMEOUT'}
    require(states and all(state in terminal for state in states),
            'Cannot establish collector termination from accounting: ' + job)
    return []


def recover(a):
    allocated()
    root = a.root.resolve()
    scripts = Path(os.environ.get('DIO3_SCORING_SCRIPTS', WORKSPACE / 'bindocracy/scripts/dio3_full_scoring'))
    with (root / 'control/recovery.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report_path = root / 'control' / f'recovery-round-{a.round}.json'
        require(not report_path.exists(), 'Recovery round already recorded; inspect rather than duplicate')
        pending, problems, failures = remaining(root, a.workers)
        report = {'at': now(), 'round': a.round, 'previous_array_job': a.previous_job,
                  'unfinished_workers': pending, 'unfinished_shards': problems,
                  'terminal_failed_predictions': failures, 'status': 'inspected'}
        atomic_json(report_path, report)
        prefix = ['sbatch', '--parsable']
        collector_after = collector_dependency(a.collector_job)
        if pending and a.round < a.max_rounds:
            number = a.round + 1
            array = ','.join(map(str, pending)) + '%100'
            retry = submit(root, f'recovery-{number}-scoring', prefix + [
                '--array=' + array, '--time=3-00:00:00', '--output=' + str(root / 'logs/recovery-%A_%a.log'),
                str(scripts / 'scoring.sbatch'), str(root), '--workers', str(a.workers), '--hours', '71'])
            # Each collector follows the previous collector, never opening a second writer.
            collector = submit(root, f'recovery-{number}-collector', prefix + collector_after + [
                '--output=' + str(root / 'logs/collect-recovery-%j.log'),
                str(scripts / 'collect.sbatch'), str(root), str(a.durable), '--watch', '--hours', '71'])
            controller = submit(root, f'recovery-{number}-controller', prefix + [
                '--dependency=afterany:' + retry,
                '--output=' + str(root / 'logs/recovery-controller-%j.log'),
                str(scripts / 'recover.sbatch'), str(root), str(a.durable),
                '--previous-job', retry, '--collector-job', collector,
                '--workers', str(a.workers), '--round', str(number), '--max-rounds', str(a.max_rounds)])
            report.update(status='recovery_submitted', retry_job=retry, collector_job=collector, controller_job=controller)
        else:
            final_job = submit(root, f'final-audit-{a.round}', prefix + collector_after + [
                '--time=04:00:00', '--output=' + str(root / 'logs/final-audit-%j.log'),
                str(scripts / 'collect.sbatch'), str(root), str(a.durable), '--final'])
            report.update(status='recovery_exhausted' if pending else 'all_shards_terminal', final_audit_job=final_job)
        atomic_json(report_path, report)
        print(json.dumps(report), flush=True)
        return 1 if pending and a.round >= a.max_rounds else 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--durable', type=Path, default=DURABLE)
    p.add_argument('--previous-job', required=True)
    p.add_argument('--collector-job', required=True)
    p.add_argument('--workers', type=int, default=100)
    p.add_argument('--round', type=int, default=0)
    p.add_argument('--max-rounds', type=int, default=2)
    a = p.parse_args()
    require(1 <= a.workers <= 100 and 0 <= a.round <= a.max_rounds <= 2, 'Invalid recovery bounds')
    require(a.previous_job.isdigit() and a.collector_job.isdigit(), 'Invalid job IDs')
    return recover(a)


if __name__ == '__main__':
    sys.exit(main())
