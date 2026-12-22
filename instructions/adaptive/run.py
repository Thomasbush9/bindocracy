#!/usr/bin/env python3
"""Preview a bounded adaptive campaign; --execute explicitly authorizes agents and jobs."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import signal
import sys


from bindocracy.agentic.execution import state as store
from bindocracy.agentic.campaign import history, orchestrator, policy, report, workspace


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', required=True, help='New absolute private run directory')
    parser.add_argument('--config', type=Path, help='Adaptive policy JSON; default: adjacent campaign.json')
    parser.add_argument('--execute', action='store_true', help='Authorize bounded OMP and Bindocracy execution')
    parser.add_argument('--resume', action='store_true', help='Reconcile original snapshots, reservations and deadline')
    parser.add_argument('--report-only', action='store_true', help='Regenerate local reports/history; no agents or jobs')
    parser.add_argument('--model', help='OMP model; default uses authenticated harness configuration')
    args = parser.parse_args(argv)
    if args.report_only and (args.execute or args.resume or args.model or args.config):
        parser.error('--report-only cannot combine with execution or configuration options')
    if args.resume and args.config:
        parser.error('--resume uses immutable campaign snapshots; --config cannot replace them')
    old_umask = None
    old_signal = None
    try:
        work = store.workspace_path(args.work)
        if args.resume or args.report_only:
            if not work.is_dir():
                raise store.RunnerError('Resume/report requires an existing workspace')
        elif work.exists():
            raise store.RunnerError('Workspace already exists; choose a fresh path or explicitly --resume')
        if args.report_only:
            with workspace.lock(work):
                warnings = history.export(work, store.load_json(work / 'campaign-state.json'))
                result_path = work / 'campaign-result.json'
                if result_path.is_file():
                    result = store.load_json(result_path)
                    result['history_warnings'] = warnings
                    store.atomic_json(result_path, result)
                print(report.generate_report(work))
            return 0
        metadata = workspace.verify(work, args.model) if args.resume else None
        prepared = None if args.resume else workspace.prepare(args.config or Path(__file__).with_name('campaign.json'))
        config = store.load_json(work / 'campaign.json') if args.resume else prepared[0]
        if not args.execute:
            initial_path = 'initial-context.json' if config['baseline_work'] is None else 'baseline/evaluation.json'
            baseline = store.load_json(work / initial_path) if args.resume else prepared[3]
            preview = {'preview': True, 'work': str(work), 'resume': args.resume,
                       'policy': config, 'baseline': baseline if baseline.get('kind') == 'initial-context' else {
                           key: baseline[key] for key in
                           ('candidate_count', 'qualifying_count', 'best_score', 'goal_reached')},
                       'reserved_gpu_hours_per_round': policy.reserved_gpu_hours(config),
                       'report': str(work / 'REPORT.html'),
                       'monitoring': 'Python polls; models activate only at experiment or failure boundaries',
                       'launch': 'Add --execute after reviewing campaign.json; no workspace or jobs created by preview'}
            if metadata:
                preview['deadline_epoch'] = metadata['deadline_epoch']
                preview['state'] = store.load_json(work / 'campaign-state.json')
            print(store.json_text(preview), end='')
            return 0
        for executable in ('omp', 'bindocracy'):
            if shutil.which(executable, path=store.execution_environment()['PATH']) is None:
                raise store.RunnerError(f'Required executable not found on execution PATH: {executable}')
        old_umask = os.umask(0o077)
        if not args.resume:
            work.mkdir(parents=True, mode=0o700)
        with workspace.lock(work) as descriptor:
            if args.resume:
                metadata = workspace.verify(work, args.model)
            else:
                metadata = workspace.initialize(work, prepared, args.model)

            def interrupted(signum, frame):
                raise KeyboardInterrupt(f'Received signal {signum}')

            old_signal = signal.signal(signal.SIGTERM, interrupted)
            code = orchestrator.run(work, metadata, descriptor)
            print(store.json_text(store.load_json(work / 'campaign-result.json')), end='')
            return code
    except (store.RunnerError, OSError, ValueError, KeyboardInterrupt) as error:
        print(f'Campaign stopped: {str(error) or "Interrupted"}', file=sys.stderr)
        return 1
    finally:
        if old_signal is not None:
            signal.signal(signal.SIGTERM, old_signal)
        if old_umask is not None:
            os.umask(old_umask)


if __name__ == '__main__':
    raise SystemExit(main())
