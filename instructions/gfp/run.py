#!/usr/bin/env python3
"""Preview or explicitly run a configured experiment; --report-only never starts jobs."""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import shlex
import shutil
import signal
import sys
import time
import uuid

from bindocracy.agentic.execution import harness, report, supervisor
from bindocracy.agentic.execution import state as store

EXAMPLE_CONFIG = Path(__file__).with_name('campaign.json')


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', required=True, help='Absolute private run directory')
    parser.add_argument('--execute', action='store_true', help='Authorize OMP and the bounded campaign')
    parser.add_argument('--resume', action='store_true', help='Reconcile the same run and original deadline')
    parser.add_argument('--report-only', action='store_true', help='Render REPORT.html from existing local evidence only')
    parser.add_argument('--model', help='OMP model; omitted uses the configured authenticated model')
    parser.add_argument('--config', type=Path, help='Experiment JSON; target assets resolve relative to this file')
    args = parser.parse_args(argv)
    if args.report_only and (args.execute or args.resume or args.model or args.config):
        parser.error('--report-only cannot be combined with --execute, --resume, --model or --config')
    lock_fd = None
    old_umask = None
    metadata = None
    work = None
    old_sigterm = None
    try:
        work = store.workspace_path(args.work)
        if args.resume or args.report_only:
            if not work.is_dir():
                raise store.RunnerError('Resume/report requires an existing workspace')
        elif work.exists():
            raise store.RunnerError('Workspace already exists; use --resume explicitly')
        selected = args.config or (None if args.resume or args.report_only else EXAMPLE_CONFIG)
        sources = store.read_sources(selected) if selected is not None else None
        config = store.validate_sources(sources)[0] if sources is not None else None
        limits = store.config_limits(config) if config is not None else {
            'agent_deadline_seconds': store.MAX_ELAPSED,
            'turn_timeout_seconds': store.TURN_TIMEOUT, 'poll_seconds': store.POLL_SECONDS}
        if args.resume and sources is not None:
            if sources['campaign.json'] != (work / 'instructions/campaign.json').read_bytes():
                raise store.RunnerError('--config cannot change the original configuration on resume')
            for name in store.target_assets(config):
                if sources[name] != (work / 'instructions' / name).read_bytes():
                    raise store.RunnerError('--config target assets changed on resume')
        if not args.execute and not args.report_only:
            if args.resume:
                metadata = store.resume_metadata(work, args.model)
                request = store.load_json(work / 'request.json')
                name, model, deadline = 'STATUS.md', metadata['model'], metadata['deadline_epoch']
                limits = metadata.get('limits', limits)
            else:
                request = store.request_for(work, config)
                name, model, deadline = 'PLAN.md', args.model, time.time() + limits['agent_deadline_seconds']
            facts = harness.prompt_facts(work, request, deadline)
            argv_preview = harness.command(work, model, str(uuid.uuid4()), name, facts)
            argv_preview[argv_preview.index('--max-time') + 1] = str(limits['turn_timeout_seconds'])
            print(store.json_text({'preview': True, 'work': str(work), 'request': request,
                  'snapshots_from': str(selected) if selected is not None else str(work / 'instructions'),
                  'session_dir': str(work / 'history/sessions'),
                  'argv': argv_preview, 'command': shlex.join(argv_preview),
                  'deadline_epoch': deadline, 'poll_seconds': limits['poll_seconds'],
                  'turn_timeout_seconds': limits['turn_timeout_seconds'],
                  'monitoring': 'Python polls; OMP wakes on completion or failure',
                  'html_report': str(work / 'REPORT.html')}), end='')
            return 0
        if not args.report_only:
            for executable in ('omp', 'bindocracy'):
                if shutil.which(executable, path=store.execution_environment()['PATH']) is None:
                    raise store.RunnerError(f'Required executable not found on execution PATH: {executable}')
        old_umask = os.umask(0o077)
        if not args.resume and not args.report_only:
            work.mkdir(mode=0o700, parents=True, exist_ok=False)
        if work.stat().st_mode & 0o077 or work.stat().st_uid != os.getuid():
            raise store.RunnerError('Workspace must be private (0700) and owned by this user')
        lock_fd = os.open(work, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise store.RunnerError('Another runner holds this workspace lock') from error
        if args.report_only:
            print(report.generate_report(work))
            return 0
        metadata = store.resume_metadata(work, args.model) if args.resume else store.initialize(work, args.model, sources)

        def interrupted(signum, frame):
            raise KeyboardInterrupt(f'Received signal {signum}')

        old_sigterm = signal.signal(signal.SIGTERM, interrupted)
        code = supervisor.run_loop(work, metadata, args.resume, lock_fd)
        print(store.json_text(store.load_json(work / 'runner-result.json')), end='')
        return code
    except (store.RunnerError, OSError, ValueError) as error:
        print(f'Runner stopped: {error}', file=sys.stderr)
        if metadata is not None and work is not None:
            code = supervisor.finish(work, metadata, 'resumable', str(error))
            print(store.json_text(store.load_json(work / 'runner-result.json')), end='')
            return code
        return 1
    finally:
        if old_sigterm is not None:
            signal.signal(signal.SIGTERM, old_sigterm)
        if lock_fd is not None:
            os.close(lock_fd)
        if old_umask is not None:
            os.umask(old_umask)


if __name__ == '__main__':
    raise SystemExit(main())
