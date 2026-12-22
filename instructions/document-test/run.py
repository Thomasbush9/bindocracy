#!/usr/bin/env python3
"""Preview by default; explicitly opt in to three CPU-only OMP activations."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import signal
import sys

from bindocracy.agentic.execution import state as store
from bindocracy.agentic.document import report, settings, workflow


def interrupted(signum, frame):
    raise KeyboardInterrupt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', required=True, help='Fresh absolute private run directory')
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('config.json'))
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--execute', action='store_true', help='Launch the reviewed three-call relay with OMP')
    action.add_argument('--report-only', action='store_true', help='Render saved evidence offline; never launch agents')
    args = parser.parse_args(argv)
    old_umask = os.umask(0o077)
    previous = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, interrupted)
    try:
        work = store.workspace_path(args.work)
        if args.report_only:
            with settings.lock(work):
                settings.require((work / 'run-metadata.json').is_file(), 'Not a document-test workspace')
                print(report.generate_report(work))
            return 0
        config, files = settings.prepare(args.config.resolve())
        settings.require(not work.exists(), 'Workspace already exists; choose a fresh directory. No agent resume/replay.')
        if not args.execute:
            print(store.json_text({'action': 'preview', 'work': str(work), 'fixture': config['fixture'],
                  'documents': config['documents'], 'roles': config['roles'],
                  'phases': [name for name, _, _ in settings.PHASES], 'limits': config['limits'],
                  'agent_tools': ['read'], 'gpu_jobs': 0, 'writes': False,
                  'note': 'No agents launched. Review documents, prompts, template and expectations before --execute.'}), end='')
            return 0
        settings.require(shutil.which('omp', path=store.execution_environment()['PATH']) is not None, 'OMP is not installed on PATH')
        work.parent.mkdir(parents=True, exist_ok=True)
        work.mkdir(mode=0o700)
        with settings.lock(work) as descriptor:
            metadata = settings.initialize(work, (config, files))
            code = workflow.run(work, metadata, descriptor)
            print(store.json_text(store.load_json(work / 'run-result.json')), end='')
            return code
    except (store.RunnerError, OSError, ValueError, KeyboardInterrupt) as error:
        print(f'Document test stopped: {str(error) or "interrupted"}', file=sys.stderr)
        return 1
    finally:
        signal.signal(signal.SIGTERM, previous)
        os.umask(old_umask)


if __name__ == '__main__':
    raise SystemExit(main())
