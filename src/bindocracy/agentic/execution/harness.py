"""One bounded OMP activation; the supervisor decides when it is needed."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
import uuid

from . import state as store

from bindocracy.agentic.bundle import roles


def prompt_facts(work: Path, request: dict, deadline: float) -> str:
    return ('Resolved immutable request:\n' + store.json_text(request)
            + f'Runner deadline (UTC): {store.stamp(deadline)}.\n'
            + f'Read {work / "request.json"} and existing {work / "state.json"} '
              'and decision/artifact handoffs before acting. This is a fresh session, '
              'not a continuation. Reconcile existing campaign/jobs before any submission; '
              'never duplicate uncertain work. Write state.json atomically. '
              'Only status=completed with validated evidence is completion. '
              'Do not modify instructions, request.json, runner metadata, or history.\n')


def command(work: Path, model: str | None, session_id: str,
            prompt_name: str, facts: str, *, tools: str | None = None) -> list[str]:
    executable = shutil.which('omp', path=store.execution_environment()['PATH']) or 'omp'
    args = [executable, '-p', '--cwd', str(work), '--mode', 'text',
            '--no-tools', '--tools', store.TOOLS if tools is None else tools, '--no-extensions', '--no-skills',
            '--no-rules', '--no-context-files', '--no-title', '--no-prewalk',
            '--approval-mode', 'yolo', '--hide-thinking',
            '--max-time', str(store.TURN_TIMEOUT),
            '--session-dir', str(work / 'history' / 'sessions'),
            '--session-id', session_id,
            '--system-prompt', str(work / 'instructions' / 'ROLE.md')]
    if model:
        args += ['--model', model]
    return args + ['@' + str(work / 'instructions' / prompt_name), facts]


def stop_process(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=5)


def invoke(work: Path, metadata: dict, lock_fd: int, activation: dict, *,
           tools: str | None = None, facts: str | None = None) -> dict:
    turns = work / 'history' / 'turns'
    existing = list(turns.iterdir())
    if any(not path.is_dir() or not path.name.isdigit() for path in existing):
        raise store.RunnerError('Unexpected entries in turn history')
    number = max((int(path.name) for path in existing), default=0) + 1
    remaining = metadata['deadline_epoch'] - time.time()
    if remaining <= 0:
        raise store.RunnerError('Original runner deadline reached')
    turn = turns / f'{number:06d}'
    turn.mkdir(mode=0o700)
    session_id = str(uuid.uuid4())
    name = 'PLAN.md' if number == 1 else 'STATUS.md'
    if facts is None:
        facts = prompt_facts(work, store.load_json(work / 'request.json'), metadata['deadline_epoch'])
        facts += '\nSupervisor activation (not a request to poll repeatedly):\n' + store.json_text(activation)
        facts += 'Return a terminal report for completion/failure activations. Never resubmit scientific work.\n'
    else:
        facts += '\nSupervisor activation:\n' + store.json_text(activation)
    turn_timeout = metadata.get('limits', {}).get('turn_timeout_seconds', store.TURN_TIMEOUT)
    selected = roles.invocation_role(metadata)
    if selected is not None:
        _, role = selected
        tools = ','.join(role['tools'])
        turn_timeout = min(turn_timeout, role['turn_timeout_seconds'])
    args = command(work, metadata['model'], session_id, name, facts, tools=tools)
    args[args.index('--max-time') + 1] = str(min(turn_timeout, remaining))
    prompt = (work / 'instructions' / name).read_text(encoding='utf-8') + '\n\n' + facts
    (turn / 'prompt.txt').write_text(prompt, encoding='utf-8')
    record = {'turn': number, 'session_id': session_id, 'status': 'running',
              'started_at': store.stamp(), 'argv': args, 'cwd': str(work),
              'activation': activation,
              'prompt_path': str(turn / 'prompt.txt'),
              'system_prompt_path': str(work / 'instructions' / 'ROLE.md'),
              'output_path': str(turn / 'output.txt'), 'exit_code': None}
    with roles.reserve(work, metadata, turn / 'invocation.json', session_id) as (call, budget_fd):
        if call is not None:
            record.update(agent_call=call, agent_runtime=metadata['agent_runtime'], agent_role=metadata['agent_role'])
        store.atomic_json(turn / 'invocation.json', record)
        process = None
        try:
            remaining = metadata['deadline_epoch'] - time.time()
            if remaining <= 0:
                raise OSError('Original runner deadline reached before launch')
            with (turn / 'output.txt').open('x', encoding='utf-8') as output:
                inherited = (lock_fd,) if budget_fd is None else (lock_fd, budget_fd)
                process = subprocess.Popen(args, cwd=work, stdout=output, stderr=subprocess.STDOUT,
                                           stdin=subprocess.DEVNULL, start_new_session=True,
                                           env=store.execution_environment(), pass_fds=inherited)
                record['pid'] = process.pid
                store.atomic_json(turn / 'invocation.json', record)
                record['exit_code'] = process.wait(timeout=min(turn_timeout, remaining))
            record['status'] = 'exited' if record['exit_code'] == 0 else 'error'
        except subprocess.TimeoutExpired:
            record['status'] = 'timeout'
            record['error'] = 'Agent invocation timed out; reconcile before explicit resume'
            if process is not None:
                stop_process(process)
                record['exit_code'] = process.returncode
        except (OSError, KeyboardInterrupt) as exc:
            record['status'] = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'error'
            record['error'] = str(exc) or 'Runner interrupted'
            if process is not None:
                stop_process(process)
                record['exit_code'] = process.returncode
        finally:
            record['finished_at'] = store.stamp()
            store.atomic_json(turn / 'invocation.json', record)
    return record


