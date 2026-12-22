"""Public run lifecycle: admission, saved-state inspection and offline reporting."""
from __future__ import annotations

import os
import shutil
import signal
import uuid
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import yaml

from bindocracy.agentic.bundle import bundle, launcher, roles
from bindocracy.agentic.execution import state as store

_FILES = {
    'adaptive-campaign': ('campaign.json', 'campaign-metadata.json', 'campaign-state.json', 'campaign-result.json'),
    'document-relay': ('config.json', 'run-metadata.json', 'run-state.json', 'run-result.json'),
}


def _research_config(path: Path) -> bool:
    """Only select the engine here; its strict loader validates the complete document."""
    try:
        value = yaml.load(path.read_text(encoding='utf-8'), Loader=bundle._Loader)
    except yaml.YAMLError as error:
        raise store.RunnerError(f'Invalid run YAML: {error}') from error
    return (isinstance(value, dict) and isinstance(value.get('workflow'), dict)
            and value['workflow'].get('kind') == 'research-campaign')


def _research_run(path: Path) -> bool:
    return os.path.lexists(path.expanduser().absolute() / 'research-metadata.json')


def _workspace(path: Path) -> Path:
    return store.workspace_path(str(path.expanduser().absolute()))


def _saved(path: Path) -> tuple[Path, str, dict]:
    work = _workspace(path)
    bundle.require(work.is_dir(), f'Agent run directory does not exist: {work}')
    snapshot = bundle.verify(work)
    runtime = roles.load(work)
    bundle.require(runtime is not None, 'Missing saved role configuration')
    return work, snapshot['workflow'], runtime


def _read(work: Path, name: str, *, optional: bool = False) -> dict | None:
    path = store.contained(work, name)
    if optional and not path.exists():
        return None
    value = store.load_json(path)
    bundle.require(isinstance(value, dict), f'Invalid saved object: {name}')
    return value


def _deliverables(work: Path) -> dict[str, str]:
    return {name: str(work / name) for name in ('REPORT.html', 'REPORT.md', 'conversation.md', 'conversation.jsonl')
            if (work / name).is_file()}


def _outcome(work: Path, kind: str, action: str, code: int) -> dict:
    return {'action': action, 'run': str(work), 'workflow': kind, 'exit_code': code,
            'result': _read(work, _FILES[kind][3]), 'deliverables': _deliverables(work)}


def _executables(kind: str) -> None:
    for executable in (('omp',) if kind == 'document-relay' else ('omp', 'bindocracy')):
        bundle.require(shutil.which(executable, path=store.execution_environment()['PATH']) is not None,
                       f'Required executable is not installed: {executable}')


@contextmanager
def _execution_context():
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'Received signal {signum}')

    previous_signal = signal.signal(signal.SIGTERM, interrupted)
    previous_umask = os.umask(0o077)
    try:
        yield
    finally:
        os.umask(previous_umask)
        signal.signal(signal.SIGTERM, previous_signal)


def run(config: Path, *, execute: bool = False, work: Path | None = None,
        on_started: Callable[[Path], None] | None = None) -> dict:
    """Prepare editable inputs once. Only explicit execution creates a fresh run."""
    if _research_config(config.expanduser().absolute()):
        from bindocracy.agentic.research import runtime
        with _execution_context() if execute else nullcontext():
            return runtime.run(config, execute=execute, work=work, on_started=on_started)
    selected = bundle.load(config.expanduser().absolute())
    kind, runtime = selected.spec['workflow']['kind'], selected.runtime
    prepared = launcher.prepare(selected)
    automatic = work is None
    runs_root = selected.path.parent / 'runs'
    if automatic:
        bundle.require(not runs_root.is_symlink(), f'Run storage must not be a symlink: {runs_root}')
        identifier = datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:8]
        work = runs_root / identifier
    work = _workspace(work)
    bundle.require(not work.exists(), 'Workspace exists; choose a fresh path or explicitly resume')
    if not execute:
        result = launcher.preview_data(work, kind, runtime, prepared[0], prepared)
        result.update(config=str(selected.path), runs_root=str(runs_root), tentative_run_path=automatic)
        return result
    _executables(kind)
    storage, workflow, _ = launcher.engine(kind)
    with _execution_context():
        work.mkdir(parents=True, mode=0o700)
        with storage.lock(work) as descriptor:
            roles.install(work, runtime, selected.files)
            bundle.seal(work, selected)
            metadata = (storage.initialize(work, prepared) if kind == 'document-relay'
                        else storage.initialize(work, prepared, None))
            if on_started is not None:
                on_started(work)
            code = workflow.run(work, metadata, descriptor)
    return _outcome(work, kind, 'run', code)


def resume(run: Path, *, execute: bool = False, max_tokens: int | None = None) -> dict:
    """Continue saved work; token increases require explicit operator authorization."""
    if _research_run(run):
        from bindocracy.agentic.research import runtime
        with _execution_context() if execute else nullcontext():
            return runtime.resume(run, execute=execute, max_tokens=max_tokens)
    bundle.require(max_tokens is None, 'Token allowance amendments require a research campaign')
    work, kind, runtime = _saved(run)
    bundle.require(kind == 'adaptive-campaign', 'Document relay cannot resume; use a fresh workspace')
    storage, workflow, _ = launcher.engine(kind)
    metadata = storage.verify(work, read_only=True)
    state = _read(work, 'campaign-state.json')
    storage.verify_records(work, state)
    config = _read(work, 'campaign.json')
    if not execute:
        result = launcher.preview_data(work, kind, runtime, config, metadata=metadata)
        result.update(run=str(work), state=state, agent_calls=len(roles.read_budget(work)['calls']))
        return result
    with _execution_context(), storage.lock(work) as descriptor:
        bundle.verify(work)
        metadata = storage.verify(work)
        storage.verify_records(work, _read(work, 'campaign-state.json'))
        state = _read(work, 'campaign-state.json')
        if state['status'] in workflow.TERMINAL:
            return _outcome(work, kind, 'resume', 0)
        _executables(kind)
        code = workflow.run(work, metadata, descriptor)
    return _outcome(work, kind, 'resume', code)


def status(run: Path) -> dict:
    """Inspect last saved evidence, even while an activation holds the execution locks."""
    if _research_run(run):
        from bindocracy.agentic.research import runtime
        return runtime.status(run)
    work, kind, runtime = _saved(run)
    _, metadata_name, state_name, result_name = _FILES[kind]
    metadata = _read(work, metadata_name, optional=True)
    state = _read(work, state_name, optional=True)
    result = _read(work, result_name, optional=True)
    ledger = roles.read_budget(work)
    saved = [work / name for name in (metadata_name, state_name, result_name, 'agent-budget.json')
             if (work / name).is_file()]
    value = {'action': 'status', 'run': str(work), 'workflow': kind, 'name': runtime['name'],
             'status': state.get('status', 'unknown') if state else 'initialization-incomplete',
             'reason': state.get('reason') if state else 'No workflow state has been saved',
             'bindings': runtime['bindings'], 'agent_calls': len(ledger['calls']),
             'call_limit': ledger['max_agent_calls'], 'state': state, 'last_result': result,
             'last_saved_at': store.stamp(max(path.stat().st_mtime for path in saved)),
             'deadline_epoch': metadata.get('deadline_epoch') if metadata else None,
             'deliverables': _deliverables(work), 'writes': False, 'live_probe': False,
             'note': 'Last saved state only; no model or scheduler was contacted.'}
    if kind == 'adaptive-campaign' and state is not None:
        from bindocracy.agentic.campaign import workspace
        config = _read(work, 'campaign.json')
        candidates, hours = workspace.totals(state, config)
        value.update(reserved_new_candidates=candidates, reserved_gpu_hours=hours)
    return value


def report(run: Path) -> dict:
    """Rebuild public histories and HTML solely from the frozen run evidence."""
    if _research_run(run):
        from bindocracy.agentic.research import runtime
        return runtime.report(run)
    work, kind, _ = _saved(run)
    storage, _, renderer = launcher.engine(kind)
    with storage.lock(work):
        bundle.verify(work)
        roles.verify_budget(work)
        if kind == 'adaptive-campaign':
            from bindocracy.agentic.campaign import history
            storage.verify(work)
            state = _read(work, 'campaign-state.json')
            storage.verify_records(work, state)
            warnings = history.export(work, state)
        else:
            from bindocracy.agentic.document import history
            metadata = _read(work, 'run-metadata.json')
            storage.verify(work, metadata['sha256'])
            warnings = history.collect(work, _read(work, 'run-state.json')['phases'])
        result_name = _FILES[kind][3]
        result = _read(work, result_name, optional=True)
        if result is not None:
            result['history_warnings'] = warnings
            store.atomic_json(work / result_name, result)
        renderer.generate_report(work)
    return {'action': 'report', 'run': str(work), 'workflow': kind,
            'deliverables': _deliverables(work), 'history_warnings': warnings,
            'model_calls': 0, 'jobs_submitted': 0}
