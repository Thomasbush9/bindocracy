"""Offline portability and immutable-runtime checks; never launch an executor."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from bindocracy.agentic.execution import state


@pytest.fixture
def experiment(tmp_path):
    example = Path(__file__).resolve().parents[1] / 'instructions/gfp/campaign.json'
    config = json.loads(example.read_text())
    source = tmp_path / 'external configuration'
    (source / 'assets').mkdir(parents=True)
    for key in ('structure', 'fasta', 'metadata'):
        content = ('Offline target ' + key + '\n').encode()
        (source / config['target'][key]).write_bytes(content)
        config['target'][key + '_sha256'] = hashlib.sha256(content).hexdigest()
    path = source / 'selected.json'
    path.write_text(json.dumps(config))
    return path


def test_external_sources_freeze_without_checkout_or_cwd_prompts(tmp_path, monkeypatch, experiment):
    unrelated = tmp_path / 'unrelated'
    unrelated.mkdir()
    (unrelated / 'PLAN.md').write_text('Untrusted current-directory instructions')
    monkeypatch.chdir(unrelated)
    sources = state.read_sources(experiment)
    config, _ = state.validate_sources(sources)
    assert config == json.loads(experiment.read_text())
    assert sources['PLAN.md'] != (unrelated / 'PLAN.md').read_bytes()
    work = state.workspace_path(tmp_path / 'portable runs' / 'first')
    work.mkdir(mode=0o700, parents=True)
    metadata = state.initialize(work, None, sources)
    experiment.unlink()
    assert state.resume_metadata(work, None) == metadata
    assert metadata['runtime'] == state.runtime_provenance()
    assert 'repo' not in metadata


def test_workspace_rejects_root_relative_files_and_symlink_components(tmp_path):
    file = tmp_path / 'file'
    file.write_text('not a directory')
    directory = tmp_path / 'actual'
    directory.mkdir()
    alias = tmp_path / 'alias'
    alias.symlink_to(directory, target_is_directory=True)
    for path in ('relative', Path('/'), file, alias, alias / 'new-run'):
        with pytest.raises(state.RunnerError):
            state.workspace_path(path)
    candidate = tmp_path / 'anywhere' / 'run'
    assert state.workspace_path(candidate) == candidate
    assert not candidate.exists()


def test_resume_rejects_checkout_metadata_and_changed_runtime(tmp_path, monkeypatch, experiment):
    work = tmp_path / 'run'
    work.mkdir(mode=0o700)
    metadata = state.initialize(work, None, state.read_sources(experiment))
    with monkeypatch.context() as changed:
        changed.setattr(state, 'runtime_provenance', lambda: dict(metadata['runtime'], bindocracy_version='different'))
        with pytest.raises(state.RunnerError, match='installed runtime'):
            state.resume_metadata(work, None)
    state.atomic_json(work / 'runner-metadata.json', dict(metadata, schema_version=1, repo='/old/checkout'))
    with pytest.raises(state.RunnerError, match='checkout-bound'):
        state.resume_metadata(work, None)


def test_project_adapter_still_enforces_snapshot_validation(tmp_path, monkeypatch, experiment):
    from bindocracy.agentic import project

    descriptor = tmp_path / 'project.json'
    descriptor.write_text(json.dumps({'schema_version': 1, 'kind': 'bindocracy-project'}))
    sources = state.read_sources(experiment)
    calls = []

    def prepared(path):
        calls.append(path)
        return sources

    monkeypatch.setattr(project, 'read_sources', prepared)
    assert state.read_sources(descriptor) == sources
    assert calls == [descriptor]
    config = json.loads(sources['campaign.json'])
    sources[config['target']['fasta']] = b'changed target\n'
    with pytest.raises(state.RunnerError, match='SHA-256 mismatch'):
        state.read_sources(descriptor)
