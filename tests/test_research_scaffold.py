"""Agent-first authoring must not require tool qualification or mutate science."""
import json
import shutil
from pathlib import Path

import pytest
import test_agent_scaffold as native
import yaml
from test_agent_scaffold import save, tree_bytes
from typer.testing import CliRunner

from bindocracy.agentic import scaffold, service
from bindocracy.agentic.execution.state import RunnerError
from bindocracy.cli import app

native_project = native.native_project


def unconfigured(native_project):
    root, campaign = native_project
    for path in (root / 'bindocracy.yaml', campaign / 'campaign.yaml'):
        data = yaml.safe_load(path.read_text())
        data['tools'] = {}
        save(path, data)
    shutil.rmtree(root / 'scorers')
    shutil.rmtree(campaign / 'launches')
    return root, campaign


def test_generic_init_and_preview_before_tools_exist(native_project, monkeypatch):
    root, campaign = unconfigured(native_project)
    monkeypatch.chdir(campaign)
    before = tree_bytes(root)
    result = scaffold.initialize()
    selected = yaml.safe_load(result['config'].read_text())
    selected['roles']['collaborator'] = dict(selected['roles']['reviewer'])
    save(result['config'], selected)
    after_init = tree_bytes(root)
    monkeypatch.setattr(shutil, 'which', lambda *a, **k: pytest.fail('Preview probed executable'))
    preview = service.run(result['config'])
    assert preview['workflow'] == 'research-campaign'
    assert all((root / name).read_bytes() == value for name, value in before.items())
    assert tree_bytes(root) == after_init
    assert not (campaign / 'campaign.duckdb').exists()
    assert not list((result['directory'] / 'runs').iterdir())
    assert not (result['directory'] / 'policy.json').exists()


def test_cli_copies_custom_goal_without_changing_source(native_project, tmp_path):
    _, campaign = unconfigured(native_project)
    prompt = tmp_path / 'goal.md'
    prompt.write_text('# GFP\nCompare two defensible hypotheses; no fixed scorer.\n')
    original = prompt.read_bytes()
    cli = CliRunner().invoke(app, ['--json', 'agent', 'init', '--campaign', str(campaign), '--goal', str(prompt)])
    assert cli.exit_code == 0, cli.output
    result = json.loads(cli.stdout)['result']
    assert result['submitted'] is False
    assert (Path(result['directory']) / 'GOAL.md').read_bytes() == original
    assert prompt.read_bytes() == original
    preview = CliRunner().invoke(app, ['--json', 'agent', 'run', '--config', result['config']])
    assert preview.exit_code == 0, preview.output
    assert not list((Path(result['directory']) / 'runs').iterdir())


def test_cli_research_run_reaches_native_catalog_without_model_or_scheduler(native_project, monkeypatch):
    from test_research_runtime import fake_model, response

    from bindocracy.agentic.research import harness

    _, campaign = unconfigured(native_project)
    created = scaffold.initialize(campaign=campaign)
    calls = fake_model(monkeypatch, [
        response(summary='Target evidence and controls returned.'),
        response(summary='Supplied method references require qualification.'),
        response(summary='Local asset readiness remains unverified.'),
        response('native', command=['tools', 'list']),
        response(summary='No registered tools; qualification is the next scientific step.'),
    ])
    monkeypatch.setattr(harness.subprocess, 'Popen',
                        lambda *args, **kwargs: pytest.fail('Offline run launched a subprocess'))
    result = CliRunner().invoke(app, ['--json', 'agent', 'run', '--config', str(created['config']), '--execute'])
    assert result.exit_code == 0, result.output
    run = json.loads(result.stdout)['result']
    assert run['status'] == 'completed' and len(calls) == 5
    assert {call['role'] for call in calls[:3]} == {'target', 'methods', 'tools'}
    assert calls[3]['role'] == 'lead'
    assert calls[-1]['event']['kind'] == 'native-completed'
    assert run['actions'][0]['prepared']['command'] == ['tools', 'list']
    assert run['actions'][0]['status'] == 'completed'
    assert run['budgets']['totals']['gpu_hours'] == 0
    assert Path(run['reports']['REPORT.html']).is_file()
    assert 'Public decision recorded.' in Path(run['conversation_path']).read_text()


@pytest.mark.parametrize('kind', ['file', 'directory', 'symlink'])
def test_research_init_preserves_occupied_destination(native_project, tmp_path, kind):
    _, campaign = unconfigured(native_project)
    destination = tmp_path / 'occupied'
    if kind == 'file':
        destination.write_text('user content')
    elif kind == 'directory':
        destination.mkdir()
        (destination / 'user.md').write_text('user content')
    else:
        destination.symlink_to(tmp_path / 'missing')
    with pytest.raises(RunnerError, match='already exists'):
        scaffold.initialize(campaign=campaign, output=destination)
    if kind == 'file':
        assert destination.read_text() == 'user content'
    elif kind == 'directory':
        assert (destination / 'user.md').read_text() == 'user content'
    else:
        assert destination.is_symlink()


def test_empty_goal_and_adaptive_flags_leave_no_partial_bundle(native_project, tmp_path):
    _, campaign = unconfigured(native_project)
    goal = tmp_path / 'empty.md'
    goal.write_text(' \n')
    with pytest.raises(RunnerError, match='nonempty'):
        scaffold.initialize(campaign=campaign, goal=goal)
    with pytest.raises(RunnerError, match='--workflow adaptive-campaign'):
        scaffold.initialize(campaign=campaign, design='anything')
    assert not (campaign / 'agent').exists()
    assert not list(campaign.glob('.agent-init-*'))


def test_cross_project_reference_rejected_before_publication(native_project, tmp_path):
    root, campaign = native_project
    other = tmp_path / 'other'
    other.mkdir()
    data = yaml.safe_load((root / 'bindocracy.yaml').read_text())
    data['project_dir'] = str(other)
    save(other / 'bindocracy.yaml', data)
    with pytest.raises(RunnerError, match='another project'):
        scaffold.initialize(project=other, campaign=campaign)
    assert not (campaign / 'agent').exists()
