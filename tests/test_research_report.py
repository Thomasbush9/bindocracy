"""Public evidence reports preserve provenance and never invent scores."""
import json
from pathlib import Path

from bindocracy.agentic.research.report import render


def evidence(work):
    config = {'name': '<script>alert(1)</script>', 'campaign': str(work / 'campaign'),
              'goal': 'Test a documented hypothesis', 'roles': {'lead': {'prompt': 'Lead', 'model': None}},
              'limits': {'max_agent_calls': 8, 'max_tokens': 1000, 'max_gpu_hours': 4,
                         'max_cpu_hours': 20, 'max_roles': 3}}
    state = {'status': 'stopped', 'reason': 'Budget reached', 'summary': '<img src=x onerror=alert(1)>',
             'pending_action': 'owned-job', 'roles': config['roles'],
             'budgets': {'calls': [{'charged_tokens': 300}], 'compute': [{'gpu_hours': 1, 'cpu_hours': 2}]},
             'turns': [{'id': '1', 'role': 'lead', 'status': 'completed',
                        'decision': {'action': 'native', 'rationale': 'Evidence: protocol section 3', 'evidence': ['paper:1']}}],
             'actions': []}
    return config, state


def test_report_escapes_agent_text_and_preserves_pending_work(tmp_path):
    config, state = evidence(tmp_path)
    paths = render(tmp_path, config, state)
    html = Path(paths['REPORT.html']).read_text()
    markdown = Path(paths['REPORT.md']).read_text()
    assert '<script>' not in html and '<img src=x' not in html
    assert '&lt;script&gt;' in html and '&lt;img src=x' in html
    assert 'Outstanding native action' in html and 'owned-job' in html
    assert 'No explicit per-candidate measurements' in html
    assert 'Evidence: protocol section 3' in html and 'paper:1' in markdown
    assert 'Predictions are computational evidence' in html
    assert (tmp_path / 'campaign' / 'campaign.duckdb').as_uri() in html


def test_report_keeps_protocol_and_run_measurements_separate(tmp_path):
    config, state = evidence(tmp_path)
    rows = [{'metric': 'interface_confidence', 'value': value, 'candidate_id': str(index),
             'run_id': run, 'evaluator': 'chosen-evaluator', 'replicate': 0, 'protocol': protocol}
            for index, (run, protocol, value) in enumerate([
                ('run-1', 'a', 0.2), ('run-1', 'a', 0.6), ('run-2', 'b', 0.9)])]
    rows += [{'metric': 'interface_confidence', 'value': float('nan')},
             {'metric': 'interface_confidence', 'value': True}]
    state['actions'] = [{'id': 'results', 'status': 'completed', 'prepared': {'command': ['results']},
                         'result': {'measurements': rows}}]
    render(tmp_path, config, state)
    html = (tmp_path / 'REPORT.html').read_text()
    assert html.count('<figure>') == 2
    assert 'run run-1 · protocol a · n=2' in html
    assert 'run run-2 · protocol b · n=1' in html
    assert 'No explicit per-candidate' not in html


def test_repeated_result_inspection_does_not_inflate_sample_size(tmp_path):
    config, state = evidence(tmp_path)
    row = {'metric': 'chosen_score', 'value': 0.7, 'candidate_id': 'candidate-1',
           'run_id': 'run-1', 'evaluator': 'evaluator', 'replicate': 2, 'protocol': 'a'}
    state['actions'] = [{'result': {'measurements': [dict(row)]}},
                        {'result': {'measurements': [dict(row)]}}]
    render(tmp_path, config, state)
    html = (tmp_path / 'REPORT.html').read_text()
    assert 'protocol a · n=1' in html and 'protocol a · n=2' not in html
    state['actions'][1]['result']['measurements'][0]['value'] = 0.9
    render(tmp_path, config, state)
    html = (tmp_path / 'REPORT.html').read_text()
    assert '1 conflicting measurement identities omitted' in html
    assert '<figure>' not in html


def test_report_is_offline_deterministic_and_preserves_state(tmp_path):
    config, state = evidence(tmp_path)
    source = tmp_path / 'state.json'
    source.write_text(json.dumps(state))
    original = source.read_bytes()
    render(tmp_path, config, state)
    first = (tmp_path / 'REPORT.html').read_bytes(), (tmp_path / 'REPORT.md').read_bytes()
    render(tmp_path, config, state)
    assert source.read_bytes() == original
    assert first == ((tmp_path / 'REPORT.html').read_bytes(), (tmp_path / 'REPORT.md').read_bytes())
