"""Public evidence reports preserve provenance and never invent scores."""
import json
from pathlib import Path

from markdown_it import MarkdownIt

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
    assert '<script>' not in markdown and '<img src=x' not in markdown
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
    paths = render(tmp_path, config, state)
    first = {name: Path(path).read_bytes() for name, path in paths.items()}
    render(tmp_path, config, state)
    assert source.read_bytes() == original
    assert first == {name: Path(path).read_bytes() for name, path in paths.items()}


def test_report_links_native_accounting_with_ledger_amendments_and_public_escaping(tmp_path):
    config, state = evidence(tmp_path)
    role = '<img src=x>|review'
    state['turns'][0].update(role=role, session_id='s')
    state['budgets']['limits'] = {**config['limits'], 'max_tokens': 2000}
    state['budget_amendments'] = [
        {'timestamp': 'saved', 'previous_max_tokens': 1000, 'max_tokens': 2000}]
    directory = tmp_path / 'history' / 'sessions'
    directory.mkdir(parents=True)
    (directory / 's.jsonl').write_text('\n'.join(json.dumps(row) for row in [
        {'type': 'session', 'id': 's'},
        {'type': 'message', 'id': 'm', 'message': {
            'role': 'assistant', 'model': '<script>model</script>', 'provider': 'provider',
            'content': [{'type': 'thinking', 'thinking': 'PRIVATE-THOUGHT'}],
            'usage': {'input': 10, 'output': 5, 'cacheRead': 20, 'cacheWrite': 30,
                      'totalTokens': 65, 'cost': {'total': 0.125}}}},
    ]))
    paths = render(tmp_path, config, state)
    html = Path(paths['REPORT.html']).read_text()
    markdown = Path(paths['REPORT.md']).read_text()
    accounting = json.loads(Path(paths['TOKEN-USAGE.json']).read_text())
    assert accounting['totals']['tokens']['totalTokens'] == 65
    assert accounting['ledger']['charged_tokens'] == 300
    assert accounting['budget']['effective_max_tokens'] == 2000
    for content in (html, markdown):
        assert 'TOKEN-USAGE.json' in content and 'TOKEN-USAGE.md' in content
        assert 'Cache read' in content and 'Cache write' in content
        assert 'previous_max_tokens' in content and '2000' in content
        assert 'Unsettled reservations remain charged' in content
        assert 'external operator' in content
        assert 'PRIVATE-THOUGHT' not in content
    # Raw JSON is safe in indented code blocks; check rendered Markdown, not source spelling.
    rendered_markdown = MarkdownIt('commonmark', {'html': True}).enable('table').render(markdown)
    assert '<img src=x>' not in html and '<img src=x>' not in rendered_markdown
    assert '&lt;img src=x&gt;' in html
    assert '\\|review' in markdown
    assert 'USD' in html and 'not a provider invoice' in html


def test_checkpoint_output_reads_each_journal_once_without_touching_live_reports(tmp_path, monkeypatch):
    work = tmp_path / 'work'
    work.mkdir()
    config, state = evidence(work)
    state['status'] = 'running'
    state['turns'] = [{'id': str(index), 'role': 'lead', 'session_id': f's{index}'}
                      for index in range(5)]
    directory = work / 'history' / 'sessions'
    directory.mkdir(parents=True)
    journals = []
    for index in range(5):
        path = directory / f's{index}.jsonl'
        path.write_text('\n'.join(json.dumps(row) for row in [
            {'type': 'title', 'title': 'private title'}, {'type': 'session', 'id': f's{index}'},
            {'type': 'message', 'id': 'same-id-valid-in-different-sessions', 'message': {
                'role': 'assistant', 'usage': {'input': 1, 'output': 2, 'cacheRead': 3,
                                             'cacheWrite': 4, 'totalTokens': 10}}},
        ]))
        journals.append(path)
    live_reports = ('REPORT.html', 'REPORT.md', 'TOKEN-USAGE.json', 'TOKEN-USAGE.md')
    for name in live_reports:
        (work / name).write_text('live controller owns this output')
    state_path = work / 'state.json'
    state_path.write_text(json.dumps(state))
    original_state = state_path.read_bytes()
    opens = dict.fromkeys(journals, 0)
    original_open = Path.open
    def tracking_open(path, *args, **kwargs):
        if path in opens:
            opens[path] += 1
        return original_open(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', tracking_open)
    output = tmp_path / 'preview'
    paths = render(work, config, state, output=output)
    assert all(count == 1 for count in opens.values())
    assert all(Path(path).parent == output for path in paths.values())
    assert all((work / name).read_text() == 'live controller owns this output' for name in live_reports)
    assert state_path.read_bytes() == original_state
    data = json.loads(Path(paths['TOKEN-USAGE.json']).read_text())
    assert data['totals']['tokens']['totalTokens'] == 50
    assert data['checkpoint']['unfinished']
    for name in ('REPORT.html', 'REPORT.md', 'TOKEN-USAGE.md'):
        assert 'Unfinished checkpoint' in Path(paths[name]).read_text()
    assert state_path.as_uri() in Path(paths['REPORT.html']).read_text()
