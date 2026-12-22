"""Fast offline tests for evidence selection, presentation, and report safety."""
from __future__ import annotations

import copy
import csv
from html.parser import HTMLParser
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from bindocracy.agentic.execution import report


class Document(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.links = []
        self.ranks = []
        self.bins = []
        self.tags = []
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        attrs = dict(attrs)
        if tag == 'a':
            self.links.append(attrs.get('href', ''))
        if tag == 'circle' and 'data-rank' in attrs:
            self.ranks.append((int(attrs['data-rank']), float(attrs['data-value'])))
        if tag == 'rect' and 'data-count' in attrs:
            self.bins.append((float(attrs['data-low']), float(attrs['data-high']), int(attrs['data-count'])))


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='gfp report tests ')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.work = self.root / 'workspace'
        self.work.mkdir()

    def put_json(self, name, value):
        path = self.work / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding='utf-8')

    def put_csv(self, name, rows):
        fields = ('candidate_id', 'sequence', 'generated_structure_path') if name == 'candidates.csv' else (
            'candidate_id', 'metric', 'replicate', 'value', 'status', 'predicted_structure_path')
        with (self.work / name).open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def score(self, candidate, value, **kwargs):
        return dict(candidate_id=candidate, metric='esmfold2_iptm', replicate='0',
                    value=value, status='ok', **kwargs)

    def fixture(self, values=(0.2, 0.8, 0.5)):
        self.put_json('instructions/campaign.json', {
            'campaign_id': 'GFP fixture', 'candidate_count': len(values),
            'target': {'name': 'GFP', 'description': 'Fixture target'},
            'protocol': {'primary_metric': 'esmfold2_iptm', 'replicate': 0,
                         'rank_direction': 'descending', 'generator': 'fixture'}})
        self.put_json('request.json', {'candidate_count': len(values), 'objective': 'Compare a fixed candidate cohort.'})
        self.put_json('runner-metadata.json', {'run_id': 'fixture', 'started_at': '2026-01-01T00:00:00+00:00'})
        self.put_json('runner-result.json', {'status': 'completed', 'reason': 'Completion contract validated',
                                           'finished_at': '2026-01-01T00:02:00+00:00'})
        self.put_json('state.json', {'status': 'completed', 'phase': 'verified'})
        self.put_csv('candidates.csv', [{'candidate_id': f'c{i}', 'sequence': 'ACDE'} for i in range(len(values))])
        self.put_csv('scores.csv', [self.score(f'c{i}', value) for i, value in enumerate(values)])
        (self.work / 'decisions.jsonl').write_text(json.dumps({
            'decision': 'Keep the fixed cohort', 'rationale': 'No post-hoc replacement'}) + '\n', encoding='utf-8')
        (self.work / 'conversation.jsonl').write_text(json.dumps({
            'role': 'assistant', 'type': 'text', 'text': 'Public completion summary', 'turn': '000001'}) + '\n', encoding='utf-8')
        (self.work / 'conversation.md').write_text('Full public summary\n', encoding='utf-8')
        (self.work / 'REPORT.md').write_text('# Fixture scientific report\n\nBinding was not tested.\n', encoding='utf-8')

    def render(self, output=None):
        path = report.generate_report(self.work, output)
        return path.read_text(encoding='utf-8')

    def test_normal_histogram_rank_and_inputs_unchanged(self):
        self.fixture()
        before = {path: path.read_bytes() for path in self.work.rglob('*') if path.is_file()}
        text = self.render()
        document = Document(text)
        self.assertEqual(document.ranks, [(1, 0.8), (2, 0.5), (3, 0.2)])
        self.assertEqual([item[2] for item in document.bins], [1, 2])
        self.assertEqual(document.bins[0][0], 0.2)
        self.assertEqual(document.bins[-1][1], 0.8)
        self.assertIn('Completed · recorded runner validation', text)
        self.assertIn('Binding was not tested.', text)
        for path, value in before.items():
            self.assertEqual(path.read_bytes(), value)
        self.assertNotIn('script', document.tags)
        self.assertNotIn('link', document.tags)
        self.assertTrue(all(not link.startswith(('http:', 'https:', '//', 'javascript:')) for link in document.links))

    def test_constant_single_and_empty_scores(self):
        for values, counts in (((0.4, 0.4, 0.4), [3]), ((0.7,), [1]), ((), [])):
            with self.subTest(values=values):
                self.fixture(values)
                text = self.render()
                document = Document(text)
                self.assertEqual([row[2] for row in document.bins], counts)
                self.assertEqual([row[1] for row in document.ranks], list(values))
                self.assertNotIn('nan', ' '.join(str(row) for row in document.bins + document.ranks).lower())
                if not values:
                    self.assertIn('No values have been imputed', text)

    def test_nonfinite_failed_mixed_metric_and_replicate(self):
        self.fixture(tuple(range(8)))
        rows = [self.score('c0', '0.75'), self.score('c1', 'NaN'), self.score('c2', 'inf'),
                self.score('c3', '-inf'), self.score('c4', 'not numeric'), self.score('c5', '0.99'),
                self.score('c6', '0.98'), self.score('c7', '0.97')]
        rows[5]['status'] = 'failed'
        rows[6]['metric'] = 'other_metric'
        rows[7]['replicate'] = '1'
        self.put_csv('scores.csv', rows)
        text = self.render()
        document = Document(text)
        self.assertEqual(document.ranks, [(1, 0.75)])
        self.assertEqual(sum(row[2] for row in document.bins), 1)
        self.assertIn('nonfinite or invalid value: 4', text)
        self.assertIn('unsuccessful status: 1', text)
        self.assertIn('other metric: 1', text)
        self.assertIn('other replicate: 1', text)
        self.assertIn('<strong>7</strong><span>Missing eligible scores', text)
        self.assertIn('<strong>5</strong><span>Invalid / failed primary rows', text)

    def test_duplicate_scores_and_outside_cohort_not_ranked(self):
        candidates = [{'candidate_id': 'a'}, {'candidate_id': 'b'}]
        rows = [self.score('a', 0.2), self.score('a', 0.8), self.score('b', 0.4), self.score('outside', 0.9)]
        before = copy.deepcopy((rows, candidates))
        data = report._score_data(rows, candidates, 'esmfold2_iptm', '0')
        self.assertEqual([item['candidate_id'] for item in data['ranked']], ['b'])
        self.assertEqual(data['excluded'], {'outside candidate cohort': 1, 'duplicate primary score': 2})
        self.assertEqual(data['missing'], 1)
        self.assertEqual((rows, candidates), before)

    def test_recorded_ascending_direction(self):
        rows = [self.score('a', 0.8), self.score('b', 0.2)]
        data = report._score_data(rows, None, 'esmfold2_iptm', '0', 'ascending')
        self.assertEqual([item['value'] for item in data['ranked']], [0.2, 0.8])
        self.assertIsNone(data['missing'])

    def test_missing_and_partial_data_cannot_claim_completion(self):
        self.put_json('state.json', {'status': 'completed'})
        (self.work / 'runner-result.json').write_text('{"status":', encoding='utf-8')
        (self.work / 'decisions.jsonl').write_text('{"decision":"Retained decision"}\n{"partial":\n[]\n', encoding='utf-8')
        (self.work / 'conversation.jsonl').write_text(
            '{"role":"assistant","type":"text","text":"Retained public text"}\n{', encoding='utf-8')
        text = self.render()
        self.assertIn('Unknown · no runner completion receipt', text)
        self.assertNotIn('Completed · recorded runner validation', text)
        self.assertIn('Retained decision', text)
        self.assertIn('Retained public text', text)
        self.assertIn('2 malformed/non-object JSONL record(s) skipped', text)
        self.assertIn('Missing input: scores.csv', text)
        self.assertIn('<strong>Unknown</strong><span>Generated', text)

    def test_failed_and_pre_submission_runs_render_without_scores(self):
        for status in ('failed', 'blocked', 'running'):
            with self.subTest(status=status):
                self.put_json('runner-result.json', {'status': status, 'reason': 'Recorded fixture stop'})
                text = self.render()
                self.assertIn('Recorded fixture stop', text)
                self.assertNotIn('Completed · recorded runner validation', text)
                self.assertIn('No eligible candidates to rank', text)

    def test_hostile_text_markdown_and_private_payloads(self):
        self.fixture((0.5,))
        attack = '<script>alert("owned")</script><img src="https://evil.invalid/asset">'
        self.put_json('request.json', {'objective': attack + ' api_key=DO_NOT_PUBLISH'})
        self.put_json('instructions/campaign.json', {'campaign_id': attack, 'protocol': {'primary_metric': 'esmfold2_iptm'}})
        (self.work / 'REPORT.md').write_text(attack + '\n[bad](javascript:alert(1))\n', encoding='utf-8')
        events = [
            {'role': 'assistant', 'type': 'text', 'text': attack},
            {'role': 'assistant', 'type': 'thinking', 'text': 'PRIVATE_REASONING'},
            {'role': 'assistant', 'type': 'text', 'channel': 'analysis', 'text': 'PRIVATE_CHANNEL'},
            {'role': 'assistant', 'type': 'toolCall', 'arguments': {'secret': 'PRIVATE_TOOL_PAYLOAD'}},
            {'role': 'toolResult', 'type': 'text', 'text': 'PRIVATE_TOOL_RESULT'},
        ]
        (self.work / 'conversation.jsonl').write_text(''.join(json.dumps(event) + '\n' for event in events), encoding='utf-8')
        native = self.work / 'history/sessions/native.jsonl'
        native.parent.mkdir(parents=True)
        native.write_text('NATIVE_JOURNAL_SECRET', encoding='utf-8')
        text = self.render()
        document = Document(text)
        self.assertIn('&lt;script&gt;', text)
        self.assertNotIn('script', document.tags)
        self.assertNotIn('img', document.tags)
        self.assertNotIn('DO_NOT_PUBLISH', text)
        for token in ('PRIVATE_REASONING', 'PRIVATE_CHANNEL', 'PRIVATE_TOOL_PAYLOAD', 'PRIVATE_TOOL_RESULT', 'NATIVE_JOURNAL_SECRET'):
            self.assertNotIn(token, text)
        self.assertFalse(any('javascript:' in link or 'evil.invalid' in link for link in document.links))

    def test_artifact_links_reject_remote_traversal_symlinks_and_native_files(self):
        self.fixture((0.5,))
        structure = self.work / 'project/structure #1.cif'
        structure.parent.mkdir()
        structure.write_text('structure', encoding='utf-8')
        outside = self.root / 'outside.cif'
        outside.write_text('outside', encoding='utf-8')
        (self.work / 'project/escape.cif').symlink_to(outside)
        output = self.work / 'REPORT.html'
        safe = report._safe_link(self.work, output, 'project/structure #1.cif', 'Structure')
        # A literal # in a path is conservatively refused rather than treated as a fragment.
        self.assertNotIn('href=', safe)
        normal = self.work / 'project/structure one.cif'
        normal.write_text('structure', encoding='utf-8')
        self.assertIn('href="project/structure%20one.cif"', report._safe_link(self.work, output, str(normal), 'Structure'))
        for value in ('https://evil.invalid/a.pdb', 'javascript:alert(1)', '//evil.invalid/a.cif',
                      '../outside.cif', 'project/escape.cif', 'project/missing.cif', 'history/sessions/native.jsonl',
                      'file:///etc/passwd', 'project/a.cif?token=secret', 'project/a.cif\n'):
            with self.subTest(value=value):
                self.assertNotIn('href=', report._safe_link(self.work, output, value, '<structure>'))
        self.put_csv('scores.csv', [self.score('c0', 0.5, predicted_structure_path='javascript:alert(1)')])
        text = self.render()
        self.assertIn('Predicted complex (unavailable or unsafe)', text)
        self.assertNotIn('href="javascript:', text)

    def test_new_and_legacy_monitor_receipts_and_activation_reasons(self):
        self.fixture((0.5,))
        self.put_json('history/turns/000001/invocation.json', {
            'started_at': '2026-01-01T00:00:00Z', 'finished_at': '2026-01-01T00:00:03Z',
            'status': 'exited', 'exit_code': 0, 'activation': {'kind': 'final', 'reason': 'Verified completion'},
            'argv': ['--api-key', 'PRIVATE_ARGUMENT']})
        self.put_json('history/observations/000001.json', {
            'sequence': 1, 'started_at': '2026-01-01T00:00:04Z', 'finished_at': '2026-01-01T00:00:05Z',
            'kind': 'pending', 'reason': 'Controller still active', 'exit_code': 0,
            'result': {'state': 'RUNNING'}, 'stderr': 'DO_NOT_EMBED_STDERR'})
        self.put_json('evidence/observation-0002.json', {
            'started': '2026-01-01T00:01:00Z', 'ended': '2026-01-01T00:01:02Z', 'exit_code': 0,
            'stdout': json.dumps({'ok': True, 'result': {'state': 'COMPLETED'}})})
        text = self.render()
        self.assertIn('1 recorded agent invocation(s) · 2 observation receipt(s)', text)
        for value in ('Verified completion', 'Controller still active', 'RUNNING', 'COMPLETED', '3.0 s', '2.0 s'):
            self.assertIn(value, text)
        self.assertNotIn('PRIVATE_ARGUMENT', text)
        self.assertNotIn('DO_NOT_EMBED_STDERR', text)

    def test_legacy_observation_time_and_returncode_are_not_lost(self):
        self.fixture((0.5,))
        self.put_json('evidence/observation-0001.json', {
            'observed_at': '2026-01-01T00:01:04Z', 'returncode': 7,
            'stdout': '{}'})
        text = self.render()
        self.assertIn('2026-01-01T00:01:04Z', text)
        self.assertIn('Observation exit 7', text)
        self.assertIn('1 read-only status observations', text)

    def test_public_excerpts_bounded_with_full_history_links(self):
        self.fixture((0.5,))
        records = [{'role': 'assistant', 'type': 'text', 'text': f'public-message-{index:02d} ' + 'x' * 2000}
                   for index in range(12)]
        (self.work / 'conversation.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in records), encoding='utf-8')
        text = self.render()
        self.assertIn('Latest 8 of 12 public assistant text messages', text)
        self.assertNotIn('public-message-00', text)
        self.assertIn('public-message-11', text)
        self.assertIn('excerpt truncated', text)
        self.assertIn('conversation.jsonl', Document(text).links)
        self.assertIn('conversation.md', Document(text).links)
        self.assertLess(len(text), 40000)

    def test_sources_and_existing_report_survive_failed_atomic_write(self):
        self.fixture()
        original = self.render()
        with patch.object(report.os, 'replace', side_effect=OSError('fixture failure')):
            with self.assertRaises(OSError):
                report.generate_report(self.work)
        self.assertEqual((self.work / 'REPORT.html').read_text(encoding='utf-8'), original)
        self.assertEqual(list(self.work.glob('.REPORT.html.*.tmp')), [])
        before = (self.work / 'scores.csv').read_bytes()
        with self.assertRaises(ValueError):
            report.generate_report(self.work, self.work / 'scores.csv')
        self.assertEqual((self.work / 'scores.csv').read_bytes(), before)

    def test_external_output_uses_relative_workspace_links(self):
        self.fixture()
        output = self.root / 'presentation' / 'report.html'
        text = self.render(output)
        self.assertIn('../workspace/scores.csv', Document(text).links)
        self.assertEqual(output.read_text(encoding='utf-8'), text)
        self.assertEqual(self.render(output), text)

    def test_symlinked_sources_are_not_read_or_linked(self):
        outside = self.root / 'private.json'
        outside.write_text('{"status":"completed","reason":"SECRET_OUTSIDE"}', encoding='utf-8')
        (self.work / 'runner-result.json').symlink_to(outside)
        (self.work / 'conversation.jsonl').symlink_to(outside)
        text = self.render()
        self.assertIn('Refused workspace-external input', text)
        self.assertNotIn('SECRET_OUTSIDE', text)
        self.assertNotIn('Completed · recorded runner validation', text)
        self.assertNotIn('conversation.jsonl', Document(text).links)


if __name__ == '__main__':
    unittest.main()
