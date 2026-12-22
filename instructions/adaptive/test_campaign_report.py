"""Deterministic, offline tests for public cross-round reporting."""
from __future__ import annotations

from html.parser import HTMLParser
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


from bindocracy.agentic.campaign import report


class Document(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.tags = []
        self.links = []
        self.points = []
        self.coordinates = []
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        self.tags.append(tag)
        if tag == 'a':
            self.links.append(attrs['href'])
        if tag == 'circle' and 'data-score' in attrs:
            self.points.append((float(attrs['data-score']), int(attrs['data-count'])))
        if tag in ('circle', 'line', 'text'):
            self.coordinates.extend(float(value) for name, value in attrs.items()
                                    if name in ('x', 'y', 'x1', 'x2', 'y1', 'y2', 'cx', 'cy', 'r'))


class CampaignReportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='adaptive report ')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.work = self.root / 'campaign'
        self.work.mkdir()

    def put(self, name, value):
        path = self.work / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding='utf-8')

    def export(self, name, content='Public export'):
        path = self.work / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding='utf-8')

    def evaluation(self, label, values):
        finite = [value for value in values if value is not None and math.isfinite(value)]
        candidates = [{'candidate_id': f'{label}-{index}', 'score': value,
                       'passed': value is not None and math.isfinite(value),
                       'qualifies': value is not None and math.isfinite(value) and value > 0.8,
                       'reasons': [] if value is not None else ['missing_score']}
                      for index, value in enumerate(values)]
        return dict(schema_version=1, label=label, metric='esmfold2_iptm', threshold=0.8,
                    candidate_count=len(values), scored_count=len(finite), passed_count=len(finite),
                    qualifying_count=sum(candidate['qualifies'] for candidate in candidates),
                    goal_reached=any(candidate['qualifies'] for candidate in candidates),
                    best_score=max(finite) if finite else None, median_score=None,
                    candidates=candidates, exclusions={'missing_score': values.count(None)},
                    parameters={'binder_length': 80, 'recycle_strategy': 'thinking_medium', 'seed_base': 7},
                    provenance={'public': True})

    def fixture(self, baseline=(0.2, 0.8), new=(0.7, 0.9)):
        self.put('campaign.json', dict(campaign_id='Fixture campaign',
            objective=dict(metric='esmfold2_iptm', replicate=0, operator='>', threshold=0.8,
                           minimum_qualifying_candidates=1),
            filters=dict(canonical_sequence=True, require_expected_length=True,
                         deduplicate_sequences=True, score_range=[0, 1]),
            budget=dict(max_rounds=3, max_new_candidates=60, max_reserved_gpu_hours=12,
                        max_planner_calls=4, max_elapsed_seconds=86400)))
        self.put('experiment.json', {'target': {'name': 'Fixture target'}})
        self.put('campaign-metadata.json', {'started_at': '2026-01-01', 'deadline_epoch': 1234567})
        self.round = dict(index=1, work='rounds/001', status='completed', reserved_candidates=20,
                          reserved_gpu_hours=4, proposal_path='analyses/001/proposal.json',
                          evaluation_path='rounds/001/evaluation.json')
        self.analysis = dict(index=1, work='analyses/001', status='completed', reviewed_after=0,
                             proposal_path='analyses/001/proposal.json', event={'kind': 'proposal', 'reason': 'Accepted'})
        self.state = dict(status='completed', reason='Goal reached', rounds=[self.round], analyses=[self.analysis])
        self.put('campaign-state.json', self.state)
        self.put('campaign-result.json', dict(status='completed', reason='Goal reached', finished_at='2026-01-02',
                                             reserved_new_candidates=20, reserved_gpu_hours=4))
        self.put('baseline/evaluation.json', self.evaluation('baseline', baseline))
        self.put('rounds/001/evaluation.json', self.evaluation('round-001', new))
        self.proposal = dict(schema_version=1, action='run', observation='Baseline has no strict hit.',
                             hypothesis='Length can change the score distribution.', rationale='Keep scoring fixed.',
                             expected_outcome='One valid candidate above the objective.',
                             evidence=['baseline/evaluation.json'],
                             parameters={'binder_length': 80, 'recycle_strategy': 'thinking_medium', 'seed_base': 7})
        self.put('analyses/001/proposal.json', self.proposal)
        for prefix in ('', 'baseline/', 'rounds/001/', 'analyses/001/'):
            self.export(prefix + 'conversation.md', 'Public transcript, never embedded verbatim.')
            self.export(prefix + 'conversation.jsonl', '{"text":"Public transcript"}\n')
        for prefix in ('baseline/', 'rounds/001/'):
            self.export(prefix + 'REPORT.html', '<html>Individual report</html>')
            self.export(prefix + 'REPORT.md', '# Individual report')

    def render(self):
        path = report.generate_report(self.work)
        self.assertEqual(path, self.work / 'REPORT.html')
        text = path.read_text(encoding='utf-8')
        return text, (self.work / 'REPORT.md').read_text(encoding='utf-8'), Document(text)

    def test_comparison_hypotheses_reservations_and_public_links(self):
        self.fixture()
        before = {path: path.read_bytes() for path in self.work.rglob('*') if path.is_file()}
        text, markdown, document = self.render()
        self.assertEqual(document.points, [(0.2, 1), (0.8, 1), (0.7, 1), (0.9, 1)])
        self.assertIn('strict &gt; 0.8', text)
        self.assertIn('Objective supported by normalized candidate evidence: Round 001.', text)
        self.assertIn('Observed after: Round 001; status completed; finite scores 2; passed 2; qualifying 1;', text)
        self.assertIn('Length can change the score distribution.', text)
        self.assertIn('NOT actual GPU accounting', text)
        self.assertIn('not refunded', text)
        self.assertIn('Goal reached', markdown)
        self.assertIn('Median finite', markdown)
        for path in ('baseline/REPORT.html', 'rounds/001/REPORT.md', 'baseline/evaluation.json',
                     'conversation.md', 'conversation.jsonl', 'analyses/001/conversation.md',
                     'rounds/001/conversation.jsonl'):
            self.assertIn(path, document.links)
        self.assertNotIn('Public transcript, never embedded verbatim.', text)
        self.assertNotIn('script', document.tags)
        self.assertNotIn('link', document.tags)
        for path, content in before.items():
            self.assertEqual(path.read_bytes(), content)

    def test_threshold_equality_and_excluded_high_score_do_not_qualify(self):
        self.fixture(baseline=(0.8,), new=(0.8, 0.99))
        evaluation = self.evaluation('round-001', (0.8, 0.99))
        evaluation['candidates'][0]['qualifies'] = True
        evaluation['candidates'][1].update(passed=False, qualifies=False, reasons=['duplicate_sequence'])
        evaluation.update(passed_count=1, qualifying_count=0, exclusions={'duplicate_sequence': 1})
        self.put('rounds/001/evaluation.json', evaluation)
        text, _, _ = self.render()
        self.assertIn('No cohort currently supplies enough readable qualifying evidence', text)
        self.assertIn('passed 1; qualifying 0; best 0.99', text)
        self.assertIn('duplicate_sequence', text)

    def test_failed_missing_and_malformed_partial_data(self):
        self.fixture()
        (self.work / 'campaign-result.json').unlink()
        self.round.update(status='failed')
        self.state.update(status='stopped', reason='Pipeline deadline exceeded')
        self.put('campaign-state.json', self.state)
        self.export('rounds/001/evaluation.json', '{partial')
        self.export('analyses/002/proposal.json', '{partial')
        self.put('rounds/002/evaluation.json', self.evaluation('round-002', ()))
        text, markdown, document = self.render()
        self.assertIn('Pipeline deadline exceeded', text)
        self.assertIn('status failed; finite scores Unavailable', text)
        self.assertIn('malformed JSON', text)
        self.assertIn('Partial / unrecorded', text)
        self.assertIn('Analysis 002', markdown)
        self.assertIn('No associated round outcome is available', text)
        self.assertEqual(document.points, [(0.2, 1), (0.8, 1)])
        self.assertIn('Worst-case GPU hours reserved</td><td>Unavailable', text)

    def test_empty_campaign_and_wrong_json_shapes(self):
        self.put('campaign-state.json', {'rounds': 'wrong', 'analyses': [None, {'index': -1}]})
        self.put('baseline/evaluation.json', [])
        self.put('campaign.json', {'objective': [], 'filters': 'wrong', 'budget': []})
        text, _, document = self.render()
        self.assertIn('No finite comparable scores', text)
        self.assertIn('expected a JSON object', text)
        self.assertFalse(document.points)

    def test_constant_single_and_empty_distributions(self):
        for baseline, new in (((0.8, 0.8, 0.8), (0.8,)), ((0.4,), ()), ((), ())):
            with self.subTest(baseline=baseline, new=new):
                self.fixture(baseline=baseline, new=new)
                text, _, document = self.render()
                self.assertTrue(all(math.isfinite(value) for value in document.coordinates))
                self.assertEqual(sum(count for _, count in document.points), len(baseline) + len(new))
                if baseline == (0.8, 0.8, 0.8):
                    self.assertIn((0.8, 3), document.points)
                if not baseline and not new:
                    self.assertIn('No finite comparable scores', text)

    def test_nonfinite_and_extreme_finite_scores(self):
        self.fixture(baseline=(None, float('nan'), float('inf'), -float('inf'), 0.3),
                     new=(1.7e308, 1.7e308))
        text, _, document = self.render()
        self.assertIn('ignored 3 malformed or nonfinite', text)
        self.assertTrue(all(math.isfinite(value) for value in document.coordinates))
        self.assertTrue(all(math.isfinite(value) for value, _ in document.points))
        self.assertIn('median 1.7e+308', text)
        self.assertNotIn('cx="nan"', text)
        self.assertNotIn('cy="inf"', text)

    def test_incompatible_evaluation_is_not_compared(self):
        self.fixture()
        evaluation = self.evaluation('round-001', (0.95,))
        evaluation['metric'] = 'other_metric'
        self.put('rounds/001/evaluation.json', evaluation)
        text, _, document = self.render()
        self.assertIn('missing or incompatible objective', text)
        self.assertNotIn((0.95, 1), document.points)
        self.assertIn('No cohort currently supplies enough readable qualifying evidence', text)

    def test_stop_proposal_does_not_claim_an_experiment(self):
        self.fixture()
        self.state['analyses'].append(dict(index=2, work='analyses/002', reviewed_after=1, status='completed'))
        self.put('campaign-state.json', self.state)
        self.put('analyses/002/proposal.json', dict(self.proposal, action='stop', hypothesis='No further useful round.'))
        text, _, _ = self.render()
        self.assertIn('Stop proposal: no subsequent scientific round is implied.', text)
        self.assertEqual(text.count('Observed after:'), 1)

    def test_hostile_text_paths_symlinks_and_private_data_are_not_executed_or_read(self):
        self.fixture()
        hostile = '<script>alert(1)</script><img src=x onerror=alert(2)> [click](javascript:evil) | # heading'
        self.proposal.update(observation=hostile, evidence=['javascript:evil', '../../private.json',
                             '/tmp/private.json', 'baseline/evaluation.json', 'private-journal.json'])
        self.put('analyses/001/proposal.json', self.proposal)
        self.round.update(work='../../outside', evaluation_path='private-journal.json')
        self.state['reason'] = hostile
        self.state['rounds'].append(dict(index=2, work='rounds/002', status='failed'))
        self.put('campaign-state.json', self.state)
        (self.work / 'campaign-result.json').unlink()
        self.export('private-journal.json', '{"secret":"PRIVATE CONTENT"}')
        (self.work / 'rounds/002').mkdir()
        (self.work / 'rounds/002/evaluation.json').symlink_to(self.work / 'private-journal.json')
        (self.work / 'rounds/002/conversation.md').symlink_to(self.work / 'private-journal.json')
        original = Path.read_text
        read_paths = []

        def tracked(path, *args, **kwargs):
            read_paths.append(path.relative_to(self.work).as_posix())
            return original(path, *args, **kwargs)

        with patch.object(Path, 'read_text', tracked):
            report.generate_report(self.work)
        text = (self.work / 'REPORT.html').read_text(encoding='utf-8')
        markdown = (self.work / 'REPORT.md').read_text(encoding='utf-8')
        document = Document(text)
        self.assertNotIn('script', document.tags)
        self.assertNotIn('img', document.tags)
        self.assertIn('&lt;script&gt;', text)
        self.assertNotIn('[click](javascript:evil)', markdown)
        self.assertNotIn('PRIVATE CONTENT', text)
        self.assertNotIn('rounds/002/evaluation.json', read_paths)
        self.assertNotIn('private-journal.json', read_paths)
        self.assertFalse(any('conversation' in path for path in read_paths))
        self.assertFalse(any(':' in link or '..' in link or link.startswith('/') for link in document.links))
        self.assertNotIn('rounds/002/conversation.md', document.links)

    def test_atomic_replacement_preserves_old_report_on_write_failure(self):
        self.fixture()
        self.export('REPORT.md', 'Previous complete report')
        with patch.object(report.os, 'replace', side_effect=OSError('fixture replace failure')):
            with self.assertRaises(OSError):
                report.generate_report(self.work)
        self.assertEqual((self.work / 'REPORT.md').read_text(encoding='utf-8'), 'Previous complete report')
        self.assertFalse(list(self.work.glob('.REPORT.*')))


if __name__ == '__main__':
    unittest.main()
