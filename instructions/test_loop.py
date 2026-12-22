"""Offline contract tests: no scheduler, model, or tmux process is started."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import loop


class SmokeLoopTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.work = Path(folder.name)
        self.plan = {'digest': 'approved', 'database': str(self.work / 'campaign.duckdb'),
                     'site': {'controller': {'gpus': 0}, 'max_workers': 1, 'max_total_gpus': 0},
                     'runs': [{'name': 'count-lf', 'tool': 'function', 'tasks': 1,
                               'resources': {'gpu': 0}}]}
        self.receipt = {'run_id': 'measured-run', 'status': 'succeeded', 'file_lf': 3}
        self.states = iter(['planned', 'active', 'completed'])
        self.submissions = []

        def cli(group, verb, path, *args):
            if (group, verb) == ('experiment', 'verify'):
                self.assertEqual(path, self.work)
                return self.receipt
            self.assertEqual((group, path), ('campaign', self.work / 'plan' / 'plan.json'))
            if verb == 'show':
                return self.plan
            if verb == 'status':
                return {'state': next(self.states)}
            self.assertEqual(verb, 'submit')
            self.submissions.append(args)
            return {'state': 'active'}

        for target, options in [(loop, {'cli': cli}), (loop.time, {'sleep': lambda _: None})]:
            patcher = patch.multiple(target, **options)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.object(loop, 'agent', side_effect=lambda role, _: 'SUBMIT' if role == 'PLAN' else 'reported')
        self.agent = patcher.start()
        self.addCleanup(patcher.stop)

    def events(self):
        return [json.loads(line) for line in (self.work / 'agent-loop.jsonl').read_text().splitlines()]

    def test_verified_once_and_replay_refused(self):
        self.assertEqual(loop.run(self.work, 'approved'), 0)
        observations = [e for e in self.events() if e['event'] == 'observation']
        self.assertEqual([e['verdict'] for e in observations], ['unverified', 'verified'])
        self.assertEqual(observations[-1]['receipt'], self.receipt)
        with self.assertRaises(FileExistsError):
            loop.run(self.work, 'approved')
        self.assertEqual(self.submissions, [('--approve', 'approved')])

    def test_wrong_digest(self):
        with self.assertRaisesRegex(ValueError, 'approval'):
            loop.run(self.work, 'different')
        self.agent.assert_not_called()
        self.assertFalse(self.submissions)

    def test_gpu_plan_refused(self):
        self.plan['site']['controller']['gpus'] = 1
        with self.assertRaisesRegex(ValueError, 'fixture'):
            loop.run(self.work, 'approved')
        self.agent.assert_not_called()
        self.assertFalse(self.submissions)

    def test_launcher_refusal(self):
        self.agent.side_effect = None
        self.agent.return_value = 'STOP'
        self.assertEqual(loop.run(self.work, 'approved'), 1)
        self.assertFalse(self.submissions)

    def test_unknown_is_not_retried(self):
        self.states = iter(['planned', 'unknown'])
        self.assertEqual(loop.run(self.work, 'approved'), 1)
        self.assertEqual(self.events()[-2]['verdict'], 'unverified')
        self.assertEqual(len(self.submissions), 1)

    def test_missing_evidence_cannot_pass(self):
        self.receipt = {}
        self.assertEqual(loop.run(self.work, 'approved'), 1)
        self.assertNotIn('verified', [e.get('verdict') for e in self.events()])

    def test_active_deadline_does_not_resubmit(self):
        self.states = iter(['planned', 'active'])
        with patch.object(loop.time, 'monotonic', side_effect=[0, 901]):
            self.assertEqual(loop.run(self.work, 'approved'), 1)
        self.assertEqual(self.events()[-1]['event'], 'monitor-ended')
        self.assertEqual(len(self.submissions), 1)
