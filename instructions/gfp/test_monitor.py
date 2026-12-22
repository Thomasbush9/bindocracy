"""Offline monitoring protocol tests; no scheduler, scientific jobs or agent calls."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from bindocracy.agentic.execution import monitor

DIGEST = 'sha256:' + 'a' * 64
NAMES = ['design', 'gfp-screen-prediction', 'gfp-screen-ranking']


def completed():
    return {
        'schema_version': 1, 'name': 'gfp-screen', 'digest': DIGEST,
        'state': 'COMPLETED', 'outstanding': False,
        'attempts': [{'jobs': [{'id': '100', 'role': 'controller', 'state': 'COMPLETED'}]}],
        'stages': [
            {'name': name, 'state': 'COMPLETED', 'execution_state': 'COMPLETED',
             'run_id': f'r{index:04d}', 'database_run_id': f'database-{index}',
             'execution': {
                 'run_id': f'r{index:04d}', 'state': 'COMPLETED',
                 'jobs': [{'id': str(100 + index), 'role': 'worker', 'state': 'COMPLETED'}],
                 'artifacts': [{'ingested': True, 'generation_complete': True,
                                'task_state': 'succeeded'}],
             }} for index, name in enumerate(NAMES, 1)
        ],
    }


class MonitorTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='gfp monitor spaces ')
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        self.campaign = self.work / 'project' / 'gfp-100'
        self.campaign.mkdir(parents=True)
        (self.work / 'instructions').mkdir()
        self.put('instructions/campaign.json', {'campaign_id': 'gfp-100', 'pipeline_name': 'gfp-screen'})
        self.plan_path = 'project/gfp-100/frozen plan.json'
        self.plan = {'digest': DIGEST, 'name': 'gfp-screen',
                     'pipeline': {'stages': [
                         {'name': NAMES[0], 'launch': 'rfd4_proteina'},
                         {'name': NAMES[1], 'launch': NAMES[1], 'source': NAMES[0]},
                         {'name': NAMES[2], 'launch': NAMES[2], 'source': NAMES[0],
                          'metric_inputs': {'confidence': {
                              'stage': NAMES[1], 'metric': 'esmfold2_iptm', 'replicate': 0}}}]}}
        self.put(self.plan_path, self.plan)
        self.approval = {'approved': True, 'digest': DIGEST, 'plan': self.plan_path}
        self.put('approval.json', self.approval)
        self.state = {'campaign_id': 'gfp-100', 'experiment_id': DIGEST}
        self.environment = {'PATH': '/fixture bin'}
        self.run = patch.object(monitor.subprocess, 'run').start()
        self.addCleanup(patch.stopall)
        self.respond(completed())

    def put(self, name, value):
        (self.work / name).write_text(json.dumps(value), encoding='utf-8')

    def respond(self, result, *, code=0, stderr=''):
        self.run.side_effect = None
        self.run.return_value = subprocess.CompletedProcess(
            [], code, json.dumps({'schema_version': 1, 'ok': True, 'result': result}), stderr)

    def observe(self):
        result = monitor.observe(self.work, self.state, timeout=2.5, environment=self.environment)
        receipt = json.loads((self.work / result['path']).read_text())
        self.assertEqual(result, {key: receipt[key] for key in ('kind', 'reason', 'path', 'result')})
        self.assertEqual(receipt['schema_version'], 1)
        self.assertTrue(receipt['started_at'])
        self.assertTrue(receipt['finished_at'])
        self.assertGreaterEqual(receipt['duration_seconds'], 0)
        return result, receipt

    def test_terminal_success_and_exact_space_safe_command(self):
        result, receipt = self.observe()
        self.assertEqual(result['kind'], 'completed')
        argv, = self.run.call_args.args
        self.assertEqual(argv, ['bindocracy', '--json', 'pipeline-status', 'gfp-screen',
                                '--directory', str(self.campaign.resolve()), '--digest', DIGEST])
        self.assertEqual(receipt['argv'], argv)
        self.assertEqual(receipt['exit_code'], 0)
        self.assertEqual(receipt['stdout'], self.run.return_value.stdout)
        self.assertEqual(self.run.call_args.kwargs['timeout'], 2.5)
        self.assertIs(self.run.call_args.kwargs['env'], self.environment)
        self.assertIs(self.run.call_args.kwargs['shell'], False)
        self.run.assert_called_once()

    def test_frozen_stage_names_are_dynamic_but_dependencies_are_required(self):
        result = completed()
        names = ['make-binders', 'evaluate', 'rank']
        for index, stage in enumerate(self.plan['pipeline']['stages']):
            stage['name'] = names[index]
            if index:
                stage['source'] = names[0]
            if index == 2:
                stage['metric_inputs']['confidence']['stage'] = names[1]
            result['stages'][index]['name'] = names[index]
        self.put(self.plan_path, self.plan)
        self.respond(result)
        self.assertEqual(self.observe()[0]['kind'], 'completed')
        self.plan['pipeline']['stages'][2]['source'] = names[1]
        self.put(self.plan_path, self.plan)
        self.run.reset_mock()
        self.assertEqual(self.observe()[0]['kind'], 'observation_error')
        self.run.assert_not_called()

    def test_many_unchanged_pending_observations_keep_complete_receipts(self):
        result = completed()
        result['state'] = 'RUNNING'
        result['attempts'][0]['jobs'][0]['state'] = 'RUNNING'
        self.respond(result, stderr='scheduler diagnostic\n')
        original = copy.deepcopy(self.state)
        for sequence in range(1, 41):
            observed, receipt = self.observe()
            self.assertEqual(observed['kind'], 'pending')
            self.assertEqual(receipt['sequence'], sequence)
            self.assertEqual(observed['path'], f'history/observations/{sequence:06d}.json')
            self.assertEqual(receipt['stdout'], self.run.return_value.stdout)
            self.assertEqual(receipt['stderr'], 'scheduler diagnostic\n')
            self.assertEqual(receipt['result'], result)
        self.assertEqual(self.state, original)
        self.assertEqual(self.run.call_count, 40)

    def test_pipeline_completion_waits_for_controller(self):
        result = completed()
        result['attempts'][0]['jobs'][0]['state'] = 'RUNNING'
        self.respond(result)
        self.assertEqual(self.observe()[0]['kind'], 'pending')

    def test_waiting_stages_need_no_execution_or_database_id_yet(self):
        result = completed()
        result.update(state='SUBMITTED', outstanding=True)
        result['attempts'][0]['jobs'][0]['state'] = 'PENDING'
        result['stages'] = [{'name': name, 'state': 'WAITING', 'run_id': None,
                             'database_run_id': None} for name in NAMES]
        self.respond(result)
        self.assertEqual(self.observe()[0]['kind'], 'pending')

    def test_failure_at_every_owned_level(self):
        failures = ['FAILED', 'BLOCKED', 'DEADLINE', 'PREPARATION_FAILED',
                    'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY']
        for status in failures:
            for level in ('pipeline', 'controller', 'stage', 'execution', 'worker'):
                with self.subTest(status=status, level=level):
                    result = completed()
                    node = {'pipeline': result,
                            'controller': result['attempts'][0]['jobs'][0],
                            'stage': result['stages'][0],
                            'execution': result['stages'][0]['execution'],
                            'worker': result['stages'][0]['execution']['jobs'][0]}[level]
                    node['state'] = status
                    self.respond(result)
                    self.assertEqual(self.observe()[0]['kind'], 'failed')

    def test_unknown_at_every_owned_level_is_observation_error(self):
        for level in ('pipeline', 'controller', 'stage', 'execution', 'worker'):
            with self.subTest(level=level):
                result = completed()
                node = {'pipeline': result,
                        'controller': result['attempts'][0]['jobs'][0],
                        'stage': result['stages'][0],
                        'execution': result['stages'][0]['execution'],
                        'worker': result['stages'][0]['execution']['jobs'][0]}[level]
                node['state'] = 'UNKNOWN'
                self.respond(result)
                self.assertEqual(self.observe()[0]['kind'], 'observation_error')

    def test_incomplete_completion_evidence_never_completes(self):
        changes = [
            lambda r: r['stages'].pop(),
            lambda r: r['stages'].append(copy.deepcopy(r['stages'][0])),
            lambda r: r['stages'][0].update(database_run_id=None),
            lambda r: r['stages'][0].update(execution=None),
            lambda r: r['stages'][0]['execution'].update(run_id='wrong'),
            lambda r: r['stages'][0]['execution'].update(artifacts=[]),
            lambda r: r['stages'][0]['execution']['artifacts'][0].update(ingested=False),
            lambda r: r['stages'][0]['execution']['artifacts'][0].update(generation_complete=False),
            lambda r: r['stages'][0]['execution'].update(jobs=[]),
            lambda r: r.update(attempts=[]),
            lambda r: r.update(digest='another digest'),
            lambda r: r.update(name='another pipeline'),
        ]
        for change in changes:
            with self.subTest(change=changes.index(change)):
                result = completed()
                change(result)
                self.respond(result)
                self.assertEqual(self.observe()[0]['kind'], 'observation_error')
        result = completed()
        result['outstanding'] = True
        self.respond(result)
        self.assertEqual(self.observe()[0]['kind'], 'pending')

    def test_nonzero_and_timeout_preserve_full_outputs(self):
        self.respond(completed(), code=7, stderr='error details\n' * 100)
        result, receipt = self.observe()
        self.assertEqual(result['kind'], 'observation_error')
        self.assertEqual(receipt['exit_code'], 7)
        self.assertEqual(receipt['stdout'], self.run.return_value.stdout)
        self.assertEqual(receipt['stderr'], 'error details\n' * 100)
        self.run.side_effect = subprocess.TimeoutExpired(['bindocracy'], 2.5,
                                                        output=b'partial output', stderr=b'partial error')
        result, receipt = self.observe()
        self.assertEqual(result['kind'], 'observation_error')
        self.assertIn('timed out', result['reason'])
        self.assertIsNone(receipt['exit_code'])
        self.assertEqual(receipt['stdout'], 'partial output')
        self.assertEqual(receipt['stderr'], 'partial error')
        self.assertNotIn('CANCELLED', json.dumps(receipt))

    def test_malformed_envelopes_and_protocol_shapes_are_receipted(self):
        bodies = ['not json', 'null', '[]', '{}',
                  json.dumps({'schema_version': 1, 'ok': False, 'result': completed()}),
                  json.dumps({'schema_version': 2, 'ok': True, 'result': completed()}),
                  json.dumps({'schema_version': 1, 'ok': True, 'result': []})]
        for key, value in [('stages', {}), ('attempts', [None]), ('outstanding', 0),
                           ('state', []), ('schema_version', True)]:
            result = completed()
            result[key] = value
            bodies.append(json.dumps({'schema_version': 1, 'ok': True, 'result': result}))
        for body in bodies:
            with self.subTest(body=body[:80]):
                self.run.return_value = subprocess.CompletedProcess([], 0, body, 'diagnostic')
                result, receipt = self.observe()
                self.assertEqual(result['kind'], 'observation_error')
                self.assertEqual(receipt['stdout'], body)
                self.assertEqual(receipt['stderr'], 'diagnostic')

    def test_unapproved_or_mismatched_state_never_invokes_command(self):
        self.state['experiment_id'] = 'different digest'
        result, receipt = self.observe()
        self.assertEqual(result['kind'], 'observation_error')
        self.assertEqual(receipt['argv'], [])
        self.run.assert_not_called()
        self.state['experiment_id'] = DIGEST
        self.approval['approved'] = False
        self.put('approval.json', self.approval)
        self.assertEqual(self.observe()[0]['kind'], 'observation_error')
        self.run.assert_not_called()

    def test_handoff_cannot_switch_campaigns(self):
        self.state['campaign_id'] = 'other-campaign'
        result, _ = self.observe()
        self.assertEqual(result['kind'], 'observation_error')
        self.run.assert_not_called()

    def test_frozen_plan_stage_and_identity_mismatch_are_rejected(self):
        for plan in [dict(self.plan, digest='wrong'),
                     dict(self.plan, pipeline={'stages': [{'name': 'design'}]}),
                     dict(self.plan, pipeline={'stages': [{'name': 'design'}] * 3})]:
            self.put(self.plan_path, plan)
            self.assertEqual(self.observe()[0]['kind'], 'observation_error')
        self.run.assert_not_called()

    def test_path_traversal_and_symlink_escape_never_invoke_command(self):
        for campaign in ['../escape', '/tmp/escape']:
            self.put('instructions/campaign.json', {'campaign_id': campaign, 'pipeline_name': 'gfp-screen'})
            self.assertEqual(self.observe()[0]['kind'], 'observation_error')
        self.put('instructions/campaign.json', {'campaign_id': 'escaped', 'pipeline_name': 'gfp-screen'})
        (self.work / 'project' / 'escaped').symlink_to(self.work)
        self.assertEqual(self.observe()[0]['kind'], 'observation_error')
        self.run.assert_not_called()

    def test_durable_intent_exists_before_status_command_and_restart_keeps_sequence(self):
        output = self.run.return_value

        def inspect_intent(argv, **kwargs):
            receipts = sorted((self.work / 'history' / 'observations').glob('*.json'))
            intent = json.loads(receipts[-1].read_text())
            self.assertEqual(intent['argv'], argv)
            self.assertEqual(intent['kind'], 'observation_error')
            self.assertIsNone(intent['finished_at'])
            return output

        self.run.side_effect = inspect_intent
        first, _ = self.observe()
        self.state = {'campaign_id': 'gfp-100', 'experiment_id': DIGEST}
        second, _ = self.observe()
        self.assertEqual(first['path'], 'history/observations/000001.json')
        self.assertEqual(second['path'], 'history/observations/000002.json')
        self.assertEqual(json.loads((self.work / first['path']).read_text())['kind'], 'completed')

    def test_approved_plan_cannot_escape_campaign(self):
        self.put('outside-plan.json', self.plan)
        self.approval['plan'] = 'outside-plan.json'
        self.put('approval.json', self.approval)
        self.assertEqual(self.observe()[0]['kind'], 'observation_error')
        self.run.assert_not_called()

    def test_missing_executable_retains_command_and_error(self):
        self.run.side_effect = FileNotFoundError('bindocracy executable absent')
        result, receipt = self.observe()
        self.assertEqual(result['kind'], 'observation_error')
        self.assertEqual(receipt['argv'][2], 'pipeline-status')
        self.assertIn('FileNotFoundError', result['reason'])
        self.assertIsNone(receipt['exit_code'])


if __name__ == '__main__':
    unittest.main()
