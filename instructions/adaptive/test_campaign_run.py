"""Offline end-to-end campaign control tests; external execution is replaced at its boundary."""
from __future__ import annotations

import csv
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import uuid

from bindocracy.agentic.campaign import orchestrator, planner, workspace
from bindocracy.agentic.execution import report as round_report, transcript
from bindocracy.agentic.execution import state as store

SPEC = importlib.util.spec_from_file_location('adaptive_runner', Path(__file__).with_name('run.py'))
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


class CampaignFixture:
    baseline_enabled = True

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='adaptive-run-')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.work = self.root / 'campaign'
        self.baseline = self.root / 'baseline'
        self.sources = store.read_sources(Path(__file__).parent.parent / 'gfp/campaign.json')
        if self.baseline_enabled:
            self.baseline.mkdir(mode=0o700)
            store.initialize(self.baseline, None, self.sources)
            self.produce(self.baseline, 0.5)
        self.config = json.loads((Path(__file__).parent / 'campaign.json').read_text())
        self.config['experiment_config'] = str(Path(__file__).parent.parent / 'gfp/campaign.json')
        self.config['baseline_work'] = str(self.baseline) if self.baseline_enabled else None
        self.config_path = self.root / 'policy.json'
        self.save_config()
        self.activations = []
        self.executions = []
        self.round_scores = [0.8, 0.81, 0.7]
        self.proposal_change = None
        self.fail_round = False
        self.fail_planner = False
        self.addCleanup(patch.stopall)
        patch.object(planner.harness, 'invoke', side_effect=self.invoke).start()
        patch.object(orchestrator.supervisor, 'run_loop', side_effect=self.execute_round).start()
        patch('sys.stdout', new_callable=io.StringIO).start()

    def save_config(self):
        store.atomic_json(self.config_path, self.config)

    def prepare(self):
        self.save_config()
        self.work.mkdir(mode=0o700)
        return workspace.initialize(self.work, workspace.prepare(self.config_path), None)

    def record(self, area, text, status='exited'):
        session = str(uuid.uuid4())
        turn = area / 'history/turns/0001'
        turn.mkdir(exist_ok=True)
        record = {'session_id': session, 'status': status, 'exit_code': 0 if status == 'exited' else 1}
        store.atomic_json(turn / 'invocation.json', record)
        messages = [{'type': 'session', 'id': session},
                    {'type': 'message', 'id': 'public', 'message': {'role': 'assistant', 'content': [
                        {'type': 'thinking', 'thinking': 'PRIVATE_SENTINEL'},
                        {'type': 'text', 'text': text}]}}]
        (area / 'history/sessions' / (session + '.jsonl')).write_text(
            ''.join(json.dumps(message) + '\n' for message in messages))
        transcript.export_conversation(area)
        return record

    def produce(self, area, score):
        config = store.load_json(area / 'instructions/campaign.json')
        count, length = config['candidate_count'], config['protocol']['binder_length']
        alphabet = 'ACDEFGHIKLMNPQRSTVWY'
        with (area / 'candidates.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['candidate_id', 'sequence'])
            writer.writerows((f'candidate-{i}', alphabet[i // len(alphabet)] + alphabet[i % len(alphabet)]
                              + 'A' * (length - 2)) for i in range(count))
        with (area / 'scores.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['candidate_id', 'metric', 'replicate', 'value', 'status'])
            writer.writerows((f'candidate-{i}', 'esmfold2_iptm', 0, score if i == 0 else 0.1, 'ok')
                             for i in range(count))
        state = {'status': 'completed', 'campaign_id': config['campaign_id'],
                 'experiment_id': 'fixture-' + area.name,
                 'evidence': ['candidates.csv', 'scores.csv', 'REPORT.md', 'evidence/receipt.json']}
        (area / 'evidence').mkdir(exist_ok=True)
        store.atomic_json(area / 'evidence/receipt.json', {'completed': True})
        store.atomic_json(area / 'state.json', state)
        store.atomic_json(area / 'runner-result.json', {
            'schema_version': 1, 'status': 'completed',
            'run_id': store.load_json(area / 'runner-metadata.json')['run_id'], 'state': state})
        store.atomic_json(area / 'artifacts.json', {'candidates': 'candidates.csv'})
        (area / 'REPORT.md').write_text('# Synthetic offline execution\n')
        (area / 'decisions.jsonl').write_text('{"decision":"fixture completed"}\n')
        self.record(area, 'Synthetic executor exported the full cohort.')

    def invoke(self, area, metadata, descriptor, activation, *, tools):
        self.activations.append(str(area))
        context = store.load_json(area / 'campaign-context.json')
        proposal = {'schema_version': 1, 'action': 'stop' if context['mandatory_stop_reason'] else 'run',
                    'observation': 'Compare the available finite score cohorts.',
                    'hypothesis': 'A bounded generation change may alter confidence.',
                    'rationale': 'Test the allowed change without altering evaluation; small-sample uncertainty remains.',
                    'expected_outcome': 'Compare measured scores and qualification, not affinity.',
                    'evidence': [entry['evidence_path'] for entry in context['evidence']]}
        if proposal['action'] == 'run':
            proposal['parameters'] = {'binder_length': 70, 'recycle_strategy': 'thinking_medium',
                                      'seed_base': 42 + len(context['evaluations']),
                                      'jobs': 1, 'designs_per_job': 20, 'batch_size': 1}
        if self.proposal_change:
            self.proposal_change(proposal)
        store.atomic_json(area / 'proposal.json', proposal)
        return self.record(area, 'Public planner assessed evidence.', 'timeout' if self.fail_planner else 'exited')

    def execute_round(self, area, metadata, resume, descriptor):
        self.executions.append((str(area), resume, metadata['deadline_epoch']))
        if self.fail_round:
            store.atomic_json(area / 'runner-result.json', {'status': 'resumable', 'reason': 'Synthetic monitor interruption'})
            self.record(area, 'Synthetic failure; no replacement work authorized.')
            return 1
        self.produce(area, self.round_scores[len(self.executions) - 1])
        return 0

    def run_campaign(self, metadata):
        with workspace.lock(self.work) as descriptor:
            return orchestrator.run(self.work, metadata, descriptor)

    def result(self):
        return store.load_json(self.work / 'campaign-result.json')


class CampaignRunTests(CampaignFixture, unittest.TestCase):
    def test_threshold_boundary_then_goal_preserves_baseline_and_history(self):
        before = {path.relative_to(self.baseline): path.read_bytes() for path in self.baseline.rglob('*') if path.is_file()}
        metadata = self.prepare()
        self.assertEqual(self.run_campaign(metadata), 0)
        result = self.result()
        self.assertEqual(result['status'], 'goal_reached')
        self.assertEqual(result['reserved_new_candidates'], 40)
        self.assertEqual(result['reserved_gpu_hours'], 8)
        first = store.load_json(self.work / 'rounds/001/evaluation.json')
        second = store.load_json(self.work / 'rounds/002/evaluation.json')
        self.assertEqual(first['qualifying_count'], 0)
        self.assertEqual(second['qualifying_count'], 1)
        self.assertEqual(len(self.activations), 3)
        self.assertEqual(len(self.executions), 2)
        self.assertEqual(result['history_warnings'], [])
        public = (self.work / 'conversation.jsonl').read_text()
        self.assertNotIn('PRIVATE_SENTINEL', public)
        self.assertIn('analyses/003', public)
        self.assertIn('rounds/002', public)
        self.assertEqual(before, {path.relative_to(self.baseline): path.read_bytes()
                                 for path in self.baseline.rglob('*') if path.is_file()})
        self.assertTrue((self.work / 'REPORT.html').is_file())
        self.assertTrue((self.work / 'REPORT.md').is_file())

    def test_round_budget_stops_without_an_extra_batch(self):
        self.round_scores = [0.8, 0.7, 0.6]
        metadata = self.prepare()
        self.assertEqual(self.run_campaign(metadata), 0)
        self.assertEqual(self.result()['status'], 'budget_exhausted')
        self.assertEqual(self.result()['reserved_new_candidates'], 60)
        self.assertEqual(self.result()['reserved_gpu_hours'], 12)
        self.assertEqual(len(self.executions), 3)
        self.assertEqual(len(self.activations), 4)

    def test_baseline_goal_requires_no_new_gpu_round(self):
        self.produce(self.baseline, 0.81)
        metadata = self.prepare()
        self.assertEqual(self.run_campaign(metadata), 0)
        self.assertEqual(self.result()['status'], 'goal_reached')
        self.assertEqual(self.result()['reserved_new_candidates'], 0)
        self.assertEqual(self.executions, [])
        self.assertEqual(len(self.activations), 1)

    def test_failed_round_resumes_same_reservation_and_deadline(self):
        self.fail_round = True
        metadata = self.prepare()
        self.assertEqual(self.run_campaign(metadata), 1)
        self.assertEqual(self.result()['reserved_new_candidates'], 20)
        self.assertEqual(len(self.activations), 1)
        first_deadline = self.executions[0][2]
        self.fail_round = False
        self.round_scores = [0.8, 0.81]
        self.assertEqual(self.run_campaign(workspace.verify(self.work)), 0)
        self.assertEqual(self.executions[0][0], self.executions[1][0])
        self.assertTrue(self.executions[1][1])
        self.assertEqual(self.executions[1][2], first_deadline)
        self.assertEqual(self.result()['reserved_new_candidates'], 20)
        self.assertEqual(self.result()['deadline_epoch'], metadata['deadline_epoch'])

    def test_finished_resume_never_reactivates_agents_or_jobs(self):
        self.round_scores = [0.81]
        metadata = self.prepare()
        self.assertEqual(self.run_campaign(metadata), 0)
        calls = len(self.activations), len(self.executions)
        self.assertEqual(self.run_campaign(workspace.verify(self.work)), 0)
        self.assertEqual((len(self.activations), len(self.executions)), calls)

    def test_unknown_proposal_field_prevents_admission(self):
        self.proposal_change = lambda proposal: proposal.update(scoring_seed=1)
        metadata = self.prepare()
        self.assertEqual(self.run_campaign(metadata), 1)
        self.assertEqual(self.executions, [])
        self.assertEqual(self.result()['reserved_new_candidates'], 0)
        self.assertIn('proposal', self.result()['reason'].lower())

    def test_planner_failure_is_not_automatically_retried(self):
        self.fail_planner = True
        metadata = self.prepare()
        self.assertEqual(self.run_campaign(metadata), 1)
        self.assertEqual(len(self.activations), 1)
        self.assertEqual(self.executions, [])
        self.fail_planner = False
        self.round_scores = [0.81]
        self.assertEqual(self.run_campaign(metadata), 0)
        self.assertEqual(len(self.activations), 3)
        self.assertEqual(self.result()['reserved_new_candidates'], 20)

    def test_recorded_planner_success_is_adopted_after_interruption(self):
        metadata = self.prepare()
        state = store.load_json(self.work / 'campaign-state.json')
        with workspace.lock(self.work) as descriptor:
            planner.decide(self.work, metadata, state, descriptor, None)
        state['analyses'][0]['status'] = 'running'  # Crash before acceptance was durably saved.
        state['analyses'][0].pop('proposal_sha256')
        workspace.save(self.work, state)
        self.round_scores = [0.81]
        self.assertEqual(self.run_campaign(metadata), 0)
        self.assertEqual(len(self.activations), 2)  # Initial already recorded, then final review only.
        self.assertEqual(len(self.executions), 1)

    def test_reserved_round_is_initialized_once_on_resume(self):
        metadata = self.prepare()
        with patch.object(orchestrator, '_execute_round', side_effect=store.RunnerError('Interrupted before round init')):
            self.assertEqual(self.run_campaign(metadata), 1)
        self.assertEqual(self.result()['reserved_new_candidates'], 20)
        self.assertEqual(self.executions, [])
        self.round_scores = [0.81]
        self.assertEqual(self.run_campaign(metadata), 0)
        self.assertEqual(self.result()['reserved_new_candidates'], 20)
        self.assertEqual(len(self.executions), 1)

    def test_changed_snapshot_or_accepted_proposal_stops_resume(self):
        self.fail_round = True
        metadata = self.prepare()
        self.assertEqual(self.run_campaign(metadata), 1)
        path = self.work / 'analyses/001/proposal.json'
        proposal = store.load_json(path)
        proposal['parameters']['seed_base'] = 99
        store.atomic_json(path, proposal)
        self.fail_round = False
        self.assertEqual(self.run_campaign(metadata), 1)
        self.assertEqual(len(self.executions), 1)
        self.assertIn('proposal changed', self.result()['reason'])

    def test_expired_campaign_does_not_launch_or_reset_deadline(self):
        metadata = self.prepare()
        with patch.object(orchestrator.time, 'time', return_value=metadata['deadline_epoch'] + 1):
            self.assertEqual(self.run_campaign(metadata), 1)
        self.assertEqual(self.result()['status'], 'deadline')
        self.assertEqual(self.result()['deadline_epoch'], metadata['deadline_epoch'])
        self.assertEqual(self.activations, [])
        self.assertEqual(self.executions, [])

    def test_planner_budget_stops_even_if_round_capacity_remains(self):
        self.config['budget']['max_planner_calls'] = 1
        self.round_scores = [0.6]
        metadata = self.prepare()
        self.assertEqual(self.run_campaign(metadata), 0)
        self.assertEqual(self.result()['status'], 'budget_exhausted')
        self.assertEqual(len(self.activations), 1)
        self.assertEqual(len(self.executions), 1)

    def test_preview_is_read_only_and_requires_no_executables(self):
        with patch.object(runner.shutil, 'which', side_effect=AssertionError('Preview checked an executable')):
            self.assertEqual(runner.main(['--work', str(self.work), '--config', str(self.config_path)]), 0)
        self.assertFalse(self.work.exists())
        self.assertEqual(self.activations, [])
        self.assertEqual(self.executions, [])

    def test_report_only_is_offline(self):
        self.prepare()
        with patch.object(runner.shutil, 'which', side_effect=AssertionError('Report checked an executable')):
            self.assertEqual(runner.main(['--work', str(self.work), '--report-only']), 0)
        self.assertTrue((self.work / 'REPORT.html').is_file())
        self.assertEqual(self.activations, [])
        self.assertEqual(self.executions, [])

    def test_report_refresh_surfaces_missing_public_history(self):
        self.round_scores = [0.81]
        metadata = self.prepare()
        self.assertEqual(self.run_campaign(metadata), 0)
        (self.work / 'rounds/001/conversation.md').unlink()
        self.assertEqual(runner.main(['--work', str(self.work), '--report-only']), 0)
        self.assertIn('Public Markdown history unavailable: rounds/001',
                      (self.work / 'REPORT.html').read_text())
        self.assertTrue(self.result()['history_warnings'])

    def test_concurrent_lock_prevents_a_second_launcher(self):
        self.prepare()
        with workspace.lock(self.work), self.assertRaisesRegex(store.RunnerError, 'Another runner'):
            with workspace.lock(self.work):
                self.fail('Concurrent workspace lock acquired')

    def test_bundle_models_and_documents_remain_distinct_on_resume(self):
        self.save_config()
        self.work.mkdir(mode=0o700)
        runtime = {'schema_version': 1, 'name': 'role-test', 'goal': 'Compare qualified measured candidates.',
                   'bindings': {'planner': 'scientist', 'executor': 'operator'},
                   'limits': {'max_agent_calls': 20,
                              'max_elapsed_seconds': self.config['budget']['max_elapsed_seconds']},
                   'roles': {
                       'scientist': {'prompt': 'bundle/roles/scientist.md', 'model': 'planner-model',
                                     'tools': ['read', 'write'], 'documents': ['bundle/documents/paper.md'],
                                     'turn_timeout_seconds': 31},
                       'operator': {'prompt': 'bundle/roles/operator.md', 'model': 'executor-model',
                                    'tools': ['read', 'bash'], 'documents': ['bundle/documents/protocol.md'],
                                    'turn_timeout_seconds': 47}}}
        files = {'bundle/run.yaml': b'schema_version: 1\n', 'bundle/campaign.json': self.config_path.read_bytes(),
                 'bundle/GOAL.md': runtime['goal'].encode(), 'bundle/roles/scientist.md': b'SCIENTIST_ONLY',
                 'bundle/roles/operator.md': b'OPERATOR_ONLY', 'bundle/documents/paper.md': b'Paper evidence',
                 'bundle/documents/protocol.md': b'Execution protocol'}
        workspace.roles.install(self.work, runtime, files)
        metadata = workspace.initialize(self.work, workspace.prepare(self.config_path), 'legacy-model')
        self.fail_round = True
        self.assertEqual(self.run_campaign(metadata), 1)
        self.fail_round = False
        self.round_scores = [0.8, 0.81]
        self.assertEqual(self.run_campaign(workspace.verify(self.work, 'legacy-model')), 0)
        self.assertEqual(len(self.activations), 2)  # Accepted planning is not rerun on executor resume.
        for directory, expected_model, own, other in (
                ('analyses/001', 'planner-model', 'paper', 'protocol'),
                ('rounds/001', 'executor-model', 'protocol', 'paper')):
            area = self.work / directory
            selected = store.resume_metadata(area, expected_model)
            self.assertEqual(selected['agent_runtime'], str(self.work))
            prompt = (area / 'instructions/ROLE.md').read_text()
            self.assertIn(runtime['goal'], prompt)
            self.assertIn(str(self.work / f'bundle/documents/{own}.md'), prompt)
            self.assertNotIn(str(self.work / f'bundle/documents/{other}.md'), prompt)
            self.assertNotIn('OPERATOR_ONLY' if own == 'paper' else 'SCIENTIST_ONLY', prompt)
        context = store.load_json(self.work / 'analyses/001/campaign-context.json')
        self.assertEqual(context['goal'], runtime['goal'])
        self.assertEqual(context['documents'], [str(self.work / 'bundle/documents/paper.md')])
        self.assertEqual(context['parameter_rules'], self.config['parameter_rules'])
        self.assertNotIn('allowed_parameters', context)
        self.assertEqual(metadata['sha256']['agent-config.json'], store.digest(self.work / 'agent-config.json'))
        self.assertNotIn('agent-budget.json', metadata['sha256'])

    def test_exact_allocation_reservation_prevents_overbudget_admission(self):
        self.config['budget']['max_reserved_gpu_hours'] = 4
        self.proposal_change = lambda proposal: proposal['parameters'].update(jobs=2, designs_per_job=10)
        metadata = self.prepare()
        self.assertEqual(self.run_campaign(metadata), 0)
        self.assertEqual(self.result()['status'], 'budget_exhausted')
        self.assertEqual(self.result()['reserved_gpu_hours'], 0)
        self.assertEqual(len(self.activations), 1)
        self.assertEqual(self.executions, [])

    def test_two_job_allocation_charges_both_generation_workers(self):
        self.round_scores = [0.81]
        def change(proposal):
            if proposal['action'] == 'run':
                proposal['parameters'].update(jobs=2, designs_per_job=10)
        self.proposal_change = change
        metadata = self.prepare()
        self.assertEqual(self.run_campaign(metadata), 0)
        self.assertEqual(self.result()['reserved_gpu_hours'], 6)
        self.assertEqual(len(self.executions), 1)
        frozen = store.load_json(self.work / 'rounds/001/instructions/campaign.json')
        self.assertEqual(frozen['protocol']['sampling']['jobs'], 2)
        self.assertEqual(frozen['protocol']['sampling']['designs_per_job'], 10)

    def test_single_round_report_uses_configured_target(self):
        path = self.baseline / 'instructions/campaign.json'
        config = store.load_json(path)
        config['target']['name'] = 'Synthetic-target'
        store.atomic_json(path, config)
        html = round_report.generate_report(self.baseline).read_text()
        self.assertIn('Synthetic-target · computational campaign evidence', html)


if __name__ == '__main__':
    unittest.main()
