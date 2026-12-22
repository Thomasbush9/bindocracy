"""Fresh adaptive campaigns and publication recovery, entirely at offline boundaries."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from bindocracy.agentic.campaign import history, orchestrator, policy, report, workspace
from bindocracy.agentic.execution import state as store


_SPEC = importlib.util.spec_from_file_location(
    'agent_bootstrap_fixture', Path(__file__).resolve().parents[1] / 'instructions/adaptive/test_campaign_run.py')
_FIXTURE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_FIXTURE)


class CampaignBootstrapTests(_FIXTURE.CampaignFixture, unittest.TestCase):
    baseline_enabled = False

    def prepare_project(self):
        self.save_config()
        config, template, sources, initial = workspace.prepare(self.config_path)
        template['project_context'] = {'database': str(self.root / 'campaign.duckdb')}
        template['project_template']['tools']['scorer']['runtime']['scratch'] = str(self.root / 'scratch')
        sources['campaign.json'] = store.json_text(template).encode()
        self.work.mkdir(mode=0o700)
        return workspace.initialize(self.work, (config, template, sources, initial), None)

    def test_fresh_preview_and_initialization_never_measure_a_baseline(self):
        with patch.object(policy, 'evaluate_run', side_effect=AssertionError('No baseline exists')), \
                patch.object(policy, 'import_baseline', side_effect=AssertionError('No baseline exists')):
            prepared = workspace.prepare(self.config_path)
            self.assertFalse(self.work.exists())
            self.assertEqual(prepared[3]['kind'], 'initial-context')
            self.assertFalse(prepared[3]['measurements_available'])
            metadata = self.prepare()
        self.assertFalse(self.baseline.exists())
        self.assertFalse((self.work / 'baseline').exists())
        initial = store.load_json(self.work / 'initial-context.json')
        self.assertTrue({'best_score', 'median_score', 'candidates', 'candidate_count', 'goal_reached'}
                        .isdisjoint(initial))
        state = store.load_json(self.work / 'campaign-state.json')
        self.assertEqual(workspace.evaluations(self.work, state), [])
        self.assertEqual(workspace.evidence(self.work, state)[0]['evidence_path'], 'initial-context.json')
        self.assertIsNone(orchestrator.stop_condition(state, prepared[0], [initial], metadata))
        self.assertIn('initial-context.json', metadata['sha256'])
        self.assertNotIn('baseline/evaluation.json', metadata['sha256'])
        self.assertEqual(workspace.verify(self.work, read_only=True), metadata)
        self.assertEqual(history.export(self.work, state), [])
        text = report.generate_report(self.work).read_text()
        self.assertIn('No previous results', text)
        self.assertIn('No finite comparable scores', text)
        self.assertNotIn('baseline/evaluation.json', text)
        self.assertNotIn('data-score=', text)
        self.assertIn('No previous results', (self.work / 'conversation.md').read_text())

    def test_first_round_may_measure_the_unchanged_reviewed_parameter_map(self):
        self.config['budget'].update(candidates_per_round=100, max_new_candidates=300)
        self.config['parameter_rules']['designs_per_job']['choices'] = [100]
        initial_parameters = policy.parameters(json.loads(self.sources['campaign.json']), self.config)

        def unchanged_first_round(proposal):
            if proposal['action'] == 'run':
                proposal['parameters'] = initial_parameters

        self.proposal_change = unchanged_first_round
        self.round_scores = [0.81]
        metadata = self.prepare()
        self.assertEqual(self.run_campaign(metadata), 0)
        self.assertEqual(self.result()['status'], 'goal_reached')
        self.assertEqual(self.result()['reserved_new_candidates'], 100)
        self.assertEqual(self.result()['reserved_gpu_hours'], 4)
        self.assertEqual(len(self.executions), 1)
        self.assertEqual(len(self.activations), 2)
        first = store.load_json(self.work / 'analyses/001/campaign-context.json')
        final = store.load_json(self.work / 'analyses/002/campaign-context.json')
        self.assertEqual(first['evaluations'], [])
        self.assertEqual(first['initial_context']['parameters'], initial_parameters)
        self.assertEqual([item['evidence_path'] for item in first['evidence']], ['initial-context.json'])
        self.assertIsNone(final['initial_context'])
        self.assertEqual([item['evidence_path'] for item in final['evidence']], ['rounds/001/evaluation.json'])
        evaluation = store.load_json(self.work / 'rounds/001/evaluation.json')
        self.assertEqual(evaluation['kind'], 'evaluation')
        self.assertEqual(evaluation['parameters'], initial_parameters)
        self.assertEqual(evaluation['qualifying_count'], 1)
        html = (self.work / 'REPORT.html').read_text()
        self.assertIn('Observed after: Round 001; status completed;', html)
        self.assertIn('href="initial-context.json"', html)
        self.assertNotIn('baseline/evaluation.json', html)
        self.assertEqual(self.result()['history_warnings'], [])

    def test_frozen_initial_context_and_policy_are_sufficient_for_resume(self):
        metadata = self.prepare()
        self.config_path.unlink()
        self.round_scores = [0.81]
        with patch.object(store, 'read_sources', side_effect=AssertionError('Resume reread mutable source')):
            self.assertEqual(self.run_campaign(workspace.verify(self.work)), 0)
        self.assertEqual(self.result()['deadline_epoch'], metadata['deadline_epoch'])
        self.assertEqual(self.result()['reserved_new_candidates'], 20)
        initial_path = self.work / 'initial-context.json'
        initial = store.load_json(initial_path)
        initial['objective']['threshold'] = 0
        store.atomic_json(initial_path, initial)
        with self.assertRaisesRegex(store.RunnerError, 'Immutable campaign input changed'):
            workspace.verify(self.work)

    def test_stopping_before_first_round_preserves_absence_of_measurements(self):
        def stop_without_measurements(proposal):
            proposal['action'] = 'stop'
            proposal.pop('parameters', None)

        self.proposal_change = stop_without_measurements
        metadata = self.prepare()
        self.assertEqual(self.run_campaign(metadata), 0)
        self.assertEqual(self.result()['status'], 'stopped')
        self.assertEqual(self.result()['reserved_new_candidates'], 0)
        self.assertEqual(self.executions, [])
        state = store.load_json(self.work / 'campaign-state.json')
        self.assertEqual(workspace.evaluations(self.work, state), [])
        self.assertIn('No previous results', (self.work / 'REPORT.html').read_text())
        self.assertNotIn('data-score=', (self.work / 'REPORT.html').read_text())

    def test_interrupted_first_round_reuses_initial_proposal_and_reservation(self):
        self.fail_round = True
        metadata = self.prepare()
        self.assertEqual(self.run_campaign(metadata), 1)
        self.assertEqual(len(self.activations), 1)
        self.assertEqual(self.result()['reserved_new_candidates'], 20)
        self.fail_round = False
        self.round_scores = [0.8, 0.81]
        self.assertEqual(self.run_campaign(workspace.verify(self.work)), 0)
        self.assertEqual(self.executions[0][0], self.executions[1][0])
        self.assertTrue(self.executions[1][1])
        self.assertEqual(len(self.activations), 2)
        self.assertEqual(self.result()['reserved_new_candidates'], 20)
        self.assertEqual(self.result()['deadline_epoch'], metadata['deadline_epoch'])

    def test_initial_campaign_budget_exhaustion_does_not_invent_success(self):
        self.config['budget']['max_planner_calls'] = 1
        self.round_scores = [0.8]
        metadata = self.prepare()
        self.assertEqual(self.run_campaign(metadata), 0)
        self.assertEqual(self.result()['status'], 'budget_exhausted')
        self.assertEqual(self.result()['reserved_new_candidates'], 20)
        evaluation = store.load_json(self.work / 'rounds/001/evaluation.json')
        self.assertFalse(evaluation['goal_reached'])
        self.assertEqual(evaluation['qualifying_count'], 0)
        self.assertEqual(len(self.executions), 1)
        self.assertEqual(len(self.activations), 1)

    def test_publication_failure_resumes_only_ingestion_with_original_reservation(self):
        metadata = self.prepare_project()
        self.round_scores = [0.81]
        receipt = {'database': str(self.root / 'campaign.duckdb'), 'runs': ['round-001']}
        observed = []

        def publish(area, frozen):
            state = store.load_json(self.work / 'campaign-state.json')
            self.assertEqual(state['rounds'][0]['status'], 'publishing')
            evaluation = store.load_json(area / 'evaluation.json')
            self.assertEqual(evaluation['qualifying_count'], 1)
            self.assertEqual(evaluation['provenance']['publication_path'], 'publication.json')
            self.assertEqual(frozen, store.load_json(area / 'instructions/campaign.json'))
            observed.append(str(area))
            if len(observed) == 1:
                raise store.RunnerError('Synthetic database contention')
            return receipt

        with patch('bindocracy.agentic.project.publish_results', side_effect=publish):
            self.assertEqual(self.run_campaign(metadata), 1)
            state = store.load_json(self.work / 'campaign-state.json')
            self.assertEqual(state['rounds'][0]['status'], 'publishing')
            self.assertEqual(self.result()['reserved_new_candidates'], 20)
            self.assertIn('publication is pending', (self.work / 'REPORT.html').read_text())
            initial_hash = state['rounds'][0]['evaluation_sha256']
            with patch.object(policy, 'evaluate_run', side_effect=AssertionError('Publication re-evaluated')):
                self.assertEqual(self.run_campaign(workspace.verify(self.work)), 0)
        self.assertEqual(observed, [str(self.work / 'rounds/001')] * 2)
        self.assertEqual(len(self.executions), 1)
        self.assertEqual(len(self.activations), 2)
        self.assertEqual(self.result()['reserved_new_candidates'], 20)
        self.assertEqual(self.result()['reserved_gpu_hours'], 4)
        self.assertEqual(self.result()['deadline_epoch'], metadata['deadline_epoch'])
        state = store.load_json(self.work / 'campaign-state.json')
        item = state['rounds'][0]
        self.assertEqual(item['status'], 'completed')
        self.assertEqual(item['evaluation_sha256'], initial_hash)
        self.assertEqual(store.load_json(self.work / item['publication_path']), receipt)
        self.assertIn('rounds/001/publication.json', (self.work / 'REPORT.html').read_text())
        store.atomic_json(self.work / item['publication_path'], {'database': 'changed'})
        with self.assertRaisesRegex(store.RunnerError, 'publication receipt changed'):
            workspace.verify_records(self.work, state)

    def test_invalid_actual_exports_never_publish_or_complete(self):
        metadata = self.prepare_project()
        self.round_scores = [0.81]

        def incomplete(area, round_metadata, resume, descriptor):
            code = self.execute_round(area, round_metadata, resume, descriptor)
            (area / 'scores.csv').unlink()
            return code

        with patch.object(orchestrator.supervisor, 'run_loop', side_effect=incomplete), \
                patch('bindocracy.agentic.project.publish_results') as publish:
            self.assertEqual(self.run_campaign(metadata), 1)
            publish.assert_not_called()
        state = store.load_json(self.work / 'campaign-state.json')
        self.assertEqual(state['rounds'][0]['status'], 'running')
        self.assertFalse((self.work / 'rounds/001/evaluation.json').exists())
        self.assertEqual(self.result()['reserved_new_candidates'], 20)

    def test_crash_after_publication_retries_idempotent_hook_without_execution(self):
        metadata = self.prepare_project()
        self.round_scores = [0.81]
        receipt = {'database': str(self.root / 'campaign.duckdb'), 'runs': ['round-001']}
        original_save = workspace.save

        def crash_before_completion(work, state):
            if any(item['status'] == 'completed' for item in state['rounds']):
                raise SystemExit('Synthetic controller crash before completion became durable')
            original_save(work, state)

        with patch('bindocracy.agentic.project.publish_results', return_value=receipt) as publish:
            with patch.object(workspace, 'save', side_effect=crash_before_completion), self.assertRaises(SystemExit):
                self.run_campaign(metadata)
            self.assertEqual(store.load_json(self.work / 'campaign-state.json')['rounds'][0]['status'], 'publishing')
            self.assertTrue((self.work / 'rounds/001/publication.json').is_file())
            with patch.object(policy, 'evaluate_run', side_effect=AssertionError('Publication re-evaluated')):
                self.assertEqual(self.run_campaign(workspace.verify(self.work)), 0)
            self.assertEqual(publish.call_count, 2)
        self.assertEqual(len(self.executions), 1)
        self.assertEqual(self.result()['reserved_new_candidates'], 20)

    def test_completed_executor_is_not_reactivated_after_evaluation_interruption(self):
        metadata = self.prepare()
        self.round_scores = [0.81]
        with patch.object(policy, 'evaluate_run', side_effect=store.RunnerError('Synthetic evaluation interruption')):
            self.assertEqual(self.run_campaign(metadata), 1)
        self.assertEqual(len(self.executions), 1)
        self.assertEqual(self.run_campaign(workspace.verify(self.work)), 0)
        self.assertEqual(len(self.executions), 1)
        self.assertEqual(self.result()['status'], 'goal_reached')
        self.assertEqual(self.result()['reserved_new_candidates'], 20)
