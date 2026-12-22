"""Isolated policy/snapshot tests; no models, schedulers, or existing workspaces."""
from __future__ import annotations

from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from bindocracy.agentic.campaign import policy as rules
from bindocracy.agentic.execution.state import RunnerError, config_limits


class CampaignPolicyTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='adaptive-policy-')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.template = json.loads((Path(__file__).parent.parent / 'gfp/campaign.json').read_text())
        self.policy = json.loads((Path(__file__).parent / 'campaign.json').read_text())
        self.policy.update(campaign_id='adaptive-test', baseline_work='../baseline')
        self.proposal = {'schema_version': 1, 'action': 'run', 'observation': 'Baseline did not qualify.',
                         'hypothesis': 'A shorter binder may improve interface confidence.',
                         'rationale': 'Change one bounded variable while preserving the scorer.',
                         'expected_outcome': 'Higher measured ipTM, without evidence of binding.',
                         'evidence': ['baseline/evaluation.json'],
                         'parameters': {'binder_length': 70, 'recycle_strategy': 'thinking_medium', 'seed_base': 17,
                                        'jobs': 1, 'designs_per_job': 20, 'batch_size': 1}}

    def dump(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding='utf-8')

    def csv(self, path, rows, fields):
        with path.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def fixture(self, values, *, sequences=None, config=None):
        work = self.root / 'source'
        work.mkdir(exist_ok=True)
        config = deepcopy(config or self.template)
        config['candidate_count'] = len(values)
        config['protocol']['sampling']['designs_per_job'] = len(values)
        config['project_template']['tools']['rfd4_proteina']['sampling']['designs_per_job'] = len(values)
        for key in ('structure', 'fasta', 'metadata'):
            name = f'assets/target.{key}'
            asset = work / 'instructions' / name
            asset.parent.mkdir(parents=True, exist_ok=True)
            asset.write_bytes(f'Fixture target {key}\n'.encode())
            config['target'][key] = name
            config['target'][key + '_sha256'] = hashlib.sha256(asset.read_bytes()).hexdigest()
        self.template['target'] = deepcopy(config['target'])
        self.dump(work / 'instructions/campaign.json', config)
        length = config['protocol']['binder_length']
        if sequences is None:
            sequences = [letter + 'A' * (length - 1) for letter in 'ACDEFGHIKLMNPQRSTVWY'[:len(values)]]
        self.candidates = [{'candidate_id': f'c{i}', 'sequence': sequence} for i, sequence in enumerate(sequences)]
        self.scores = [{'candidate_id': f'c{i}', 'metric': 'esmfold2_iptm', 'replicate': '0',
                        'value': str(value), 'status': 'ok'} for i, value in enumerate(values)]
        self.write_csvs(work)
        state = {'status': 'completed', 'campaign_id': config['campaign_id'], 'experiment_id': 'fixture-experiment',
                 'evidence': ['candidates.csv', 'scores.csv', 'REPORT.md', 'evidence/receipt.json']}
        self.dump(work / 'state.json', state)
        self.dump(work / 'runner-result.json', {'schema_version': 1, 'status': 'completed', 'run_id': 'fixture-run', 'state': state})
        self.dump(work / 'evidence/receipt.json', {'public': True})
        self.dump(work / 'artifacts.json', {'candidates': 'candidates.csv'})
        (work / 'decisions.jsonl').write_text('{"decision":"completed"}\n')
        (work / 'REPORT.md').write_text('# Fixture report\n')
        (work / 'conversation.md').write_text('Public conversation export\n')
        self.dump(work / 'runner-metadata.json', {'run_id': 'fixture-run', 'sha256': {
            str(path.relative_to(work)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (work / 'instructions').rglob('*') if path.is_file()}})
        return work, config

    def write_csvs(self, work):
        self.csv(work / 'candidates.csv', self.candidates, ['candidate_id', 'sequence'])
        self.csv(work / 'scores.csv', self.scores, ['candidate_id', 'metric', 'replicate', 'value', 'status'])

    def evaluate(self, work, **kwargs):
        return rules.evaluate_run(work, self.policy, label='baseline', expected_config=kwargs.get('expected', self.template))

    def validate(self, proposal=..., prior=None):
        return rules.validate_proposal(self.proposal if proposal is ... else proposal, self.policy,
                                       prior_parameters=[] if prior is None else prior,
                                       evidence_paths={'baseline/evaluation.json', 'rounds/001/evaluation.json'})

    def test_load_resolves_paths_without_mutating_source(self):
        path = self.root / 'settings/policy.json'
        self.dump(path, self.policy)
        before = path.read_bytes()
        result = rules.load_policy(path)
        self.assertEqual(result['experiment_config'], str(self.root / 'gfp/campaign.json'))
        self.assertEqual(result['baseline_work'], str(self.root / 'baseline'))
        self.assertEqual(path.read_bytes(), before)

    def test_null_baseline_preserves_first_run_policy(self):
        self.policy['baseline_work'] = None
        path = self.root / 'settings/policy.json'
        self.dump(path, self.policy)
        before = path.read_bytes()
        loaded = rules.load_policy(path)
        self.assertIsNone(loaded['baseline_work'])
        self.assertEqual(loaded['experiment_config'], str(self.root / 'gfp/campaign.json'))
        self.assertEqual(path.read_bytes(), before)

    def test_initial_context_is_valid_only_when_available_as_evidence(self):
        self.policy['baseline_work'] = None
        self.proposal['evidence'] = ['initial-context.json']
        self.assertEqual(rules.validate_proposal(
            self.proposal, self.policy, prior_parameters=[],
            evidence_paths={'initial-context.json'}), self.proposal)
        with self.assertRaisesRegex(RunnerError, 'known campaign evidence'):
            rules.validate_proposal(self.proposal, self.policy, prior_parameters=[],
                                    evidence_paths={'rounds/001/evaluation.json'})

    def test_invalid_limits_are_rejected_before_admission(self):
        mutations = [('budget', 'max_rounds', 0), ('budget', 'max_rounds', True),
                     ('budget', 'candidates_per_round', 0), ('budget', 'max_new_candidates', 19),
                     ('budget', 'max_reserved_gpu_hours', float('inf')),
                     ('budget', 'max_reserved_gpu_hours', 3), ('budget', 'max_elapsed_seconds', 10),
                     ('budget', 'max_planner_calls', 0), ('round_limits', 'gpu_worker_walltime', '02:60:00'),
                     ('round_limits', 'controller_walltime', '01:00:00'),
                     ('round_limits', 'stage_deadline_seconds', 100), ('round_limits', 'poll_seconds', 901),
                     ('round_limits', 'turn_timeout_seconds', -1)]
        for section, key, value in mutations:
            with self.subTest(section=section, key=key, value=value):
                changed = deepcopy(self.policy)
                changed[section][key] = value
                with self.assertRaises(RunnerError):
                    rules.validate_template(changed, self.template)

    def test_policy_rejects_filter_and_objective_weakening(self):
        for section, key, value in [('filters', 'canonical_sequence', False), ('filters', 'score_range', [0, 2]),
                                    ('objective', 'threshold', 1.1), ('objective', 'operator', '>='),
                                    ('parameter_rules', 'binder_length', [-1]),
                                    ('parameter_rules', 'seed_base', {'min': 10, 'max': 1})]:
            changed = deepcopy(self.policy)
            changed[section][key] = value
            with self.subTest(key=key), self.assertRaises(RunnerError):
                rules.validate_template(changed, self.template)

    def test_reviewed_configuration_can_expand_default_budgets_and_lengths(self):
        self.policy['budget'].update(max_rounds=5, candidates_per_round=30, max_new_candidates=150,
                                     max_reserved_gpu_hours=20, max_elapsed_seconds=172800, max_planner_calls=6)
        self.policy['parameter_rules']['binder_length']['choices'] = [60, 80, 120]
        self.policy['parameter_rules']['designs_per_job']['choices'] = [15, 30]
        self.proposal['parameters'].update(binder_length=120, designs_per_job=30)
        result = rules.round_config(self.policy, self.template, self.proposal, 5)
        self.assertEqual(result['candidate_count'], 30)
        self.assertEqual(result['protocol']['binder_length'], 120)
        self.assertEqual(result['campaign_id'], 'adaptive-test-r005')

    def test_proposal_rejects_malformed_and_unknown_fields(self):
        malformed = [None, [], {}, {**self.proposal, 'config': {}}, {**self.proposal, 'schema_version': True},
                     {**self.proposal, 'hypothesis': '  '}, {**self.proposal, 'evidence': []},
                     {**self.proposal, 'evidence': ['rounds/002/evaluation.json']},
                     {**self.proposal, 'parameters': {**self.proposal['parameters'], 'scorer': 'other'}},
                     {**self.proposal, 'parameters': {**self.proposal['parameters'], 'binder_length': True}},
                     {**self.proposal, 'parameters': {**self.proposal['parameters'], 'seed_base': 0}},
                     {**self.proposal, 'parameters': {**self.proposal['parameters'], 'recycle_strategy': 'unbounded'}},
                     {**self.proposal, 'action': 'stop'}]
        for proposal in malformed:
            with self.subTest(proposal=proposal), self.assertRaises(RunnerError):
                self.validate(proposal)

    def test_proposal_requires_safe_known_evaluation_paths(self):
        for path in ('../baseline/evaluation.json', '/baseline/evaluation.json',
                     'baseline/../baseline/evaluation.json', 'baseline\\evaluation.json',
                     'baseline//evaluation.json', 'baseline/conversation.md'):
            with self.subTest(path=path), self.assertRaises(RunnerError):
                self.validate({**self.proposal, 'evidence': [path]})
        with self.assertRaises(RunnerError):
            self.validate(prior=[self.proposal['parameters']])
        stop = deepcopy(self.proposal)
        stop['action'] = 'stop'
        del stop['parameters']
        self.assertEqual(self.validate(stop)['action'], 'stop')

    def test_materialization_preserves_fixed_scoring_and_source(self):
        original = deepcopy(self.template)
        result = rules.round_config(self.policy, self.template, self.proposal, 2)
        self.assertEqual(self.template, original)
        self.assertEqual(result['campaign_id'], 'adaptive-test-r002')
        self.assertEqual(result['pipeline_name'], 'screen-r002')
        self.assertEqual(result['candidate_count'], 20)
        self.assertEqual(result['protocol']['binder_length'], 70)
        self.assertEqual(result['protocol']['sampling'], {'jobs': 1, 'designs_per_job': 20, 'batch_size': 1, 'seed_base': 17})
        self.assertEqual(result['project_template']['tools']['rfd4_proteina']['sampling'], result['protocol']['sampling'])
        self.assertEqual(result['project_template']['site']['controller']['walltime'], '08:30:00')
        self.assertEqual(result['project_template']['resources']['walltime'], '02:00:00')
        self.assertEqual(result['target'], original['target'])
        self.assertEqual(result['protocol']['scoring_model'], original['protocol']['scoring_model'])
        self.assertEqual(result['project_template']['tools']['scorer'], original['project_template']['tools']['scorer'])
        self.assertEqual(rules.reserved_gpu_hours(self.policy, self.proposal['parameters']), 4)
        with self.assertRaises(RunnerError):
            rules.round_config(self.policy, self.template, self.proposal, 4)

    def native_project_template(self):
        template = deepcopy(self.template)
        template['project_context'] = {'database': str(self.root / 'campaign.duckdb')}
        template['limits']['gpu_partition'] = 'configured-a100'
        template['project_template']['cluster']['default_partition'] = 'configured-a100'
        template['protocol']['compile_lengths'] = [128, 256]
        template['project_template']['tools']['rfd4_proteina']['runtime']['compile_lengths'] = [128, 256]
        runtime = template['project_template']['tools']['scorer']['runtime']
        runtime.update(dev_source=None, scratch='/tmp/native-scoring')
        template['required_weight_snapshots'] = {}
        template['protocol']['scoring_configuration'] = {
            'model': deepcopy(template['protocol']['scoring_model']),
            'runtime': deepcopy(runtime), 'allow_deprecated': False}
        return template

    def test_native_project_gpu_and_compilation_are_preserved_without_example_defaults(self):
        template = self.native_project_template()
        result = rules.round_config(self.policy, template, self.proposal, 1)
        self.assertEqual(result['limits']['gpu_partition'], 'configured-a100')
        self.assertEqual(result['protocol']['compile_lengths'], [128, 256])
        self.assertEqual(result['protocol']['scoring_configuration'], template['protocol']['scoring_configuration'])
        self.assertEqual(result['project_template']['tools']['scorer'], template['project_template']['tools']['scorer'])
        self.assertEqual(result['required_weight_snapshots'], {})
        with self.assertRaisesRegex(RunnerError, 'positive multiples of 16'):
            changed = deepcopy(template)
            changed['protocol']['compile_lengths'] = [127]
            changed['project_template']['tools']['rfd4_proteina']['runtime']['compile_lengths'] = [127]
            rules.validate_template(self.policy, changed)

    def test_complete_native_scoring_configuration_is_part_of_fixed_identity(self):
        self.template = self.native_project_template()
        work, _ = self.fixture([0.9])
        expected = deepcopy(self.template)
        expected['protocol']['scoring_configuration']['allow_deprecated'] = True
        with self.assertRaisesRegex(RunnerError, 'fingerprint mismatch'):
            self.evaluate(work, expected=expected)

    def test_serial_allocation_reaches_executor_and_reserves_every_worker(self):
        self.proposal['parameters'].update(jobs=2, designs_per_job=10, batch_size=2,
                                          recycle_strategy='thinking_high')
        result = rules.round_config(self.policy, self.template, self.proposal, 1)
        self.assertEqual(rules.parameters(result, self.policy), self.proposal['parameters'])
        self.assertEqual(result['protocol']['sampling'], result['project_template']['tools']['rfd4_proteina']['sampling'])
        self.assertEqual(config_limits(result)['agent_deadline_seconds'], 32400)
        self.assertEqual(rules.reserved_gpu_hours(self.policy, self.proposal['parameters']), 6)
        self.assertEqual(rules.reserved_gpu_hours(self.policy), 6)
        self.assertEqual(rules.minimum_reserved_gpu_hours(self.policy), 4)
        changed = deepcopy(result)
        changed['project_template']['tools']['rfd4_proteina']['sampling']['seed_base'] += 1
        with self.assertRaises(RunnerError):
            config_limits(changed)
        with self.assertRaises(RunnerError):
            rules.validate_template(self.policy, changed)
        changed = deepcopy(result)
        changed['project_template']['tools']['rfd4_proteina']['sampling']['designs_per_job'] = 10.0
        with self.assertRaises(RunnerError):
            config_limits(changed)

    def test_executor_rejects_malformed_project_objects(self):
        paths = [('project_template',), ('project_template', 'tools'),
                 ('project_template', 'tools', 'rfd4_proteina'),
                 ('project_template', 'tools', 'rfd4_proteina', 'runtime'),
                 ('project_template', 'tools', 'rfd4_proteina', 'sampling'),
                 ('project_template', 'site'), ('project_template', 'resources')]
        for path in paths:
            for value in (None, [], 'invalid', False):
                changed = deepcopy(self.template)
                parent = changed
                for key in path[:-1]:
                    parent = parent[key]
                parent[path[-1]] = value
                with self.subTest(path=path, value=value), self.assertRaisesRegex(RunnerError, 'must contain an object'):
                    config_limits(changed)

    def test_minimum_reservation_requires_a_feasible_allocation(self):
        self.policy['parameter_rules']['designs_per_job']['choices'] = [10]
        self.assertEqual(rules.minimum_reserved_gpu_hours(self.policy), 6)
        self.policy['parameter_rules']['batch_size']['choices'] = [3]
        with self.assertRaisesRegex(RunnerError, 'no allocation'):
            rules.minimum_reserved_gpu_hours(self.policy)

    def test_invalid_allocation_cannot_be_silently_repaired(self):
        for updates in ({'jobs': 2}, {'designs_per_job': 10}, {'batch_size': True},
                        {'seed_base': 2147483647}):
            proposal = deepcopy(self.proposal)
            proposal['parameters'].update(updates)
            with self.subTest(updates=updates), self.assertRaises(RunnerError):
                rules.round_config(self.policy, self.template, proposal, 1)
        self.policy['parameter_rules']['batch_size']['choices'].append(3)
        self.proposal['parameters']['batch_size'] = 3
        with self.assertRaisesRegex(RunnerError, 'divide'):
            self.validate()

    def test_scientific_rules_cannot_edit_execution_scoring_or_target(self):
        for path in ('/budget/max_new_candidates', '/candidate_count', '/limits/total_gpus',
                     '/target/hotspots', '/target/structure', '/protocol/scoring_model/seed',
                     '/project_template/tools/rfd4_proteina/runtime/container',
                     '/project_template/tools/scorer/runtime/exec_wrapper',
                     '/protocol/ignored_setting'):
            changed = deepcopy(self.policy)
            changed['parameter_rules']['binder_length']['paths'] = [path]
            with self.subTest(path=path), self.assertRaises(RunnerError):
                rules.validate_template(changed, self.template)

    def test_full_historical_map_and_reviewed_threshold(self):
        work, config = self.fixture([0.75])
        self.policy['objective']['threshold'] = 0.7
        result = self.evaluate(work)
        self.assertTrue(result['goal_reached'])
        self.assertEqual(result['parameters'], rules.parameters(config, self.policy))
        self.assertEqual(result['parameters']['designs_per_job'], 1)
        self.assertEqual(set(result['parameters']), set(self.policy['parameter_rules']))
        prior = deepcopy(self.proposal['parameters'])
        prior['batch_size'] = 2
        self.assertEqual(self.validate(prior=[prior]), self.proposal)

    def test_legacy_policy_and_incomplete_proposal_are_rejected(self):
        self.policy['schema_version'] = 1
        with self.assertRaises(RunnerError):
            self.validate()
        self.policy['schema_version'] = 2
        del self.proposal['parameters']['jobs']
        with self.assertRaises(RunnerError):
            self.validate()

    def test_template_rejects_retries_parallelism_and_unfixed_scorer(self):
        changes = [('limits', 'scientific_retries', 1), ('limits', 'total_gpus', 2),
                   ('limits', 'max_workers', 2), ('protocol', 'primary_metric', 'other'),
                   ('protocol', 'scoring_shards', 2), ('protocol', 'compile_lengths', [80])]
        for section, key, value in changes:
            changed = deepcopy(self.template)
            changed[section][key] = value
            with self.subTest(key=key), self.assertRaises(RunnerError):
                rules.validate_template(self.policy, changed)

    def test_threshold_is_strict_and_baseline_uses_recorded_length_and_count(self):
        work, config = self.fixture([0.8, 0.80000001, 0.2])
        self.template['protocol']['binder_length'] = 90
        result = self.evaluate(work)
        self.assertEqual(result['candidate_count'], 3)
        self.assertEqual(result['parameters']['binder_length'], config['protocol']['binder_length'])
        self.assertEqual(result['passed_count'], 3)
        self.assertEqual(result['qualifying_count'], 1)
        self.assertFalse(result['candidates'][0]['qualifies'])
        self.assertTrue(result['goal_reached'])
        self.assertEqual(result['median_score'], 0.8)

    def test_missing_failed_nonfinite_and_duplicate_scores_are_not_imputed(self):
        work, _ = self.fixture([0.9] * 7)
        self.scores[0]['value'] = 'NaN'
        self.scores[1]['value'] = 'inf'
        self.scores[2]['status'] = 'failed'
        self.scores[3]['value'] = 'not-a-number'
        self.scores[4]['metric'] = 'other'
        self.scores.pop(5)
        self.scores.append(dict(self.scores[-1]))
        self.write_csvs(work)
        result = self.evaluate(work)
        self.assertFalse(result['goal_reached'])
        self.assertEqual(result['scored_count'], 0)
        self.assertIsNone(result['best_score'])
        self.assertEqual(result['exclusions']['nonfinite_score'], 2)
        self.assertEqual(result['exclusions']['missing_score'], 2)
        self.assertEqual(result['exclusions']['duplicate_score'], 1)
        self.assertEqual(result['candidates'][2]['score'], 0.9)
        self.assertFalse(result['candidates'][2]['passed'])
        self.assertIsNone(result['candidates'][6]['score'])
        json.dumps(result, allow_nan=False)

    def test_wrong_replicate_cannot_qualify(self):
        work, _ = self.fixture([0.99])
        self.scores[0]['replicate'] = '1'
        self.write_csvs(work)
        result = self.evaluate(work)
        self.assertFalse(result['goal_reached'])
        self.assertIn('metric_or_replicate_mismatch', result['candidates'][0]['reasons'])

    def test_sequence_range_and_duplicate_validity_filters(self):
        sequences = ['A' * 80, 'A' * 80, 'X' * 80, 'C' * 79, 'D' * 80]
        work, _ = self.fixture([0.99, 0.1, 0.99, 0.99, 1.1], sequences=sequences)
        result = self.evaluate(work)
        self.assertEqual(result['passed_count'], 0)
        self.assertFalse(result['goal_reached'])
        self.assertEqual(result['exclusions'], {'duplicate_sequence': 2, 'invalid_sequence': 1,
                                               'unexpected_length': 1, 'score_out_of_range': 1})
        self.assertEqual(result['candidates'][4]['score'], 1.1)

    def test_duplicate_candidate_ids_preserve_rows_but_cannot_qualify(self):
        work, _ = self.fixture([0.99, 0.99])
        self.candidates[1]['candidate_id'] = 'c0'
        self.scores = self.scores[:1]
        self.write_csvs(work)
        result = self.evaluate(work)
        self.assertEqual(result['candidate_count'], 2)
        self.assertEqual(result['exclusions']['duplicate_candidate_id'], 2)
        self.assertFalse(result['goal_reached'])

    def test_unknown_score_identity_and_count_mismatch_are_refused(self):
        work, _ = self.fixture([0.99, 0.9])
        self.scores[0]['candidate_id'] = 'alien'
        self.write_csvs(work)
        with self.assertRaisesRegex(RunnerError, 'unknown candidate'):
            self.evaluate(work)
        self.scores[0]['candidate_id'] = 'c0'
        self.candidates.pop()
        self.write_csvs(work)
        with self.assertRaisesRegex(RunnerError, 'row count'):
            self.evaluate(work)

    def test_target_and_scoring_mismatch_are_refused(self):
        work, _ = self.fixture([0.9])
        changed = deepcopy(self.template)
        changed['target']['structure_sha256'] = 'f' * 64
        with self.assertRaisesRegex(RunnerError, 'fingerprint mismatch'):
            self.evaluate(work, expected=changed)
        changed = deepcopy(self.template)
        changed['protocol']['scoring_model']['seed'] += 1
        with self.assertRaisesRegex(RunnerError, 'fingerprint mismatch'):
            self.evaluate(work, expected=changed)
        changed = deepcopy(self.template)
        changed['project_template']['tools']['scorer']['runtime']['container'] = '/different/image.sif'
        with self.assertRaisesRegex(RunnerError, 'fingerprint mismatch'):
            self.evaluate(work, expected=changed)

    def test_round_requires_exact_admitted_config_and_matching_handoff(self):
        work, config = self.fixture([0.9])
        changed = deepcopy(config)
        changed['protocol']['sampling']['seed_base'] += 1
        changed['project_template']['tools']['rfd4_proteina']['sampling']['seed_base'] += 1
        with self.assertRaisesRegex(RunnerError, 'admitted configuration'):
            rules.evaluate_run(work, self.policy, label='round-001', expected_config=changed)
        receipt = json.loads((work / 'runner-result.json').read_text())
        receipt['state']['experiment_id'] = 'different-experiment'
        self.dump(work / 'runner-result.json', receipt)
        with self.assertRaisesRegex(RunnerError, 'identities disagree'):
            self.evaluate(work)

    def test_incomplete_receipt_or_changed_immutable_config_is_refused(self):
        work, config = self.fixture([0.9])
        receipt = json.loads((work / 'runner-result.json').read_text())
        receipt['status'] = 'blocked'
        self.dump(work / 'runner-result.json', receipt)
        with self.assertRaisesRegex(RunnerError, 'completed runner'):
            self.evaluate(work)
        receipt['status'] = 'completed'
        self.dump(work / 'runner-result.json', receipt)
        config['historical_qualification_note'] = 'Changed after completion'
        self.dump(work / 'instructions/campaign.json', config)
        with self.assertRaisesRegex(RunnerError, 'configuration hash mismatch'):
            self.evaluate(work)

    def test_baseline_import_is_read_only_and_excludes_native_trees(self):
        work, _ = self.fixture([0.8, 0.91])
        self.dump(work / 'history/sessions/private.jsonl', {'private': 'not a public export'})
        (work / 'project').mkdir()
        (work / 'project/structure.pdb').write_bytes(b'not needed')
        before = {str(path.relative_to(work)): (path.read_bytes(), path.stat().st_mtime_ns)
                  for path in work.rglob('*') if path.is_file()}
        destination = self.root / 'snapshot'
        destination.mkdir()
        result = rules.import_baseline(work, destination, self.policy, self.template)
        after = {str(path.relative_to(work)): (path.read_bytes(), path.stat().st_mtime_ns)
                 for path in work.rglob('*') if path.is_file()}
        self.assertEqual(before, after)
        self.assertTrue(result['goal_reached'])
        self.assertEqual(result['provenance']['source'], str(work))
        self.assertFalse((destination / 'history/sessions').exists())
        self.assertFalse((destination / 'project').exists())
        self.assertEqual((destination / 'conversation.md').read_bytes(), (work / 'conversation.md').read_bytes())
        manifest = json.loads((destination / 'manifest.json').read_text())
        for name, digest in manifest['files'].items():
            self.assertEqual(hashlib.sha256((destination / name).read_bytes()).hexdigest(), digest)
        with self.assertRaisesRegex(RunnerError, 'immutable'):
            rules.import_baseline(work, destination, self.policy, self.template)
        with self.assertRaisesRegex(RunnerError, 'disjoint'):
            rules.import_baseline(work, work / 'snapshot', self.policy, self.template)

    def test_snapshot_hashes_prevent_rescoring_modified_baseline_exports(self):
        work, _ = self.fixture([0.1])
        destination = self.root / 'snapshot'
        rules.import_baseline(work, destination, self.policy, self.template)
        self.scores[0]['value'] = '0.99'
        self.write_csvs(destination)
        with self.assertRaisesRegex(RunnerError, 'snapshot changed'):
            self.evaluate(destination)

    def test_symlink_destination_is_refused(self):
        work, _ = self.fixture([0.1])
        outside = self.root / 'outside'
        outside.mkdir()
        destination = self.root / 'snapshot'
        destination.symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(RunnerError, 'symlink'):
            rules.import_baseline(work, destination, self.policy, self.template)
        self.assertEqual(list(outside.iterdir()), [])

    def test_baseline_rejects_symlink_escape_and_target_tampering(self):
        work, _ = self.fixture([0.9])
        original = (work / 'scores.csv').read_bytes()
        outside = self.root / 'outside.csv'
        outside.write_bytes(original)
        (work / 'scores.csv').unlink()
        (work / 'scores.csv').symlink_to(outside)
        with self.assertRaisesRegex(RunnerError, 'escapes workspace'):
            rules.import_baseline(work, self.root / 'snapshot', self.policy, self.template)
        (work / 'scores.csv').unlink()
        (work / 'scores.csv').write_bytes(original)
        (work / 'instructions/assets/target.structure').write_text('altered')
        with self.assertRaisesRegex(RunnerError, 'immutable source changed'):
            rules.import_baseline(work, self.root / 'snapshot', self.policy, self.template)

    def test_handoff_cannot_reference_private_or_escaping_evidence(self):
        work, _ = self.fixture([0.9])
        state = json.loads((work / 'state.json').read_text())
        state['evidence'].append('../outside.json')
        self.dump(work / 'state.json', state)
        self.dump(self.root / 'outside.json', {'not': 'local evidence'})
        with self.assertRaises(RunnerError):
            self.evaluate(work)
        state['evidence'][-1] = 'history/sessions/private.jsonl'
        self.dump(work / 'state.json', state)
        self.dump(work / 'history/sessions/private.jsonl', {'private': True})
        with self.assertRaisesRegex(RunnerError, 'nonpublic snapshot evidence'):
            rules.import_baseline(work, self.root / 'snapshot', self.policy, self.template)


if __name__ == '__main__':
    unittest.main()
