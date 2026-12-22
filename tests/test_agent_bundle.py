"""Bundle acceptance uses existing native-session fixtures, never live models/jobs."""
from __future__ import annotations

import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[1] / 'instructions'
for path in (ROOT / 'document-test', ROOT / 'adaptive'):
    sys.path.insert(0, str(path))
import test_document_run as relay_fixtures
import test_campaign_run as campaign_fixtures
from bindocracy.agentic.execution import state as store
from bindocracy.agentic.bundle import bundle, launcher, roles


def resolved_example(path):
    spec = yaml.safe_load(path.read_text())
    for field in ('goal', 'campaign'):
        spec[field] = str(path.parent / spec[field])
    spec['documents'] = {name: str(path.parent / value) for name, value in spec['documents'].items()}
    for role in spec['roles'].values():
        role['prompt'] = str(path.parent / role['prompt'])
    return spec


class BundleRelayTests(unittest.TestCase):
    def setUp(self):
        self.fixture = relay_fixtures.DocumentRunTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.spec = resolved_example(ROOT / 'document-test/run.yaml')
        self.spec['campaign'] = str(self.fixture.config_path)
        self.spec['documents'] = {name: str(self.fixture.source / Path(path).relative_to(ROOT / 'document-test'))
                                  for name, path in self.spec['documents'].items()}
        self.spec['roles']['coordinator']['model'] = 'fixture-main'
        self.spec['roles']['researcher']['model'] = 'fixture-literature'
        self.path = self.fixture.root / 'run.yaml'
        self.save()

    def save(self):
        self.path.write_text(yaml.safe_dump(self.spec))

    def call(self, *args, saved=False):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            code = launcher.main(['--work', str(self.fixture.work), *([] if saved else ['--bundle', str(self.path)]), *args])
        self.output, self.errors = output.getvalue(), errors.getvalue()
        return code

    def test_preview_is_side_effect_free_and_shows_role_permissions(self):
        self.assertEqual(self.call(), 0, self.errors)
        preview = json.loads(self.output)
        self.assertEqual(preview['bindings'], {'main': 'coordinator', 'literature': 'researcher'})
        self.assertEqual(preview['roles']['coordinator']['documents'], [])
        self.assertEqual(preview['global_limits']['max_agent_calls'], 3)
        self.assertEqual(preview['gpu_jobs'], 0)
        self.assertFalse(self.fixture.base.exists())
        self.fixture.which.assert_not_called()
        self.fixture.process.assert_not_called()

    def test_shared_launcher_runs_existing_relay_with_role_models_and_reports(self):
        self.assertEqual(self.call('--execute'), 0, self.errors)
        work = self.fixture.work
        result = store.load_json(work / 'run-result.json')
        self.assertEqual((result['status'], result['agent_calls'], result['gpu_jobs_submitted']), ('passed', 3, 0))
        models = [args[args.index('--model') + 1] for args, _ in self.fixture.calls]
        self.assertEqual(models, ['fixture-main', 'fixture-literature', 'fixture-main'])
        self.assertEqual(store.load_json(work / 'generation-config.json')['protocol']['binder_length'], 90)
        self.assertEqual(store.load_json(work / 'generation-config.json')['protocol']['sampling']['seed_base'], 173)
        runtime = roles.load(work)
        self.assertEqual(runtime['bindings']['literature'], 'researcher')
        roles.verify_budget(work)
        bundle.verify(work)
        for phase in ('main-request', 'main-config'):
            context = store.load_json(work / 'phases' / phase / 'request.json')
            self.assertFalse(any('/docs/' in name or '/bundle/documents/' in name for name in context['allowed_inputs']))
        for suffix in ('md', 'jsonl'):
            transcript = (work / f'conversation.{suffix}').read_text()
            self.assertIn('brief-001', transcript)
            self.assertNotIn('PRIVATE_FIXTURE', transcript)
        self.assertEqual(self.call('--report-only', saved=True), 0, self.errors)
        self.assertEqual(len(self.fixture.calls), 3)
        self.assertTrue((work / 'REPORT.html').is_file())
        self.assertEqual(self.call('--resume', saved=True), 1)
        self.assertIn('cannot resume', self.errors)
        self.assertEqual(len(self.fixture.calls), 3)

    def test_changed_snapshot_blocks_report_without_model_call(self):
        self.assertEqual(self.call('--execute'), 0, self.errors)
        prompt = self.fixture.work / 'bundle/roles/coordinator.md'
        prompt.chmod(0o600)
        prompt.write_text('Unreviewed replacement')
        self.assertEqual(self.call('--report-only', saved=True), 1)
        self.assertIn('snapshot changed', self.errors)
        self.assertEqual(len(self.fixture.calls), 3)

    def test_invalid_configuration_fails_before_creating_workspace(self):
        original = copy.deepcopy(self.spec)
        changes = [
            lambda s: s.update(unknown=True),
            lambda s: s['workflow'].update(kind='dynamic-agents'),
            lambda s: s['roles'].update(unbound=copy.deepcopy(s['roles']['coordinator'])),
            lambda s: s['roles']['coordinator'].update(tools=['read', 'bash']),
            lambda s: s['roles']['coordinator'].update(documents=['general']),
            lambda s: s['roles']['researcher'].update(documents=['missing']),
            lambda s: s['roles']['coordinator'].update(model=' '),
            lambda s: s['roles']['coordinator'].update(turn_timeout_seconds=True),
            lambda s: s['roles']['coordinator'].update(turn_timeout_seconds=181),
            lambda s: s['limits'].update(max_agent_calls=4),
            lambda s: s['limits'].update(max_elapsed_seconds=300),
        ]
        for change in changes:
            with self.subTest(change=changes.index(change)):
                self.spec = copy.deepcopy(original)
                change(self.spec)
                self.save()
                self.assertEqual(self.call('--execute'), 1)
                self.assertFalse(self.fixture.base.exists())
        self.fixture.process.assert_not_called()
        self.fixture.which.assert_not_called()

    def test_duplicate_yaml_keys_are_not_silently_overwritten(self):
        with self.path.open('a') as output:
            output.write('\nname: another-name\n')
        self.assertEqual(self.call(), 1)
        self.assertIn('unique strings', self.errors)
        self.assertFalse(self.fixture.base.exists())

    def test_declared_source_mismatch_is_rejected(self):
        different = self.fixture.root / 'different.md'
        different.write_text('A different document')
        self.spec['documents']['general'] = str(different)
        self.save()
        self.assertEqual(self.call(), 1)
        self.assertIn('match the two campaign source documents', self.errors)
        self.fixture.process.assert_not_called()

    def test_symlink_prompt_is_rejected(self):
        alias = self.fixture.root / 'alias.md'
        alias.symlink_to(self.spec['roles']['coordinator']['prompt'])
        self.spec['roles']['coordinator']['prompt'] = str(alias)
        self.save()
        self.assertEqual(self.call(), 1)
        self.assertIn('regular local file', self.errors)
        self.fixture.process.assert_not_called()


class BundleCampaignTests(unittest.TestCase):
    def setUp(self):
        self.fixture = campaign_fixtures.CampaignRunTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.spec = resolved_example(ROOT / 'adaptive/run.yaml')
        self.spec['campaign'] = str(self.fixture.config_path)
        self.path = self.fixture.root / 'run.yaml'
        self.path.write_text(yaml.safe_dump(self.spec))

    def test_adaptive_preview_exposes_full_permissions_without_activation(self):
        selected = bundle.load(self.path)
        prepared = launcher.prepare(selected)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            launcher.preview(self.fixture.work, 'adaptive-campaign', selected.runtime, prepared[0], prepared)
        result = json.loads(output.getvalue())
        self.assertTrue({'jobs', 'designs_per_job', 'batch_size'} <= set(result['parameter_rules']))
        self.assertEqual(result['campaign_budget']['max_elapsed_seconds'], self.spec['limits']['max_elapsed_seconds'])
        self.assertFalse(self.fixture.work.exists())


if __name__ == '__main__':
    unittest.main()
