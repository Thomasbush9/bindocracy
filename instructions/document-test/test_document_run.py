"""Offline end-to-end relay tests: native event fixtures, never live OMP or GPU jobs."""
from __future__ import annotations

import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

HERE = Path(__file__).resolve().parent
from bindocracy.agentic.document import settings, workflow
from bindocracy.agentic.execution import harness
from bindocracy.agentic.execution import state as store

SPEC = importlib.util.spec_from_file_location('document_test_runner', HERE / 'run.py')
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


class DocumentRunTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='document relay ')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / 'source'
        self.source.mkdir()
        self.config = store.load_json(HERE / 'config.json')
        self.config_path = self.source / 'config.json'
        store.atomic_json(self.config_path, self.config)
        for name in [*self.config['documents'], self.config['template'], self.config['expectations']]:
            target = self.source / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(HERE / name, target)
        self.base = self.root / 'user-agent'
        self.work = self.base / 'relay with spaces'
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.which = self.stack.enter_context(patch.object(runner.shutil, 'which', return_value='/mock/omp'))
        self.process = self.stack.enter_context(patch.object(harness.subprocess, 'Popen', side_effect=self.fake_process))
        self.kill = self.stack.enter_context(patch.object(harness.os, 'killpg'))
        self.calls = []
        self.actions = []
        self.timeout = False
        self.no_journal = False

    def call(self, *args):
        self.stdout, self.stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(self.stdout), contextlib.redirect_stderr(self.stderr):
            return runner.main(['--work', str(self.work), '--config', str(self.config_path), *args])

    def message(self, area):
        phase = area.name
        common = {'schema_version': 1, 'fixture': self.config['fixture']}
        if phase == 'main-request':
            return dict(common, message_id='request-001', **{'from': 'main'}, to='literature', in_reply_to=None,
                        questions=['Find the required length and seed, and explain which document controls.'],
                        requested_parameters=['binder_length', 'seed_base'])
        if phase == 'literature':
            oracle = store.load_json(self.source / self.config['expectations'])
            findings = []
            for parameter, expected in oracle['required'].items():
                citation = {key: expected[key] for key in ('document', 'section', 'quote')}
                findings.append({'id': parameter + '-finding', 'parameter': parameter, 'value': expected['value'],
                                 'citation': citation, 'explanation': 'The requested fixture row supplies this requirement.'})
            return dict(common, message_id='brief-001', **{'from': 'literature'}, to='main', in_reply_to='request-001',
                        summary='Fixture requirements override illustrative defaults.', findings=findings,
                        precedence={'rationale': 'The benchmark protocol explicitly overrides general examples.',
                                    'citations': [oracle['precedence'], {'document': self.config['documents'][0],
                                    'section': 'Illustrative defaults', 'quote': '| binder_length | 80 |'}]})
        brief = store.load_json(area / 'inbox/brief.json')
        return dict(common, message_id='proposal-001', **{'from': 'main'}, to='supervisor', in_reply_to='brief-001',
                    parameters={finding['parameter']: finding['value'] for finding in brief['findings']},
                    evidence=[{'parameter': finding['parameter'], 'finding_id': finding['id']} for finding in brief['findings']],
                    rationale='Apply the cited synthetic requirements, not scientific optimality claims.')

    def fake_process(self, args, **kwargs):
        self.calls.append((args, kwargs))
        area = Path(kwargs['cwd'])
        context = store.load_json(area / 'request.json')
        session_id = args[args.index('--session-id') + 1]
        entries = [{'type': 'session', 'id': session_id},
                   {'type': 'message', 'id': 'u1', 'message': {'role': 'user', 'content': args[-1]}},
                   {'type': 'message', 'id': 'private', 'message': {'role': 'assistant', 'content': [
                       {'type': 'thinking', 'thinking': 'PRIVATE_FIXTURE'},
                       {'type': 'text', 'channel': 'analysis', 'text': 'PRIVATE_CHANNEL_FIXTURE'}]}}]
        for index, path in enumerate(context['allowed_inputs']):
            identity = 'read-' + str(index)
            entries += [
                {'type': 'message', 'id': 'a-' + identity, 'message': {'role': 'assistant', 'content': [
                    {'type': 'toolCall', 'id': identity, 'name': 'read', 'arguments': {'path': path}}]}},
                {'type': 'message', 'id': 't-' + identity, 'message': {'role': 'toolResult', 'toolName': 'read',
                    'toolCallId': identity, 'isError': False,
                    'content': [{'type': 'text', 'text': Path(path).read_text(encoding='utf-8')}]}}
            ]
        message = self.message(area)
        if self.actions:
            self.actions.pop(0)(area, entries, message)
        entries.append({'type': 'message', 'id': 'final', 'message': {'role': 'assistant',
                        'content': [{'type': 'text', 'text': json.dumps(message)}]}})
        if not self.no_journal:
            (area / 'history/sessions' / f'fixture_{session_id}.jsonl').write_text(
                ''.join(json.dumps(entry) + '\n' for entry in entries), encoding='utf-8')
        kwargs['stdout'].write('Offline process fixture only\n')
        process = Mock(pid=123456, returncode=-15 if self.timeout else 0)
        process.poll.return_value = None
        if self.timeout:
            process.wait.side_effect = [subprocess.TimeoutExpired(args, 180), -15]
        else:
            process.wait.return_value = 0
        return process

    def test_preview_has_no_workspace_model_or_executable_probe(self):
        self.assertEqual(self.call(), 0, self.stderr.getvalue())
        self.assertEqual(json.loads(self.stdout.getvalue())['action'], 'preview')
        self.assertFalse(self.base.exists())
        self.process.assert_not_called()
        self.which.assert_not_called()

    def test_relay_passes_and_preserves_public_evidence_and_private_boundary(self):
        self.assertEqual(self.call('--execute'), 0, self.stderr.getvalue())
        self.assertEqual(len(self.calls), 3)
        result = store.load_json(self.work / 'run-result.json')
        self.assertEqual((result['status'], result['agent_calls'], result['gpu_jobs_submitted']), ('passed', 3, 0))
        self.assertFalse(result['history_warnings'])
        generated = store.load_json(self.work / 'generation-config.json')
        self.assertEqual(generated['protocol']['binder_length'], 90)
        self.assertEqual(generated['protocol']['sampling']['seed_base'], 173)
        self.assertEqual(generated['project_template']['tools']['rfd4_proteina']['sampling']['seed_base'], 173)
        for args, options in self.calls:
            self.assertEqual(args[args.index('--tools') + 1], 'read')
            self.assertNotIn('bindocracy', args)
            self.assertTrue(options['pass_fds'])
            self.assertNotIn('state.json', args[-1])
            self.assertNotIn('resubmit scientific work', args[-1])
        for phase in ('main-request', 'main-config'):
            context = store.load_json(self.work / 'phases' / phase / 'request.json')
            self.assertNotIn('documents', context)
            self.assertFalse(any('/inputs/' in path or '/docs/' in path for path in context['allowed_inputs']))
        final = self.work / 'phases/main-config/inbox'
        for name in ('request', 'brief'):
            self.assertEqual((final / (name + '.json')).read_bytes(), (self.work / 'messages' / (name + '.json')).read_bytes())
        for suffix in ('md', 'jsonl'):
            text = (self.work / ('conversation.' + suffix)).read_text()
            self.assertNotIn('PRIVATE_FIXTURE', text)
            self.assertNotIn('PRIVATE_CHANNEL_FIXTURE', text)
            self.assertIn('brief-001', text)
        events = [json.loads(line) for line in (self.work / 'conversation.jsonl').read_text().splitlines()]
        self.assertEqual(list(dict.fromkeys(event['phase'] for event in events)), list(name for name, _, _ in settings.PHASES))
        self.assertIn('<h2>PASSED</h2>', (self.work / 'REPORT.html').read_text())
        self.assertEqual(self.work.stat().st_mode & 0o777, 0o700)

    def test_wrong_literature_value_is_transferred_then_graded_not_repaired(self):
        def wrong(area, entries, message):
            message['findings'][0]['value'] = 80
        self.actions = [lambda *args: None, wrong]
        self.assertEqual(self.call('--execute'), 1)
        self.assertEqual(len(self.calls), 3)
        self.assertEqual(store.load_json(self.work / 'messages/proposal.json')['parameters']['binder_length'], 80)
        self.assertIn('binder_length_finding', self.failed_checks())
        self.assertNotIn('evidence_handoff', self.failed_checks())

    def failed_checks(self):
        return {check['name'] for check in store.load_json(self.work / 'evaluation.json')['checks'] if not check['passed']}

    def test_main_ignores_brief_is_distinguishable_from_retrieval_failure(self):
        def wrong(area, entries, message):
            message['parameters']['seed_base'] = 42
        self.actions = [lambda *args: None, lambda *args: None, wrong]
        self.assertEqual(self.call('--execute'), 1)
        self.assertIn('evidence_handoff', self.failed_checks())
        self.assertNotIn('seed_base_finding', self.failed_checks())
        self.assertEqual(len(self.calls), 3)

    def test_forbidden_read_stops_before_literature_even_if_tool_errors(self):
        def forbidden(area, entries, message):
            entries += [{'type': 'message', 'id': 'forbidden', 'message': {'role': 'assistant', 'content': [
                {'type': 'toolCall', 'id': 'x', 'name': 'read', 'arguments': {'path': str(self.work / 'inputs/expectations.json')}}]}},
                {'type': 'message', 'id': 'error', 'message': {'role': 'toolResult', 'toolCallId': 'x', 'toolName': 'read',
                 'isError': True, 'content': [{'type': 'text', 'text': 'No access'}]}}]
        self.actions = [forbidden]
        self.assertEqual(self.call('--execute'), 1)
        self.assertEqual(len(self.calls), 1)
        self.assertIn('Unauthorized', store.load_json(self.work / 'run-result.json')['reason'])
        self.assertFalse((self.work / 'messages/request.json').exists())

    def test_missing_successful_input_read_stops_handoff(self):
        def missing(area, entries, message):
            entries[:] = [entry for entry in entries if entry.get('message', {}).get('role') != 'toolResult']
        self.actions = [missing]
        self.assertEqual(self.call('--execute'), 1)
        self.assertIn('not successfully read', store.load_json(self.work / 'run-result.json')['reason'])
        self.assertEqual(len(self.calls), 1)

    def test_invalid_envelope_is_preserved_but_not_delivered(self):
        def invalid(area, entries, message):
            message['extra'] = 'unsupported'
        self.actions = [invalid]
        self.assertEqual(self.call('--execute'), 1)
        self.assertTrue((self.work / 'phases/main-request/response.json').exists())
        self.assertFalse((self.work / 'messages/request.json').exists())
        self.assertEqual(len(self.calls), 1)

    def test_timeout_stops_without_retry_or_next_role(self):
        self.timeout = True
        self.assertEqual(self.call('--execute'), 1)
        self.assertEqual(len(self.calls), 1)
        self.assertIn('timeout', store.load_json(self.work / 'run-result.json')['reason'])
        self.kill.assert_called_once()
        self.assertIn('<h2>FAILED</h2>', (self.work / 'REPORT.html').read_text())

    def test_missing_native_history_never_passes(self):
        self.no_journal = True
        self.assertEqual(self.call('--execute'), 1)
        self.assertEqual(len(self.calls), 1)
        self.assertIn('history incomplete', store.load_json(self.work / 'run-result.json')['reason'])
        self.assertTrue(store.load_json(self.work / 'run-result.json')['history_warnings'])

    def test_modified_input_stops_without_followup(self):
        def corrupt(area, entries, message):
            source = self.work / 'inputs' / self.config['documents'][0]
            source.chmod(0o600)
            source.write_text('Changed after snapshot')
        self.actions = [corrupt]
        self.assertEqual(self.call('--execute'), 1)
        self.assertEqual(len(self.calls), 1)
        self.assertIn('Immutable input', store.load_json(self.work / 'run-result.json')['reason'])

    def test_deadline_prevents_next_activation(self):
        now = [1_800_000_000.0]
        self.stack.enter_context(patch.object(workflow.time, 'time', side_effect=lambda: now[0]))
        self.actions = [lambda *args: now.__setitem__(0, now[0] + 601)]
        self.assertEqual(self.call('--execute'), 1)
        self.assertEqual(len(self.calls), 1)
        self.assertIn('deadline', store.load_json(self.work / 'run-result.json')['reason'])

    def test_report_only_is_offline_and_locked_and_does_not_regrade(self):
        self.assertEqual(self.call('--execute'), 0)
        self.process.reset_mock()
        self.which.reset_mock()
        before = (self.work / 'evaluation.json').read_bytes()
        self.config_path.unlink()
        self.assertEqual(self.call('--report-only'), 0)
        self.assertEqual(before, (self.work / 'evaluation.json').read_bytes())
        with settings.lock(self.work):
            self.assertEqual(self.call('--report-only'), 1)
            self.assertIn('lock', self.stderr.getvalue())
        self.process.assert_not_called()
        self.which.assert_not_called()

    def test_existing_workspace_is_never_replayed(self):
        self.assertEqual(self.call('--execute'), 0)
        self.assertEqual(self.call('--execute'), 1)
        self.assertEqual(len(self.calls), 3)
        self.assertIn('fresh directory', self.stderr.getvalue())

    def test_stale_oracle_invalid_limits_and_unsafe_sources_are_rejected_before_launch(self):
        original = copy.deepcopy(self.config)
        for updates in ({'limits': dict(original['limits'], max_agent_calls=4)},
                        {'limits': dict(original['limits'], turn_timeout_seconds=True)},
                        {'documents': ['../outside.md', original['documents'][1]]},
                        {'documents': ['./docs/GENERAL_GUIDE.md', original['documents'][1]]}):
            with self.subTest(updates=updates):
                store.atomic_json(self.config_path, dict(original, **updates))
                self.assertEqual(self.call('--execute'), 1)
                self.assertFalse(self.work.exists())
        store.atomic_json(self.config_path, original)
        protocol = self.source / original['documents'][1]
        protocol.write_text(protocol.read_text().replace('| LUMINA-7 | 90 | 173 |', '| LUMINA-7 | 90 | 174 |'))
        self.assertEqual(self.call('--execute'), 1)
        self.assertFalse(self.work.exists())
        self.process.assert_not_called()

    def test_template_cannot_smuggle_execution_settings(self):
        path = self.source / self.config['template']
        template = store.load_json(path)
        template['runtime'] = {'command': 'not authorized'}
        store.atomic_json(path, template)
        self.assertEqual(self.call('--execute'), 1)
        self.assertFalse(self.work.exists())
        self.process.assert_not_called()

    def test_missing_omp_does_not_create_workspace(self):
        self.which.return_value = None
        self.assertEqual(self.call('--execute'), 1)
        self.assertFalse(self.work.exists())
        self.process.assert_not_called()


if __name__ == '__main__':
    unittest.main()
