"""Offline orchestration tests, not scientific validation or model requests."""
from __future__ import annotations

import contextlib
import fcntl
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from bindocracy.agentic.execution import harness, monitor, transcript
from bindocracy.agentic.execution import state as store

SPEC = importlib.util.spec_from_file_location('gfp_runner', Path(__file__).with_name('run.py'))
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


class Clock:
    def __init__(self):
        self.now = 1_800_000_000.0
        self.sleeps = []

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='gfp runner tests ')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.base = self.root / 'user-agent'
        self.base.mkdir()
        self.source = self.root / 'source instructions'
        self.source.mkdir()
        for name in ('PLAN.md', 'STATUS.md', 'ROLE.md'):
            (self.source / name).write_text(f'Original {name}\n', encoding='utf-8')
        self.config = json.loads((Path(__file__).parent / 'campaign.json').read_text())
        self.config.update(campaign_id='fixture-campaign', policy='fixture only')
        (self.source / 'assets').mkdir()
        for name in store.target_assets(self.config):
            (self.source / name).write_text('Offline immutable asset fixture\n')
        for key in ('structure', 'fasta', 'metadata'):
            self.config['target'][key + '_sha256'] = store.digest(self.source / self.config['target'][key])
        (self.source / 'campaign.json').write_text(json.dumps(self.config))
        self.work = self.base / 'new campaign with spaces'
        self.clock = Clock()
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(store, 'TEMPLATES', self.source))
        self.stack.enter_context(patch.object(runner, 'EXAMPLE_CONFIG', self.source / 'campaign.json'))
        self.stack.enter_context(patch.object(runner.time, 'time', self.clock.time))
        self.stack.enter_context(patch.object(runner.time, 'sleep', self.clock.sleep))
        self.stack.enter_context(patch.object(runner.shutil, 'which', side_effect=lambda name, **kw: '/mock bin/' + name))
        self.process = self.stack.enter_context(patch.object(harness.subprocess, 'Popen'))
        self.killpg = self.stack.enter_context(patch.object(runner.os, 'killpg'))
        self.actions = []
        self.calls = []
        self.process.side_effect = self.fake_process
        self.observations = []
        self.observer = self.stack.enter_context(patch.object(monitor, 'observe', side_effect=self.fake_observation))

    def fake_observation(self, work, state, **kwargs):
        kind = self.observations.pop(0) if self.observations else 'completed'
        directory = work / 'history/observations'
        directory.mkdir(exist_ok=True)
        path = directory / f'{len(list(directory.iterdir())) + 1:06d}.json'
        value = {'kind': kind, 'reason': f'Fixture {kind}', 'path': str(path.relative_to(work)),
                 'result': {'digest': 'fixture-experiment', 'state': 'COMPLETED' if kind == 'completed' else 'RUNNING'}}
        store.atomic_json(path, value)
        return value

    def call(self, *options):
        self.stdout, self.stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(self.stdout), contextlib.redirect_stderr(self.stderr):
            return runner.main(['--work', str(self.work), *options])

    def fake_process(self, args, **kwargs):
        self.calls.append((args, kwargs))
        work = Path(kwargs['cwd'])
        session_id = args[args.index('--session-id') + 1]
        journal = work / 'history' / 'sessions' / f'fixture_{session_id}.jsonl'
        entries = [
            {'type': 'title', 'title': 'private metadata'},
            {'type': 'session', 'id': session_id},
            {'type': 'message', 'id': 'u1', 'message': {'role': 'user', 'content': args[-1]}},
            {'type': 'message', 'id': 'a1', 'message': {'role': 'assistant', 'content': [
                {'type': 'thinking', 'thinking': 'PRIVATE_THOUGHT'},
                {'type': 'text', 'text': 'Public fixture message'},
                {'type': 'toolCall', 'id': 't1', 'name': 'read', 'arguments': {'path': 'state.json'}}]}},
            {'type': 'message', 'id': 't1', 'message': {'role': 'toolResult', 'toolName': 'read',
                'toolCallId': 't1', 'content': [{'type': 'text', 'text': 'Public fixture tool result'}]}},
        ]
        journal.write_text(''.join(json.dumps(entry) + '\n' for entry in entries))
        kwargs['stdout'].write('Partial output retained\n')
        action = self.actions.pop(0) if self.actions else self.blocked
        outcome = action(work)
        instance = unittest.mock.Mock()
        instance.pid = 123456
        instance.returncode = outcome if isinstance(outcome, int) else -15
        instance.poll.return_value = None
        if isinstance(outcome, Exception):
            instance.wait.side_effect = [outcome, -15]
        else:
            instance.wait.return_value = outcome
        return instance

    def blocked(self, work):
        store.atomic_json(work / 'state.json', {'status': 'blocked', 'reason': 'Offline fixture stops here'})
        return 0

    def monitoring(self, work):
        (work / 'handoff.txt').write_text('Offline fixture handoff')
        store.atomic_json(work / 'state.json', {'status': 'monitoring', 'campaign_id': 'fixture-campaign',
                                              'experiment_id': 'fixture-experiment', 'evidence': ['handoff.txt']})
        return 0

    def completed_fixture(self, work):
        """Only exercise the file/ID contract; these rows are NOT scientific results."""
        (work / 'REPORT.md').write_text('Synthetic contract fixture, not scientific evidence.\n')
        (work / 'decisions.jsonl').write_text('{"kind":"offline contract fixture"}\n')
        (work / 'artifacts.json').write_text('{"fixture":true}\n')
        (work / 'candidates.csv').write_text('candidate_id,sequence\n'
            + ''.join(f'fixture-{i},SYNTHETICFIXTURE\n' for i in range(100)))
        (work / 'scores.csv').write_text('candidate_id,value,status,replicate,metric\n'
            + ''.join(f'fixture-{i},0.5,ok,0,esmfold2_iptm\n' for i in range(100)))
        store.atomic_json(work / 'state.json', {'status': 'completed', 'campaign_id': 'fixture-campaign',
            'experiment_id': 'fixture-experiment', 'evidence': ['REPORT.md', 'decisions.jsonl',
                'artifacts.json', 'candidates.csv', 'scores.csv']})
        return 0

    def test_preview_is_side_effect_free_without_executables(self):
        with patch.object(runner.shutil, 'which', return_value=None):
            self.assertEqual(self.call(), 0)
        self.assertFalse(self.work.exists())
        self.assertEqual(list(self.base.iterdir()), [])
        self.process.assert_not_called()
        preview = json.loads(self.stdout.getvalue())
        self.assertEqual(preview['request']['candidate_count'], 100)
        self.assertIn('@' + str(self.work / 'instructions' / 'PLAN.md'), preview['argv'])

    def test_execute_uses_private_snapshots_explicit_tools_and_space_safe_argv(self):
        self.assertEqual(self.call('--execute', '--model', 'provider/model'), 1)
        self.assertEqual(len(self.calls), 1)
        args, kwargs = self.calls[0]
        self.assertEqual(args[args.index('--tools') + 1], 'read,write,edit,bash,grep,glob')
        self.assertIn('--no-tools', args)
        self.assertIn('--no-rules', args)
        self.assertIn('--no-context-files', args)
        self.assertNotIn('--continue', args)
        self.assertNotIn('--no-session', args)
        self.assertEqual(args[args.index('--model') + 1], 'provider/model')
        self.assertEqual(args[-2], '@' + str(self.work / 'instructions/PLAN.md'))
        self.assertEqual(kwargs['cwd'], self.work)
        self.assertEqual(kwargs['env']['PATH'].split(os.pathsep)[0], str(Path(runner.sys.executable).parent))
        self.assertFalse(self.work.stat().st_mode & 0o077)
        self.assertFalse((self.work / 'history/sessions').stat().st_mode & 0o077)
        request = store.load_json(self.work / 'request.json')
        self.assertEqual(request['runtime']['python_executable'], os.path.abspath(runner.sys.executable))
        self.assertEqual((self.work / 'instructions/PLAN.md').read_bytes(), (self.source / 'PLAN.md').read_bytes())
        record = store.load_json(self.work / 'history/turns/000001/invocation.json')
        self.assertEqual(record['exit_code'], 0)
        self.assertIn('finished_at', record)
        self.assertEqual(record['argv'], args)
        self.assertEqual(store.load_json(self.work / 'runner-result.json')['status'], 'blocked')

    def test_pending_polls_use_no_models_and_completion_wakes_once(self):
        self.actions = [self.monitoring, self.completed_fixture]
        self.observations = ['pending'] * 10 + ['completed']
        self.assertEqual(self.call('--execute'), 0)
        self.assertEqual(self.clock.sleeps, [60] * 10)
        self.assertEqual(self.observer.call_count, 11)
        self.assertEqual(len(self.calls), 2)
        first, second = [args for args, _ in self.calls]
        self.assertNotEqual(first[first.index('--session-id') + 1], second[second.index('--session-id') + 1])
        self.assertTrue(second[-2].endswith('/STATUS.md'))
        self.assertEqual(store.load_json(self.work / 'history/turns/000002/invocation.json')['activation']['kind'],
                         'completed')
        self.assertTrue((self.work / 'REPORT.html').is_file())

    def test_failure_wakes_once_without_waiting_or_resubmission(self):
        self.actions = [self.monitoring, self.blocked]
        self.observations = ['failed']
        self.assertEqual(self.call('--execute'), 1)
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.clock.sleeps, [])
        self.assertEqual(store.load_json(self.work / 'runner-result.json')['status'], 'blocked')
        self.assertEqual(store.load_json(self.work / 'history/turns/000002/invocation.json')['activation']['kind'],
                         'failed')

    def test_transient_status_error_recovers_without_an_agent(self):
        self.actions = [self.monitoring, self.completed_fixture]
        self.observations = ['observation_error', 'pending', 'observation_error', 'completed']
        self.assertEqual(self.call('--execute'), 0)
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.observer.call_count, 4)

    def test_repeated_status_errors_wake_one_diagnostic_agent(self):
        self.actions = [self.monitoring, self.blocked]
        self.observations = ['observation_error'] * 3
        self.assertEqual(self.call('--execute'), 1)
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.clock.sleeps, [60, 60])
        self.assertEqual(store.load_json(self.work / 'history/turns/000002/invocation.json')['activation']['kind'],
                         'observation_error')

    def test_terminal_reviewer_cannot_create_an_automatic_model_loop(self):
        self.actions = [self.monitoring, self.monitoring]
        self.observations = ['failed']
        self.assertEqual(self.call('--execute'), 1)
        self.assertEqual(len(self.calls), 2)
        self.assertIn('Terminal review', store.load_json(self.work / 'runner-result.json')['reason'])

    def test_resume_waiting_run_does_not_invoke_preparation_again(self):
        self.actions = [self.monitoring, self.completed_fixture]
        self.observations = ['pending', 'completed']
        with patch.object(runner.time, 'sleep', side_effect=KeyboardInterrupt):
            self.assertEqual(self.call('--execute'), 1)
        deadline = store.load_json(self.work / 'runner-metadata.json')['deadline_epoch']
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.call('--execute', '--resume'), 0)
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(store.load_json(self.work / 'runner-metadata.json')['deadline_epoch'], deadline)
        self.assertEqual(self.call('--execute', '--resume'), 0)
        self.assertEqual(len(self.calls), 2)

    def test_terminal_reviewer_cannot_switch_campaign_identity(self):
        def wrong_identity(work):
            self.completed_fixture(work)
            state = store.load_json(work / 'state.json')
            state['campaign_id'] = 'other-campaign'
            store.atomic_json(work / 'state.json', state)
            return 0
        self.actions = [self.monitoring, wrong_identity]
        self.assertEqual(self.call('--execute'), 1)
        self.assertEqual(len(self.calls), 2)
        self.assertIn('changed the approved campaign identity',
                      store.load_json(self.work / 'runner-result.json')['reason'])

    def test_harness_cannot_modify_immutable_instructions(self):
        def tamper(work):
            self.monitoring(work)
            path = work / 'instructions/PLAN.md'
            path.chmod(0o600)
            path.write_text('Unapproved changed prompt')
            return 0
        self.actions = [tamper]
        self.assertEqual(self.call('--execute'), 1)
        self.assertEqual(len(self.calls), 1)
        self.observer.assert_not_called()

    def test_pending_deadline_generates_report_without_agent_wakeup(self):
        self.actions = [self.monitoring]
        self.observations = ['pending']
        def expire(seconds):
            self.clock.now += store.MAX_ELAPSED
        with patch.object(runner.time, 'sleep', side_effect=expire):
            self.assertEqual(self.call('--execute'), 1)
        self.assertEqual(len(self.calls), 1)
        result = store.load_json(self.work / 'runner-result.json')
        self.assertEqual(result['status'], 'deadline')
        self.assertFalse(result['jobs_cancelled_by_runner'])
        self.assertTrue((self.work / 'REPORT.html').is_file())

    def test_incomplete_preparation_stops_instead_of_repeated_model_calls(self):
        def incomplete(work):
            self.monitoring(work)
            state = store.load_json(work / 'state.json')
            state.pop('experiment_id')
            store.atomic_json(work / 'state.json', state)
            return 0
        self.actions = [incomplete]
        self.assertEqual(self.call('--execute'), 1)
        self.assertEqual(len(self.calls), 1)
        self.observer.assert_not_called()
        self.assertIn('Preparation', store.load_json(self.work / 'runner-result.json')['reason'])
        self.actions = [self.completed_fixture]
        self.assertEqual(self.call('--execute', '--resume'), 0)
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(store.load_json(self.work / 'history/turns/000002/invocation.json')['activation']['kind'],
                         'resume')

    def test_report_only_never_invokes_harness_or_status(self):
        self.call('--execute')
        self.process.reset_mock()
        self.observer.reset_mock()
        with patch.object(runner.shutil, 'which', return_value=None):
            self.assertEqual(self.call('--report-only'), 0)
        self.process.assert_not_called()
        self.observer.assert_not_called()
        self.assertTrue((self.work / 'REPORT.html').is_file())

    def test_resume_preserves_original_config_deadline_and_logs(self):
        self.call('--execute')
        metadata_before = (self.work / 'runner-metadata.json').read_bytes()
        invocation_before = (self.work / 'history/turns/000001/invocation.json').read_bytes()
        asset_before = (self.work / 'instructions' / self.config['target']['structure']).read_bytes()
        (self.source / self.config['target']['structure']).write_text('Changed source asset')
        (self.source / 'campaign.json').write_text('{"policy":"changed source"}')
        (self.source / 'STATUS.md').write_text('Changed source')
        self.clock.now += 300
        self.call('--execute', '--resume')
        self.assertEqual((self.work / 'runner-metadata.json').read_bytes(), metadata_before)
        self.assertEqual((self.work / 'instructions' / self.config['target']['structure']).read_bytes(), asset_before)
        self.assertEqual((self.work / 'history/turns/000001/invocation.json').read_bytes(), invocation_before)
        self.assertIn('Original STATUS.md', (self.work / 'history/turns/000002/prompt.txt').read_text())
        self.assertEqual(store.load_json(self.work / 'instructions/campaign.json')['policy'], 'fixture only')
        count = len(self.calls)
        self.assertEqual(self.call('--execute'), 1)
        self.assertEqual(len(self.calls), count)

    def test_concurrent_resume_does_not_launch_or_overwrite_result(self):
        self.call('--execute')
        previous = (self.work / 'runner-result.json').read_bytes()
        fd = os.open(self.work, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertEqual(self.call('--execute', '--resume'), 1)
            self.assertIn('holds this workspace lock', self.stderr.getvalue())
        finally:
            os.close(fd)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual((self.work / 'runner-result.json').read_bytes(), previous)

    def test_resume_rejects_tampered_snapshot_and_model_change(self):
        self.call('--execute', '--model', 'original-model')
        self.assertEqual(self.call('--execute', '--resume', '--model', 'changed-model'), 1)
        snapshot = self.work / 'instructions/campaign.json'
        snapshot.chmod(0o600)
        snapshot.write_text('{"changed":true}')
        self.assertEqual(self.call('--execute', '--resume'), 1)
        self.assertIn('Immutable snapshot changed', self.stderr.getvalue())
        self.assertEqual(len(self.calls), 1)

    def test_exit_zero_without_state_is_not_completion(self):
        self.actions = [lambda work: 0]
        self.assertEqual(self.call('--execute'), 1)
        result = store.load_json(self.work / 'runner-result.json')
        self.assertEqual(result['status'], 'resumable')
        self.assertEqual(len(self.calls), 1)

    def test_nonzero_preserves_partial_output_and_never_retries(self):
        self.actions = [lambda work: 7]
        self.assertEqual(self.call('--execute'), 1)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.clock.sleeps, [])
        record = store.load_json(self.work / 'history/turns/000001/invocation.json')
        self.assertEqual(record['exit_code'], 7)
        self.assertIn('Partial output retained', (self.work / 'history/turns/000001/output.txt').read_text())
        self.assertTrue((self.work / 'conversation.md').is_file())

    def test_timeout_stops_process_group_and_requires_explicit_resume(self):
        self.actions = [lambda work: subprocess.TimeoutExpired('mock omp', 900)]
        self.assertEqual(self.call('--execute'), 1)
        self.assertEqual(len(self.calls), 1)
        self.killpg.assert_called_once_with(123456, runner.signal.SIGTERM)
        self.assertEqual(store.load_json(self.work / 'history/turns/000001/invocation.json')['status'], 'timeout')
        self.assertEqual(self.clock.sleeps, [])

    def test_deadline_never_resets_on_resume(self):
        self.call('--execute')
        deadline = store.load_json(self.work / 'runner-metadata.json')['deadline_epoch']
        self.clock.now = deadline
        self.assertEqual(self.call('--execute', '--resume'), 1)
        self.assertEqual(len(self.calls), 1)
        result = store.load_json(self.work / 'runner-result.json')
        self.assertEqual(result['status'], 'deadline')
        self.assertFalse(result['resumable'])

    def test_paths_must_be_absolute_new_and_nonsymlink(self):
        for value in ('relative', str(self.base), '/'):
            with self.subTest(value=value), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(runner.main(['--work', value]), 1)
        self.work.symlink_to(self.root, target_is_directory=True)
        self.assertEqual(self.call('--execute'), 1)
        self.process.assert_not_called()

    def test_preflight_requires_omp_and_bindocracy_only_for_execute(self):
        with patch.object(runner.shutil, 'which', return_value=None):
            self.assertEqual(self.call('--execute'), 1)
        self.assertFalse(self.work.exists())
        self.process.assert_not_called()

    def test_configured_clocks_bound_pending_and_agent_turns(self):
        self.config['limits'].update(agent_deadline_seconds=15, turn_timeout_seconds=3,
                                     poll_seconds=4, observation_timeout_seconds=2)
        (self.source / 'campaign.json').write_text(json.dumps(self.config))
        self.actions = [self.monitoring]
        self.observations = ['pending'] * 4
        self.assertEqual(self.call('--execute'), 1)
        self.assertEqual(self.clock.sleeps, [4, 4, 4, 3])
        self.assertEqual(len(self.calls), 1)
        args = self.calls[0][0]
        self.assertEqual(args[args.index('--max-time') + 1], '3')
        self.assertEqual(self.observer.call_args.kwargs['timeout'], 2)
        self.assertEqual(store.load_json(self.work / 'runner-result.json')['status'], 'deadline')

    def test_custom_target_count_preview_and_completion(self):
        self.config['candidate_count'] = 2
        self.config['protocol']['sampling']['designs_per_job'] = 2
        self.config['project_template']['tools']['rfd4_proteina']['sampling']['designs_per_job'] = 2
        self.config['target'].update(name='different-target', fasta='assets/different.fasta')
        (self.source / 'assets/different.fasta').write_text('>different\nAAA\n')
        self.config['target']['fasta_sha256'] = store.digest(self.source / 'assets/different.fasta')
        path = self.source / 'selected.json'
        path.write_text(json.dumps(self.config))
        self.assertEqual(self.call('--config', str(path)), 0)
        self.assertEqual(json.loads(self.stdout.getvalue())['request']['candidate_count'], 2)
        self.assertFalse(self.work.exists())
        def complete(work):
            self.completed_fixture(work)
            for name in ('candidates.csv', 'scores.csv'):
                file = work / name
                file.write_text('\n'.join(file.read_text().splitlines()[:3]) + '\n')
            return 0
        self.actions = [complete]
        self.assertEqual(self.call('--execute', '--config', str(path)), 0)
        self.assertEqual(store.load_json(self.work / 'instructions/campaign.json')['target']['name'], 'different-target')
        path.write_text(json.dumps(dict(self.config, candidate_count=3)))
        self.assertEqual(self.call('--resume', '--execute', '--config', str(path)), 1)
        self.assertEqual(len(self.calls), 1)

    def test_parent_deadline_is_preserved_and_invalid_caps_do_not_write(self):
        sources = store.read_sources(self.source / 'campaign.json')
        self.work.mkdir(mode=0o700)
        for cap in (self.clock.now, float('nan'), True):
            with self.subTest(cap=cap), self.assertRaises(store.RunnerError):
                store.initialize(self.work, None, sources, deadline_epoch=cap)
        self.assertEqual(list(self.work.iterdir()), [])
        cap = self.clock.now + 7
        metadata = store.initialize(self.work, None, sources, deadline_epoch=cap)
        self.clock.now += 2
        self.assertEqual(store.resume_metadata(self.work, None)['deadline_epoch'], cap)
        self.assertEqual(metadata['deadline_epoch'], cap)

    def test_custom_config_bad_hash_or_count_is_rejected_without_workspace(self):
        path = self.source / 'selected.json'
        for count in (0, True, -1):
            self.config['candidate_count'] = count
            path.write_text(json.dumps(self.config))
            self.assertEqual(self.call('--config', str(path)), 1)
        self.config['candidate_count'] = 100
        self.config['target']['fasta_sha256'] = '0' * 64
        path.write_text(json.dumps(self.config))
        self.assertEqual(self.call('--config', str(path)), 1)
        self.assertFalse(self.work.exists())
        self.process.assert_not_called()

    def test_tools_override_does_not_change_default(self):
        args = harness.command(self.work, None, 'session', 'PLAN.md', 'facts', tools='read,write,grep,glob')
        self.assertEqual(args[args.index('--tools') + 1], 'read,write,grep,glob')

    def test_incomplete_terminal_evidence_never_succeeds(self):
        def incomplete(work):
            store.atomic_json(work / 'state.json', {'status': 'completed', 'campaign_id': 'fixture',
                'experiment_id': 'fixture', 'evidence': ['request.json']})
            return 0
        self.actions = [incomplete]
        self.assertEqual(self.call('--execute'), 1)
        self.assertIn('REPORT.md', store.load_json(self.work / 'runner-result.json')['reason'])

    def test_structural_completion_requires_ids_and_exact_matching_rows(self):
        self.actions = [self.completed_fixture]
        self.assertEqual(self.call('--execute'), 0)
        self.assertEqual(store.load_json(self.work / 'runner-result.json')['status'], 'completed')
        state = store.load_json(self.work / 'state.json')
        del state['experiment_id']
        store.atomic_json(self.work / 'state.json', state)
        with self.assertRaisesRegex(store.RunnerError, 'experiment_id'):
            store.validate_state(self.work)
        self.completed_fixture(self.work)
        scores = self.work / 'scores.csv'
        scores.write_text(scores.read_text().replace('fixture-99,0.5', 'other-id,0.5'))
        with self.assertRaisesRegex(store.RunnerError, 'IDs do not match'):
            store.validate_state(self.work)
        scores.write_text(scores.read_text().replace('other-id,0.5,ok,0,esmfold2_iptm\n', ''))
        with self.assertRaisesRegex(store.RunnerError, 'exactly 100'):
            store.validate_state(self.work)

    def test_completion_rejects_failed_nonfinite_or_wrong_replicate_scores(self):
        self.call('--execute')
        for replacement in ('nan,ok,0', 'inf,ok,0', '0.5,error,0', '0.5,ok,1'):
            self.completed_fixture(self.work)
            scores = self.work / 'scores.csv'
            scores.write_text(scores.read_text().replace('0.5,ok,0', replacement, 1))
            with self.subTest(replacement=replacement), self.assertRaises(store.RunnerError):
                store.validate_state(self.work)
        self.completed_fixture(self.work)
        scores = self.work / 'scores.csv'
        scores.write_text(scores.read_text().replace('esmfold2_iptm', 'unrelated_metric', 1))
        with self.assertRaisesRegex(store.RunnerError, 'esmfold2_iptm'):
            store.validate_state(self.work)
        self.completed_fixture(self.work)
        candidates = self.work / 'candidates.csv'
        candidates.write_text(candidates.read_text().replace('SYNTHETICFIXTURE', '', 1))
        with self.assertRaisesRegex(store.RunnerError, 'nonempty sequences'):
            store.validate_state(self.work)

    def test_state_evidence_cannot_escape_by_path_or_symlink(self):
        self.call('--execute')
        outside = self.root / 'outside.txt'
        outside.write_text('outside')
        for name in (str(outside), '../../outside.txt', 'escape.txt'):
            if name == 'escape.txt':
                (self.work / name).symlink_to(outside)
            store.atomic_json(self.work / 'state.json', {'status': 'monitoring', 'evidence': [name]})
            with self.subTest(name=name), self.assertRaisesRegex(store.RunnerError, 'escapes workspace'):
                store.validate_state(self.work)

    def test_export_preserves_order_tools_and_excludes_private_fields(self):
        self.call('--execute')
        journal = next((self.work / 'history/sessions').glob('*.jsonl'))
        with journal.open('a') as stream:
            for message in (
                {'role': 'assistant', 'channel': 'analysis', 'content': 'PRIVATE_CHANNEL'},
                {'role': 'fileMention', 'files': [{'path': 'PLAN.md', 'content': 'Public snapshot contents'}]},
                {'role': 'assistant', 'reasoning': 'PRIVATE_TOP_LEVEL', 'content': [
                    {'type': 'reasoning', 'text': 'PRIVATE_BLOCK'},
                    {'type': 'toolCall', 'name': 'bash', 'id': 't2', 'arguments': {
                        'command': 'printf public', 'nested': {'reasoning': 'PUBLIC_TOOL_FIELD', 'keep': 'public'}}}]},
                {'role': 'toolResult', 'toolCallId': 't2', 'toolName': 'bash', 'content': 'public output',
                    'details': {'reasoning': 'PUBLIC_RESULT_FIELD'}},
            ):
                stream.write(json.dumps({'type': 'message', 'message': message}) + '\n')
        self.assertEqual(transcript.export_conversation(self.work), [])
        text = (self.work / 'conversation.jsonl').read_text()
        markdown = (self.work / 'conversation.md').read_text()
        self.assertNotIn('PRIVATE_', text + markdown)
        events = [json.loads(line) for line in text.splitlines()]
        self.assertEqual([event['sequence'] for event in events], list(range(1, len(events) + 1)))
        self.assertEqual(events[0]['role'], 'user')
        self.assertEqual(events[2]['type'], 'toolCall')
        self.assertEqual(events[3]['toolCallId'], 't1')
        self.assertIn('printf public', text)
        self.assertIn('PUBLIC_TOOL_FIELD', text)
        self.assertIn('PUBLIC_RESULT_FIELD', text)
        self.assertIn('Public snapshot contents', text)
        self.assertIn('Public fixture tool result', markdown)
        self.assertIn('PRIVATE_THOUGHT', journal.read_text())

    def test_export_keeps_valid_prefix_of_partial_native_journal(self):
        self.call('--execute')
        journal = next((self.work / 'history/sessions').glob('*.jsonl'))
        with journal.open('a') as stream:
            stream.write('{"type":"message",')
        warnings = transcript.export_conversation(self.work)
        self.assertTrue(any('Malformed native journal' in warning for warning in warnings))
        self.assertIn('Public fixture tool result', (self.work / 'conversation.md').read_text())


if __name__ == '__main__':
    unittest.main()
