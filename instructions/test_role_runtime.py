"""Offline role isolation and global-budget tests; subprocesses never launch."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from bindocracy.agentic.bundle import roles
from bindocracy.agentic.execution import harness
from bindocracy.agentic.execution import state as store


class RoleRuntimeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='role-runtime-')
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        self.runtime = {'schema_version': 1, 'name': 'offline', 'goal': 'Reviewed scientific goal',
                        'bindings': {'planner': 'scientist', 'executor': 'operator'},
                        'limits': {'max_agent_calls': 2, 'max_elapsed_seconds': 300},
                        'roles': {
                            'scientist': {'prompt': 'bundle/roles/scientist.md', 'model': 'planner-model',
                                          'tools': ['read', 'write'], 'documents': ['bundle/documents/paper.md'],
                                          'turn_timeout_seconds': 17},
                            'operator': {'prompt': 'bundle/roles/operator.md', 'model': 'executor-model',
                                         'tools': ['read', 'bash'], 'documents': ['bundle/documents/protocol.md'],
                                         'turn_timeout_seconds': 23}}}
        self.files = {'bundle/run.yaml': b'schema_version: 1\n', 'bundle/campaign.json': b'{}\n',
                      'bundle/GOAL.md': self.runtime['goal'].encode(),
                      'bundle/roles/scientist.md': b'SCIENTIST_ONLY', 'bundle/roles/operator.md': b'OPERATOR_ONLY',
                      'bundle/documents/paper.md': b'PAPER_ONLY', 'bundle/documents/protocol.md': b'PROTOCOL_ONLY'}
        roles.install(self.work, self.runtime, self.files)
        self.lock = os.open(self.work, os.O_RDONLY | os.O_DIRECTORY)
        self.addCleanup(os.close, self.lock)
        self.process = Mock(pid=123, returncode=0)
        self.process.wait.return_value = 0
        self.popen = patch.object(harness.subprocess, 'Popen', return_value=self.process).start()
        self.addCleanup(patch.stopall)

    def activation(self, slot, *, deadline=None, turn_cap=900):
        directory = 'analyses' if slot == 'planner' else 'rounds'
        area = self.work / directory / '001'
        for name in ('instructions', 'history/turns', 'history/sessions'):
            (area / name).mkdir(mode=0o700, parents=True, exist_ok=True)
        for name in ('PLAN.md', 'STATUS.md'):
            (area / 'instructions' / name).write_text('Follow this role and its goal.')
        (area / 'instructions/ROLE.md').write_bytes(roles.instructions(self.work, slot))
        metadata = roles.bind(self.work, slot, {'model': 'legacy', 'deadline_epoch': deadline or time.time() + 200,
                                               'limits': {'turn_timeout_seconds': turn_cap}})
        return area, metadata

    def invoke(self, slot, **kwargs):
        area, metadata = self.activation(slot, **kwargs)
        return harness.invoke(area, metadata, self.lock, {'kind': 'offline'}, tools='UNAUTHORIZED', facts='Read assigned inputs.')

    def test_role_context_never_contains_other_role_sources(self):
        planner = roles.instructions(self.work, 'planner').decode()
        executor = roles.instructions(self.work, 'executor').decode()
        self.assertIn('SCIENTIST_ONLY', planner)
        self.assertIn(self.runtime['goal'], planner)
        self.assertIn('bundle/documents/paper.md', planner)
        self.assertNotIn('OPERATOR_ONLY', planner)
        self.assertNotIn('bundle/documents/protocol.md', planner)
        self.assertIn('OPERATOR_ONLY', executor)
        self.assertIn('bundle/documents/protocol.md', executor)
        self.assertNotIn('SCIENTIST_ONLY', executor)
        self.assertNotIn('bundle/documents/paper.md', executor)

    def test_global_budget_routes_models_tools_and_preserves_restart(self):
        first = self.invoke('planner')
        second = self.invoke('executor')
        self.assertEqual((first['agent_call'], second['agent_call']), (1, 2))
        self.assertEqual(first['argv'][first['argv'].index('--model') + 1], 'planner-model')
        self.assertEqual(second['argv'][second['argv'].index('--model') + 1], 'executor-model')
        self.assertEqual(first['argv'][first['argv'].index('--tools') + 1], 'read,write')
        self.assertEqual(second['argv'][second['argv'].index('--tools') + 1], 'read,bash')
        self.assertEqual(len(roles.verify_budget(self.work)['calls']), 2)
        with self.assertRaisesRegex(ValueError, 'Global agent-call budget exhausted'):
            self.invoke('planner')
        self.assertEqual(self.popen.call_count, 2)
        self.assertEqual(len(roles.verify_budget(self.work)['calls']), 2)

    def test_role_engine_and_original_deadline_each_cap_turn(self):
        with patch.object(harness.time, 'time', return_value=1_800_000_000.0):
            first = self.invoke('planner', deadline=1_800_000_100.0)
            self.assertEqual(float(first['argv'][first['argv'].index('--max-time') + 1]), 17)
            self.assertEqual(self.process.wait.call_args.kwargs['timeout'], 17)
            second = self.invoke('executor', deadline=1_800_000_005.0, turn_cap=10)
            self.assertEqual(float(second['argv'][second['argv'].index('--max-time') + 1]), 5)
            self.assertEqual(self.process.wait.call_args.kwargs['timeout'], 5)

    def test_launch_failure_consumes_reservation(self):
        self.popen.side_effect = OSError('Offline executable unavailable')
        self.assertEqual(self.invoke('planner')['status'], 'error')
        self.assertEqual(len(roles.verify_budget(self.work)['calls']), 1)
        self.popen.side_effect = None
        self.invoke('executor')
        with self.assertRaisesRegex(ValueError, 'budget exhausted'):
            self.invoke('planner')

    def test_prelaunch_interruption_remains_charged_on_restart(self):
        area, metadata = self.activation('planner')
        invocation = area / 'history/turns/000001/invocation.json'
        with self.assertRaisesRegex(RuntimeError, 'controller interrupted'):
            with roles.reserve(area, metadata, invocation, 'interrupted-session') as (call, descriptor):
                self.assertEqual(call, 1)
                self.assertIsInstance(descriptor, int)
                raise RuntimeError('controller interrupted')
        self.assertEqual(len(roles.verify_budget(self.work)['calls']), 1)
        self.invoke('executor')
        with self.assertRaisesRegex(ValueError, 'budget exhausted'):
            self.invoke('planner')

    def test_budget_lock_is_inherited_and_blocks_competing_reservation(self):
        def launch(*args, **kwargs):
            self.assertIn(self.lock, kwargs['pass_fds'])
            self.assertEqual(len(kwargs['pass_fds']), 2)
            for descriptor in kwargs['pass_fds']:
                os.fstat(descriptor)
            with self.assertRaisesRegex(ValueError, 'global budget lock'):
                roles.verify_budget(self.work)
            self.assertEqual(len(roles.read_budget(self.work)['calls']), 1)
            return self.process
        self.popen.side_effect = launch
        self.invoke('planner')
        self.assertEqual(len(roles.verify_budget(self.work)['calls']), 1)

    def test_budget_read_does_not_create_lock_or_repair_incomplete_reservations(self):
        lock_path = self.work / '.agent-budget.lock'
        self.assertEqual(roles.read_budget(self.work)['calls'], [])
        self.assertFalse(lock_path.exists())
        (self.work / 'agent-calls/000001.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'durable reservations'):
            roles.read_budget(self.work)
        self.assertFalse(lock_path.exists())
        self.assertEqual(store.load_json(self.work / 'agent-budget.json')['calls'], [])

    def test_ledger_rollback_is_rejected_even_without_invocation(self):
        initial = (self.work / 'agent-budget.json').read_bytes()
        area, metadata = self.activation('planner')
        with roles.reserve(area, metadata, area / 'history/turns/000001/invocation.json', 'reserved'):
            pass
        (self.work / 'agent-budget.json').write_bytes(initial)
        with self.assertRaisesRegex(ValueError, 'durable reservations'):
            roles.verify_budget(self.work)
        self.popen.assert_not_called()

    def test_recorded_invocation_rejects_missing_ledger_and_markers(self):
        initial = (self.work / 'agent-budget.json').read_bytes()
        self.invoke('planner')
        (self.work / 'agent-budget.json').write_bytes(initial)
        (self.work / 'agent-calls/000001.json').unlink()
        with self.assertRaisesRegex(ValueError, 'Uncharged invocation'):
            roles.verify_budget(self.work)

    def test_changed_goal_document_or_config_blocks_invocation(self):
        area, metadata = self.activation('planner')
        document = self.work / 'bundle/documents/paper.md'
        document.chmod(0o600)
        document.write_text('changed')
        with self.assertRaisesRegex(ValueError, 'Immutable runtime input changed'):
            harness.invoke(area, metadata, self.lock, {}, facts='Offline')
        self.popen.assert_not_called()

    def test_model_binding_cannot_change(self):
        area, metadata = self.activation('planner')
        metadata['model'] = 'executor-model'
        with self.assertRaisesRegex(ValueError, 'model differs'):
            harness.invoke(area, metadata, self.lock, {}, facts='Offline')
        self.popen.assert_not_called()

    def test_install_never_resets_existing_runtime(self):
        self.invoke('planner')
        with self.assertRaisesRegex(ValueError, 'already installed'):
            roles.install(self.work, self.runtime, self.files)
        self.assertEqual(len(roles.verify_budget(self.work)['calls']), 1)

    def test_snapshot_hashes_exclude_mutable_ledger(self):
        before = roles.hashes(self.work)
        self.invoke('planner')
        self.assertEqual(before, roles.hashes(self.work))
        self.assertIn('agent-config.json', before)
        self.assertNotIn('agent-budget.json', before)

    def test_goal_snapshot_preserves_windows_line_endings(self):
        destination = self.work / 'windows'
        destination.mkdir(mode=0o700)
        runtime = dict(self.runtime, goal='Reviewed goal\r\nSecond line\r\n')
        files = dict(self.files, **{'bundle/GOAL.md': runtime['goal'].encode()})
        roles.install(destination, runtime, files)
        self.assertEqual(roles.load(destination)['goal'], runtime['goal'])
        self.assertEqual((destination / 'bundle/GOAL.md').read_bytes(), files['bundle/GOAL.md'])

    def test_unsafe_snapshot_path_fails_before_any_write(self):
        destination = self.work / 'fresh'
        destination.mkdir(mode=0o700)
        files = dict(self.files, **{'bundle/../escape': b'unsafe'})
        with self.assertRaisesRegex(ValueError, 'Unsafe runtime path'):
            roles.install(destination, self.runtime, files)
        self.assertFalse(any(destination.iterdir()))


if __name__ == '__main__':
    unittest.main()
