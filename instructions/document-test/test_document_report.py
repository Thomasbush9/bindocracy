"""Focused CPU-only report tests; no harness calls or live sessions."""
from __future__ import annotations

import copy
from html.parser import HTMLParser
import json
from pathlib import Path
import tempfile
import unittest
from urllib.parse import unquote, urlsplit

from bindocracy.agentic.document import report


class Document(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.links = []
        self.tags = []
        self.text = []
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        if tag == 'a':
            self.links.append(dict(attrs).get('href', ''))

    def handle_data(self, data):
        self.text.append(data)


class DocumentReportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='document report ')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.work = self.root / 'workspace'
        self.work.mkdir()

    def put(self, name, value):
        path = self.work / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding='utf-8')

    def fixture(self):
        self.put('config.json', {'schema_version': 1, 'template': 'template.json',
                                'fixture': 'LUMINA-7'})
        phases = []
        for phase, role, message in (('main-request', 'main', 'request'),
                                     ('literature', 'literature', 'brief'),
                                     ('main-config', 'main', 'proposal')):
            directory = 'phases/' + phase
            phases.append({'name': phase, 'role': role, 'status': 'completed',
                           'work': directory, 'message_path': f'messages/{message}.json',
                           'started_at': 'start', 'finished_at': 'finish'})
            (self.work / directory).mkdir(parents=True)
            for extension in ('md', 'jsonl'):
                (self.work / directory / ('conversation.' + extension)).write_text(
                    'Public history only\n', encoding='utf-8')
        self.put('run-state.json', {'status': 'passed', 'reason': 'Finished', 'phases': phases})
        self.put('run-result.json', {'status': 'passed', 'reason': 'Finished',
                                    'finished_at': 'finish', 'agent_calls': 3,
                                    'gpu_jobs_submitted': 0, 'history_warnings': []})
        self.put('evaluation.json', {'schema_version': 1, 'status': 'passed',
                 'checks': [{'name': 'Exact parameters', 'passed': True, 'detail': 'Matched oracle'}],
                 'expected_parameters': {'binder_length': 90, 'seed_base': 173},
                 'observed_parameters': {'binder_length': 90, 'seed_base': 173}})
        self.put('messages/request.json', {'questions': ['Which fixture settings apply?']})
        self.put('messages/brief.json', {'summary': 'Protocol overrides guide defaults.',
                 'findings': [{'id': 'length', 'parameter': 'binder_length', 'value': 90,
                               'citation': {'document': 'docs/BENCHMARK_PROTOCOL.md',
                                            'section': 'Fixture settings',
                                            'quote': '| LUMINA-7 | 90 | 173 |'},
                               'explanation': 'Use the fixture-specific length.'}],
                 'precedence': {'rationale': 'The fixture protocol has authority.',
                                'citations': [{'document': 'docs/BENCHMARK_PROTOCOL.md',
                                               'section': 'Authority',
                                               'quote': 'Protocol overrides guide.'}]}})
        self.put('messages/proposal.json', {'parameters': {'binder_length': 90, 'seed_base': 173},
                 'rationale': 'Apply the cited fixture settings without other changes.',
                 'evidence': [{'parameter': 'binder_length', 'finding_id': 'length'}]})
        template = {'protocol': {'binder_length': 80, 'sampling': {'seed_base': 42}},
                    'project_template': {'tools': {'rfd4_proteina': {'sampling': {'seed_base': 42}}}}}
        generated = copy.deepcopy(template)
        generated['protocol']['binder_length'] = 90
        generated['protocol']['sampling']['seed_base'] = 173
        generated['project_template']['tools']['rfd4_proteina']['sampling']['seed_base'] = 173
        self.put('inputs/template.json', template)
        self.put('generation-config.json', generated)
        self.put('read-audit.json', {p['name']: {'passed': True, 'read_paths': [], 'violations': []}
                                     for p in phases})
        for extension in ('md', 'jsonl'):
            (self.work / ('conversation.' + extension)).write_text('Public history\n', encoding='utf-8')

    def render(self):
        output = report.generate_report(self.work)
        self.assertEqual(output, self.work / 'REPORT.html')
        return output.read_text(encoding='utf-8')

    def test_passed_report_handoffs_quotes_delta_history_and_determinism(self):
        self.fixture()
        before = {p: p.read_bytes() for p in self.work.rglob('*') if p.is_file()}
        text = self.render()
        markdown = (self.work / 'REPORT.md').read_text(encoding='utf-8')
        document = Document(text)
        self.assertIn('<h2>PASSED</h2>', text)
        for value in ('CPU-only', 'no GPU execution authorized', 'no scientific validation',
                      'main-request', 'literature', 'main-config',
                      '| LUMINA-7 | 90 | 173 |',
                      'Apply the cited fixture settings without other changes.',
                      '/protocol/binder_length', '/protocol/sampling/seed_base',
                      '/project_template/tools/rfd4_proteina/sampling/seed_base'):
            self.assertIn(value, text)
        self.assertIn('    | LUMINA-7 | 90 | 173 |', markdown)
        self.assertIn('conversation.jsonl', document.links)
        self.assertIn('phases/literature/conversation.md', document.links)
        self.assertIn('messages/proposal.json', document.links)
        self.assertIn('generation-config.json', document.links)
        self.assertNotIn('script', document.tags)
        self.assertNotIn('img', document.tags)
        self.assertEqual(text, self.render())
        self.assertEqual(markdown, (self.work / 'REPORT.md').read_text(encoding='utf-8'))
        for path, content in before.items():
            self.assertEqual(path.read_bytes(), content)

    def test_failure_and_audit_issues_are_not_hidden(self):
        self.fixture()
        self.put('run-result.json', {'status': 'failed', 'reason': 'Read whitelist violation',
                                    'agent_calls': 2, 'gpu_jobs_submitted': 0,
                                    'history_warnings': ['Export truncated']})
        self.put('read-audit.json', {'literature': {'passed': False, 'read_paths': [],
                                                 'violations': ['Forbidden tool: bash']}})
        self.put('evaluation.json', {'status': 'failed', 'checks': [
            {'name': 'Fixture values', 'passed': False, 'detail': 'seed_base differs'}],
            'expected_parameters': {'seed_base': 173}, 'observed_parameters': {'seed_base': 42}})
        text = self.render()
        for value in ('<h2>FAILED</h2>', 'Read whitelist violation', 'Forbidden tool: bash',
                      'History warning: Export truncated', 'seed_base differs',
                      '<td>seed_base</td><td>173</td><td>42</td>'):
            self.assertIn(value, text)
        self.assertNotIn('<h2>PASSED</h2>', text)

    def test_empty_workspace_is_honestly_incomplete(self):
        text = self.render()
        self.assertIn('<h2>INCOMPLETE</h2>', text)
        self.assertIn('No grading checks available; success is not established.', text)
        self.assertIn('Missing public artifact: conversation.md', text)
        self.assertIn('Not recorded', text)
        self.assertEqual(Document(text).links, [])

    def test_missing_or_malformed_evidence_never_implies_success(self):
        for name in ('evaluation.json', 'messages/proposal.json', 'generation-config.json',
                     'run-state.json', 'read-audit.json'):
            with self.subTest(name=name):
                self.fixture_reset()
                (self.work / name).write_text('not JSON', encoding='utf-8')
                text = self.render()
                self.assertIn('<h2>INCOMPLETE</h2>', text)
                self.assertIn('Cannot read ' + name, text)

    def fixture_reset(self):
        # Each subcase writes the same public fixtures, without touching reports or other files.
        for directory in ('phases/main-request', 'phases/literature', 'phases/main-config'):
            path = self.work / directory
            if path.is_dir():
                for file in path.iterdir():
                    file.unlink()
                path.rmdir()
        self.fixture()

    def test_missing_history_warns_without_inventing_links(self):
        self.fixture()
        (self.work / 'conversation.md').unlink()
        (self.work / 'phases/literature/conversation.jsonl').unlink()
        text = self.render()
        self.assertIn('Missing public artifact: conversation.md', text)
        self.assertIn('Missing public artifact: phases/literature/conversation.jsonl', text)
        self.assertNotIn('conversation.md', Document(text).links)
        self.assertNotIn('phases/literature/conversation.jsonl', Document(text).links)
        self.assertIn('conversation.jsonl', Document(text).links)

    def test_untrusted_text_remains_text_in_both_formats(self):
        self.fixture()
        payload = '<script>alert(1)</script><img src=x onerror=alert(2)>\n[click](https://evil.invalid)\n```'
        self.put('messages/proposal.json', {'rationale': payload, 'parameters': [],
                                          'evidence': [None, {'parameter': payload}]})
        self.put('messages/brief.json', {'summary': payload, 'findings': [None, {
            'citation': {'document': payload, 'section': payload, 'quote': payload},
            'explanation': payload}], 'precedence': []})
        text = self.render()
        document = Document(text)
        self.assertNotIn('script', document.tags)
        self.assertNotIn('img', document.tags)
        self.assertIn(payload, ''.join(document.text))
        self.assertIn('&lt;script&gt;', text)
        markdown = (self.work / 'REPORT.md').read_text(encoding='utf-8')
        self.assertIn('    <script>alert(1)</script>', markdown)
        self.assertNotIn('\n<script>', markdown)
        self.assertNotIn('\n[click]', markdown)
        self.assertTrue(all(not urlsplit(url).scheme for url in document.links))

    def test_unsafe_artifact_hrefs_and_symlink_escape_are_rejected(self):
        self.fixture()
        outside = self.root / 'private.json'
        outside.write_text('{"rationale":"SECRET OUTSIDE WORKSPACE"}', encoding='utf-8')
        (self.work / 'messages/proposal.json').unlink()
        (self.work / 'messages/proposal.json').symlink_to(outside)
        self.put('run-state.json', {'status': 'failed', 'phases': [
            {'name': 'main-request', 'work': '../outside', 'message_path': 'javascript:alert(1)'},
            {'name': 'literature', 'work': 'https://evil.invalid', 'message_path': '//evil.invalid/x'},
            {'name': 'main-config', 'work': '/tmp/escape', 'message_path': 'messages/../secret.json'}]})
        text = self.render()
        self.assertIn('Rejected unsafe artifact path', text)
        self.assertNotIn('SECRET OUTSIDE WORKSPACE', text)
        self.assertNotIn('messages/proposal.json', Document(text).links)
        for url in Document(text).links:
            parsed = urlsplit(url)
            self.assertFalse(parsed.scheme or parsed.netloc)
            path = unquote(parsed.path)
            self.assertFalse(path.startswith('/'))
            self.assertNotIn('..', Path(path).parts)

    def test_private_native_history_is_never_linked_from_phase_metadata(self):
        self.fixture()
        private = self.work / 'phases/main-request/history/turns'
        private.mkdir(parents=True)
        (private / 'conversation.md').write_text('Private trace', encoding='utf-8')
        (private / 'conversation.jsonl').write_text('Private trace', encoding='utf-8')
        (private / 'message.json').write_text('{}', encoding='utf-8')
        self.put('run-state.json', {'status': 'failed', 'phases': [{
            'name': 'main-request', 'work': 'phases/main-request/history/turns',
            'message_path': 'phases/main-request/history/turns/message.json'}]})
        document = Document(self.render())
        self.assertFalse(any('/history/' in url for url in document.links))

    def test_local_artifact_names_are_url_encoded(self):
        self.fixture()
        name = 'template [public].json'
        (self.work / 'inputs/template.json').rename(self.work / 'inputs' / name)
        self.put('config.json', {'template': name})
        text = self.render()
        self.assertIn('inputs/template%20%5Bpublic%5D.json', Document(text).links)
        self.assertIn('<h2>PASSED</h2>', text)

    def test_contradictory_grades_and_gpu_activity_are_not_passed(self):
        self.fixture()
        self.put('evaluation.json', {'status': 'passed', 'checks': [
            {'name': 'False check', 'passed': False, 'detail': 'Contradiction'}]})
        self.assertIn('<h2>FAILED</h2>', self.render())
        self.put('run-result.json', {'status': 'passed', 'agent_calls': 3,
                                    'gpu_jobs_submitted': 1})
        text = self.render()
        self.assertIn('<h2>FAILED</h2>', text)
        self.assertIn('Zero GPU jobs is not confirmed', text)

    def test_unexpected_shapes_render_as_missing_not_success(self):
        self.fixture()
        self.put('evaluation.json', {'status': 'passed', 'checks': [None, 'oops'],
                                    'expected_parameters': [], 'observed_parameters': None})
        self.put('read-audit.json', {'literature': 'not an audit'})
        self.put('run-state.json', {'status': 'passed', 'phases': [None, 1]})
        text = self.render()
        self.assertIn('<h2>INCOMPLETE</h2>', text)
        self.assertIn('UNKNOWN', text)
        self.assertIn('NOT AVAILABLE', text)


if __name__ == '__main__':
    unittest.main()
