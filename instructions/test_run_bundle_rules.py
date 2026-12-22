"""Offline tests for bounded, nonmutating scientific parameter edits."""
from copy import deepcopy
import unittest

from bindocracy.agentic.bundle import rules


class BoundedRulesTests(unittest.TestCase):
    def setUp(self):
        self.template = {'protocol': {'length': 80, 'sampling': {'seed': 42}}, 'mirror': {'seed': 42}}
        self.rules = {
            'length': {'paths': ['/protocol/length'], 'type': 'integer', 'choices': [70, 80, 90]},
            'seed': {'paths': ['/protocol/sampling/seed', '/mirror/seed'],
                     'type': 'integer', 'min': 0, 'max': 100},
        }

    def test_apply_updates_mirrors_without_mutating_inputs(self):
        original = deepcopy(self.template)
        values = {'length': 70, 'seed': 17}
        result = rules.apply(self.template, values, self.rules)
        self.assertEqual(rules.extract(result, self.rules), values)
        self.assertEqual(result['mirror']['seed'], 17)
        self.assertEqual(self.template, original)
        self.assertEqual(values, {'length': 70, 'seed': 17})

    def test_historical_values_are_extracted_but_not_admitted(self):
        self.template['protocol']['length'] = 100
        values = rules.extract(self.template, self.rules)
        self.assertEqual(values['length'], 100)
        with self.assertRaises(rules.RuleError):
            rules.apply(self.template, values, self.rules)
        self.template['mirror']['seed'] = 43
        with self.assertRaises(rules.RuleError):
            rules.extract(self.template, self.rules)

    def test_escaped_pointers_and_array_elements(self):
        template = {'a/b': {'~field': [2, 4]}}
        spec = {'count': {'paths': ['/a~1b/~0field/1'], 'type': 'integer', 'min': 1, 'max': 9}}
        result = rules.apply(template, {'count': 8}, spec)
        self.assertEqual(result, {'a/b': {'~field': [2, 8]}})
        self.assertEqual(template['a/b']['~field'][1], 4)

    def test_invalid_destinations_and_overlaps_are_refused(self):
        for path in ('', '/', 'protocol/length', '/missing', '/protocol/~2bad', '/protocol/length/child'):
            changed = deepcopy(self.rules)
            changed['length']['paths'] = [path]
            with self.subTest(path=path), self.assertRaises(rules.RuleError):
                rules.validate(changed, self.template)
        for path in ('/protocol', '/protocol/length', '/mirror/seed'):
            changed = deepcopy(self.rules)
            changed['extra'] = {'paths': [path], 'type': 'integer', 'choices': [1]}
            with self.subTest(path=path), self.assertRaises(rules.RuleError):
                rules.validate(changed)
        for path in ('/list/-', '/list/01', '/list/2'):
            with self.subTest(path=path), self.assertRaises(rules.RuleError):
                rules.validate({'x': {'paths': [path], 'type': 'integer', 'choices': [1]}}, {'list': [1]})

    def test_unknown_missing_and_wrong_typed_values_are_refused(self):
        for values in ({'length': True, 'seed': 2}, {'length': 70, 'seed': 2.0},
                       {'length': 70, 'seed': float('inf')}, {'length': 70},
                       {'length': 70, 'seed': 2, 'command': 'run'}, {'length': 70, 'seed': 101}):
            with self.subTest(values=values), self.assertRaises(rules.RuleError):
                rules.validate_values(values, self.rules)

    def test_all_supported_value_types_and_list_copy_isolation(self):
        spec = {
            'number': {'paths': ['/number'], 'type': 'number', 'min': 0.0, 'max': 1.0},
            'string': {'paths': ['/string'], 'type': 'string', 'choices': ['low', 'high']},
            'boolean': {'paths': ['/boolean'], 'type': 'boolean', 'choices': [False, True]},
            'list': {'paths': ['/list'], 'type': 'list', 'choices': [[80], [80, 96]]},
        }
        values = {'number': 0.5, 'string': 'high', 'boolean': True, 'list': [80, 96]}
        template = {'number': 0.2, 'string': 'low', 'boolean': False, 'list': [80]}
        result = rules.apply(template, values, spec)
        self.assertEqual(result, values)
        result['list'].append(112)
        self.assertEqual(values['list'], [80, 96])
        self.assertEqual(template['list'], [80])
        for value in (float('nan'), float('inf'), True):
            with self.subTest(value=value), self.assertRaises(rules.RuleError):
                rules.validate_values({**values, 'number': value}, spec)
        with self.assertRaises(rules.RuleError):
            rules.validate_values({**values, 'boolean': 1}, spec)

    def test_unbounded_objects_nonfinite_choices_and_invalid_rules_are_rejected(self):
        for rule in ({'paths': ['/x'], 'type': 'object', 'choices': [{}]},
                     {'paths': ['/x'], 'type': 'string', 'min': 'a', 'max': 'z'},
                     {'paths': ['/x'], 'type': 'integer', 'min': 2, 'max': 1},
                     {'paths': ['/x'], 'type': 'integer', 'choices': [True]},
                     {'paths': ['/x'], 'type': 'number', 'choices': [float('nan')]},
                     {'paths': ['/x'], 'type': 'list', 'choices': [[{'command': 'run'}]]},
                     {'paths': ['/x'], 'type': 'integer', 'choices': [1, 1]},
                     {'paths': ['/x'], 'type': 'integer', 'choices': []},
                     {'paths': ['/x'], 'type': 'integer', 'choices': [1], 'extra': True}):
            with self.subTest(rule=rule), self.assertRaises(rules.RuleError):
                rules.validate({'x': rule})


if __name__ == '__main__':
    unittest.main()
