import tempfile
from pathlib import Path
import unittest
from fault_injection.b3.environment import assess, aggregate, fingerprint
from fault_injection.b3.source_contracts import describe_source, check_source_contract


SOURCE = '''import math
SCALE = 2
def helper(x):
    return x * SCALE
class Layer:
    def forward(self, x, residual=None):
        return helper(x) if residual is None else x + residual
def unrelated(x):
    return x - 1
'''


class EnvironmentTests(unittest.TestCase):
    def probe(self, raw):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'source.py'
            path.write_text(raw, encoding='utf8')
            return check_source_contract(path, [dict(id='test', description=describe_source(SOURCE, ['Layer.forward']))])

    def test_file_drift_without_interface_or_semantic_change_passes(self):
        for text in (SOURCE, '# another build\n' + SOURCE,
                     SOURCE.replace('return x - 1', 'return x + 100'),
                     SOURCE.replace('class Layer:', 'class Layer:\n    """new docs"""')):
            result = self.probe(text)
            self.assertTrue(result['admissible'], result)
            self.assertFalse(result['qualified'])

    def test_same_call_set_does_not_hide_changed_semantics(self):
        for text in (SOURCE.replace('SCALE = 2', 'SCALE = 3'),
                     SOURCE.replace('x * SCALE', 'x / SCALE'),
                     SOURCE.replace('x + residual', 'x - residual'),
                     SOURCE.replace('residual=None', 'residual=0'),
                     SOURCE.replace('import math', 'import other as math'),
                     SOURCE + '\nLayer.forward = other\n',
                     SOURCE.replace('forward(self', 'missing(self')):
            result = self.probe(text)
            self.assertFalse(result['admissible'], text)
            self.assertEqual(result['status'], 'UNKNOWN')

    def test_missing_source_contract_and_invalid_source_are_unknown(self):
        self.assertEqual(check_source_contract('no-such-file', [])['status'], 'UNKNOWN')
        self.assertEqual(self.probe('class broken: !')['status'], 'UNKNOWN')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'source.py'
            path.write_text(SOURCE)
            self.assertEqual(check_source_contract(path, [])['status'], 'UNKNOWN')

    def test_dynamic_global_lookup_captures_all_local_definitions(self):
        source = SOURCE.replace('return helper(x) if residual is None else x + residual',
                                "return globals()[residual](x)")
        before = describe_source(source, ['Layer.forward'])
        after = describe_source(source.replace('return x - 1', 'return x - 2'), ['Layer.forward'])
        self.assertIn('unrelated', before['local_dependencies'])
        self.assertNotEqual(before, after)

    def test_empty_type_parameters_are_portable_between_python_versions(self):
        import ast
        from fault_injection.b3.source_contracts import _canonical
        node=ast.parse('def f(x): return x').body[0]
        baseline=_canonical(node)
        if hasattr(node,'type_params'):del node.type_params
        self.assertEqual(_canonical(node),baseline)

    def test_four_states_and_exact_validation_identity(self):
        env = dict(capability='example', model='m', recipe='r', targets=['layer0'], product='p')
        checks = [dict(status='PASS', evidence={'signature': 'x'})]
        result = assess(checks=checks, environment=env)
        self.assertEqual(result['state'], 'available_unvalidated')
        self.assertTrue(result['allowed']); self.assertFalse(result['qualification_granted'])
        validation = dict(status='PASSED', environment_sha256=fingerprint(env), evidence_sha256='a' * 64)
        self.assertEqual(assess(checks=checks, environment=env, validation=validation)['state'], 'validated')
        self.assertEqual(assess(checks=checks, environment=dict(env, product='new'), validation=validation)['state'], 'available_unvalidated')
        for incomplete in ([], [dict(status='PASS')], [dict(status='UNKNOWN', reason='missing')]):
            self.assertEqual(assess(checks=incomplete, environment=env)['state'], 'unknown')
        self.assertEqual(assess(checks=[dict(status='FAIL', reason='shape', evidence={'shape': 0})], environment=env)['state'], 'unavailable')

    def test_dataclass_declaration_fields_and_decorator_are_in_contract(self):
        source='from dataclasses import dataclass\n@dataclass(frozen=True)\nclass Prepared:\n    q: int\n    scale: float\n'
        expected=describe_source(source,['Prepared'])
        for changed in (source.replace('q: int','q: float'),source.replace('frozen=True','frozen=False'),source.replace('scale: float','extra: float')):
            self.assertNotEqual(describe_source(changed,['Prepared']),expected)
        self.assertEqual(describe_source('# comment\n'+source,['Prepared']),expected)

    def test_single_rank_unknown_or_failure_cannot_be_hidden(self):
        def row(rank, state):
            return dict(rank=rank, environment=dict(state=state, reason=state))
        self.assertFalse(aggregate([row(0, 'validated'), row(1, 'unknown')], (0, 1))['allowed'])
        self.assertEqual(aggregate([row(0, 'validated'), row(1, 'unavailable')], (0, 1))['state'], 'unavailable')
        self.assertEqual(aggregate([row(0, 'validated'), row(1, 'available_unvalidated')], (0, 1))['state'], 'available_unvalidated')
        for rows in ([row(0, 'validated')], [row(0, 'validated'), row(0, 'validated')]):
            self.assertEqual(aggregate(rows, (0, 1))['state'], 'unknown')


if __name__ == '__main__':
    unittest.main()
