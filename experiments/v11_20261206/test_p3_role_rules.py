import unittest
from p3_role_rules import RuleMatcher, observe
from p3_offline_report import equivalence


def module(path, type_name='Module', **fields):
    return dict(path=path, type=type_name, mro=[type_name], geometry={}, parameters={}, **fields)


def tensor(storage='a'):
    return dict(storage_id=storage, shape=[2, 4], stride=[4, 1], offset=0, dtype='torch.int8')


class RoleRulesTests(unittest.TestCase):
    def test_historical_all_names_and_native_absence_explicit(self):
        result = equivalence()
        self.assertEqual(result['status'], 'PASS')
        self.assertEqual((result['public_names'], result['internal_recipes'], len(result['rows'])), (65, 67, 134))
        self.assertEqual(sum(r['missing_live_target_declaration'] for r in result['rows']), 8)
        self.assertFalse(result['product_resolver_switched'])

    def test_missing_layer_does_not_discard_other_layer(self):
        roots = ['model.layers.0', 'model.layers.1']
        matcher = RuleMatcher(dict(modules=[module(p) for p in roots] + [module(roots[0] + '.mlp')]))
        result = matcher.candidates('decoder.mlp_output')
        self.assertEqual([c['path'] for c in result['candidates']], [roots[0] + '.mlp'])
        self.assertEqual(result['missing'], [dict(path=roots[1] + '.mlp', reason='ATTRIBUTE_ABSENT')])

    def test_class_name_is_not_observed_quant_pair(self):
        m = module('model.layers.0.o_proj', quantization={'scheme': 'AscendW8A8DynamicLinearMethod'})
        self.assertEqual(RuleMatcher(dict(modules=[m])).candidates('decoder.dynamic_quant_projection')['status'], 'NO_CANDIDATE')
        result = RuleMatcher(dict(modules=[m]), {m['path']: {'quant_pairs': 1}}).candidates('decoder.dynamic_quant_projection')
        self.assertEqual(len(result['candidates']), 1)
        self.assertFalse(result['injection_allowed'])

    def test_proxy_is_explicit_and_json_cannot_grant_pass(self):
        root = 'model.layers.0'
        matcher = RuleMatcher(dict(modules=[module(root), module(root + '.hc.norm', 'GroupedGemmaRMSNorm')]))
        result = matcher.candidates('decoder.input_and_post_attention_norm')
        self.assertTrue(result['candidates'][0]['proxy'])
        self.assertIn('Gated residual', result['candidates'][0]['semantic_difference'])
        with self.assertRaisesRegex(ValueError, 'CANNOT_GRANT_PASS'):
            matcher.candidates('decoder.mlp_output', [dict(role='decoder.mlp_output', path=root, status='PASS')])
        result = matcher.candidates('decoder.mlp_output', [dict(role='decoder.mlp_output', path=root, confidence=1)])
        self.assertEqual(result['candidates'][0]['confirmation'], 'PENDING_BOUNDED_TRIAL')

    def test_discovery_does_not_expand_original_projection_scope(self):
        modules=[module('model.layers.0.'+name) for name in ('o_proj','gate_up_proj','qkv_proj')]
        facts={m['path']:{'quant_pairs':1} for m in modules}
        result=RuleMatcher(dict(modules=modules),facts).candidates('decoder.dynamic_quant_projection')
        self.assertEqual([c['path'] for c in result['candidates']],['model.layers.0.o_proj','model.layers.0.gate_up_proj'])

    def test_quant_pair_requires_same_frame_site_and_tensor(self):
        dq = dict(sequence=1, frame=1, kind='operator', name='npu::npu_dynamic_quant', module_stack=['site'], inputs={}, outputs=[tensor()])
        qm = dict(sequence=2, frame=1, kind='operator', name='npu::npu_quant_matmul', module_stack=['site'], inputs={'x': [tensor()]}, outputs=[])
        self.assertEqual(observe([dq, qm])['site']['quant_pairs'], 1)
        for change in (dict(frame=2), dict(module_stack=['other']), dict(inputs={'x': [tensor('other')]})):
            result = observe([dq, dict(qm, **change)])
            self.assertEqual(sum(v['quant_pairs'] for v in result.values()), 0)

    def test_unknown_operator_and_later_frame_not_readers(self):
        output = dict(sequence=1, frame=1, kind='module_output', site='site', outputs=[tensor()])
        op = dict(sequence=2, frame=1, kind='operator', name='custom::unknown', module_stack=[], inputs=[tensor()], outputs=[])
        self.assertEqual(observe([output, op])['site']['readers'], [])
        self.assertEqual(observe([output, dict(op, name='aten::mul')])['site']['readers'], ['aten::mul'])
        self.assertEqual(observe([output, dict(op, name='aten::mul', frame=2)])['site']['readers'], [])

    def test_duplicate_paths_rejected(self):
        with self.assertRaisesRegex(ValueError, 'DUPLICATE_PATH'):
            RuleMatcher(dict(modules=[module('x'), module('x')]))


if __name__ == '__main__':
    unittest.main()
