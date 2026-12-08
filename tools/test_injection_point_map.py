import unittest
from tools.generate_injection_point_map import binding_records, render


class InjectionPointMapTests(unittest.TestCase):
    def test_only_passed_actual_sites_are_positions(self):
        raw = {'ranks': [{'rank': 1, 'value': {'bindings': {
            'C01': {'status': 'PASS', 'sites': [{'site_id': 'real.layer'}], 'binding_sha256': 'binding-proof'},
            'C06': {'status': 'unknown', 'sites': [{'site_id': 'hypothetical'}]},
            'C14': {'status': 'PASS', 'sites': []},
        }}}]}
        rows = list(binding_records(raw))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['sites'], ['real.layer'])
        self.assertEqual(rows[0]['rank'], 1)
        self.assertEqual(rows[0]['binding_sha256'], 'binding-proof')
        self.assertEqual(rows[0]['pointer'], '/ranks/0/value/bindings/C01')

    def test_unknown_contract_has_no_invented_location(self):
        c = dict(id='C14', title='MLA', fixed_layer='dispatch', public_names=['rope'],
            discovery_provider=dict(source_refs=['reviewed_function']), depends_on=['runtime_source'],
            lifecycle=dict(write_phase='arguments', consume_phase=['prefill'], recovery_phase='clean'),
            impact_scope=dict(while_enabled='当前未观测'), a2_observations=[])
        text = render({'contracts': [c]}, {})
        self.assertIn('未观测，不列可用位置', text)
        self.assertNotIn('layer.0', text)

    def test_readonly_operator_not_promoted_to_binding(self):
        text = render({'contracts': [], 'readonly_operator_appendix': {
            'raw_manifest_sha256': 'a'*64,
            'operators': [dict(name='aten::cumsum', calls=3, ranks=[0, 1], schemas=['observed-schema'])]}}, {})
        self.assertIn('不计入 ca63 的 live binding', text)
        self.assertIn('aten::cumsum', text)


if __name__ == '__main__':
    unittest.main()
