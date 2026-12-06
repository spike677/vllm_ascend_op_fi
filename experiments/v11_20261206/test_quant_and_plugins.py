import types,unittest
from test_model_roles import model_fixture,ColumnParallelLinear
from fault_injection.b3.model_roles import SemanticTargets
from fault_injection.b3.model_profile import feature_profile
from fault_injection.b3.model_plugins import ModelPluginRegistry,V4_ROLES,review_router_control

class AscendUnquantizedLinearMethod:pass

class QuantAndPluginsTests(unittest.TestCase):
    def test_mixed_actual_schemes_exclude_unquantized_and_unknown_outer(self):
        m,r=model_fixture();layer=m.language_model.model.layers[0]
        layer.linear_attn.in_proj_ba=ColumnParallelLinear()
        layer.linear_attn.in_proj_ba.quant_method=AscendUnquantizedLinearMethod()
        layer.linear_attn.out_proj.quant_method=AscendUnquantizedLinearMethod()
        layer.mlp.down_proj.quant_method=types.SimpleNamespace()
        resolver=SemanticTargets(m,runner=r)
        p=feature_profile(resolver)['quantization'];values={v['path']:v for v in p['layers']}
        self.assertTrue(values['language_model.model.layers.0.linear_attn.in_proj_ba']['scheme'].endswith('AscendUnquantizedLinearMethod'))
        self.assertIsNone(values['language_model.model.layers.0.mlp.down_proj']['inner'])
        selected=dict(resolver.resolve('decoder.dynamic_quant_projection'))
        self.assertNotIn('language_model.model.layers.0.linear_attn.out_proj',selected)
        self.assertNotIn('language_model.model.layers.0.mlp.down_proj',selected)
        self.assertIn('language_model.model.layers.0.mlp.gate_up_proj',selected)
        self.assertFalse(p['qualification_granted'])

    def test_padding_missing_keeps_router_and_combine_waiting(self):
        registry=ModelPluginRegistry()
        for role in V4_ROLES:registry.register(role)
        for role in V4_ROLES[:2]:
            evidence={k:True for k in role.required_evidence};evidence['valid_padding_rows']=False
            result=registry.review(role.name,evidence)
            self.assertEqual(result['status'],'WAIT_EVIDENCE');self.assertFalse(result['injection_enabled'])
        with self.assertRaisesRegex(ValueError,'CONFLICT'):registry.register(V4_ROLES[0])
        with self.assertRaisesRegex(ValueError,'CONFLICT'):ModelPluginRegistry(['v4.router_scores']).register(V4_ROLES[0])

    def test_router_true_negative_controls_are_prewrite(self):
        good=dict(owner='a',expected_owner='a',members=list(range(8)),replies=[dict(rank=r,owner='a',written=False) for r in range(8)],parameters={'variant':'router_quant_noise'})
        self.assertEqual(review_router_control(**good)['writes'],0)
        for changes,code in ((dict(parameters={'variant':'invalid'}),'INVALID_PARAMETERS'),(dict(owner='b'),'OWNER_MISMATCH'),(dict(replies=good['replies'][:-1]),'RANK_SET_MISMATCH')):
            with self.assertRaisesRegex(ValueError,code):review_router_control(**dict(good,**changes))
