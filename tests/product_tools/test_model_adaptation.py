import json,unittest
from pathlib import Path
from dcatpfi_tools.model_adaptation import qwen38_inventory,deepseek_v2_inventory,select,Inventory

class SemanticSelection(unittest.TestCase):
    def setUp(self):
        path=Path(__file__).resolve().parents[2]/'releases/blue-q38-a2-v1-p5-b-20261203/registration/49-actual-target-census.json'
        self.rows=json.loads(path.read_bytes())['items'];self.by={r['mechanism']:r['resolved_targets'] for r in self.rows}
        b=self.by;paths=set()
        for targets in b.values():
            for p in targets:
                if '.fused.' in p:p=p.split('.fused.')[0]
                if p.endswith(('.weight','.weight_scale')):p=p.rsplit('.',1)[0]
                paths.add(p)
        paths.update(p.removesuffix('.attn') for p in b['15.alias_detach'])
        self.arguments=dict(quantized=b['39.output_proxy'],column_parallel=b['39.matmul_range'],full_attention=b['15.alias_detach'],
            rmsnorm=[p for p in b['18.api_half'] if '.fused.' not in p],fused_qk_norm=[p for p in b['18.api_half'] if '.fused.' in p],
            persistent_weight=b['external.row2_faulty_requant'],persistent_scale=b['external.row21_param_perturb'],
            vocabulary_weights=b['external.row12_lm_head_weight'],sampler_noise_observed=True,tp_collective_observed=True,sources={})
        self.paths=paths
    def test_all49_match_actual_v1_census_exactly(self):
        inventory=qwen38_inventory(self.paths,**self.arguments)
        self.assertEqual(len(self.rows),49)
        for r in self.rows:
            with self.subTest(mechanism=r['mechanism']):
                result=select(inventory,r['mechanism'])
                self.assertEqual(result['targets'],r['resolved_targets'])
                self.assertFalse(result['qualification_granted'])
    def test_missing_real_module_not_reconstructed_from_layer_number(self):
        missing='language_model.model.layers.31.mlp.gate_up_proj'
        inventory=qwen38_inventory(self.paths-{missing},**self.arguments)
        self.assertEqual(select(inventory,'31.scale_transfer_break')['status'],'NEEDS_ADAPTATION')
    def test_other_model_has_no_automatic_qwen_target_fallback(self):
        r=select(Inventory('deepseek_v2',{},{}),'22.wrong_row')
        self.assertEqual(r['targets'],[]);self.assertFalse(r['qualification_granted'])
    def test_unknown_model_cannot_borrow_roles_from_known_inventory(self):
        for family in ('unknown','qwen38_v2','deepseek_v4'):
            result=select(Inventory(family,{'rmsnorm_result':['copied.qwen.norm']},{}),'18.api_half')
            self.assertEqual(result['targets'],[])
            self.assertEqual(result['reason'],'MODEL_FAMILY_NOT_ADAPTED')
            self.assertFalse(result['qualification_granted'])
    def test_unobserved_sampling_and_communication_have_no_candidate(self):
        args=dict(self.arguments,sampler_noise_observed=False,tp_collective_observed=False)
        inv=qwen38_inventory(self.paths,**args)
        for name in ('external.row24_exponential_noise','external.row38_hccl_int8'):
            self.assertEqual(select(inv,name)['status'],'NEEDS_ADAPTATION')

    def test_v2_mla_roles_never_authorize_qwen_attention_or_other_norm_variants(self):
        paths={'model.layers.0.input_layernorm','model.layers.0.self_attn.mla_attn.attn',
               'model.layers.0.self_attn.q_proj'}
        inv=deepseek_v2_inventory(paths,rmsnorm=['model.layers.0.input_layernorm'],
            mla_attention=['model.layers.0.self_attn.mla_attn.attn'],
            projections=['model.layers.0.self_attn.q_proj','missing.proj'],sources={'actual':'sha'})
        self.assertEqual(select(inv,'22.wrong_row')['role'],'mla_rotary_input')
        self.assertEqual(select(inv,'39.output_proxy')['targets'],['model.layers.0.self_attn.q_proj'])
        for name in ('18.variance_under4','15.alias_detach','28.fia.query_partition_proxy',
                     'external.row24_exponential_noise','external.row38_hccl_int8'):
            result=select(inv,name)
            self.assertEqual(result['reason'],'MODEL_PRODUCT_ROUTE_NOT_ADAPTED')
            self.assertFalse(result['qualification_granted'])
        self.assertNotIn('full_attention_cache',inv.roles)

    def test_v2_missing_observed_module_does_not_create_a_target(self):
        inv=deepseek_v2_inventory([],rmsnorm=['model.norm'],mla_attention=['model.attention'],
                                 projections=['model.proj'],sources={})
        for name in ('18.api_half','22.wrong_row','39.output_proxy'):
            self.assertEqual(select(inv,name)['targets'],[])
    def test_v2_moe_roles_require_observed_parent_and_do_not_enable_new_routes(self):
        parent='model.layers.1.mlp';gate=parent+'.gate';experts=parent+'.experts';shared=parent+'.shared_experts'
        args=dict(rmsnorm=[],mla_attention=[],projections=[],sources={},moe_parents=[parent],
                  gates=[gate,'missing.gate'],routed_experts=[experts],shared_mlps=[shared],dense_mlps=['model.layers.0.mlp'])
        paths=[parent,gate,experts,shared,'model.layers.0.mlp']
        inv=deepseek_v2_inventory(paths,**args)
        self.assertEqual(inv.roles['router_projection'],[gate])
        self.assertEqual(inv.roles['shared_mlp_result'],[shared])
        self.assertEqual(inv.roles['dense_mlp_result'],['model.layers.0.mlp'])
        self.assertEqual(select(inv,'external.mlp_output_rows')['reason'],'MODEL_PRODUCT_ROUTE_NOT_ADAPTED')
        without_parent=deepseek_v2_inventory(paths[1:],**args)
        self.assertEqual(without_parent.roles['router_projection'],[])
        with self.assertRaisesRegex(ValueError,'V2_SHARED_AND_DENSE_ROLES_OVERLAP'):
            deepseek_v2_inventory(paths,**dict(args,dense_mlps=[shared]))

if __name__=='__main__':unittest.main()
