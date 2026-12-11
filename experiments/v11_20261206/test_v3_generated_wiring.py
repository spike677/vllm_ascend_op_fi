import unittest
from fault_injection.b3.component_rules import REGISTRY
from fault_injection.b3.composition_gate import ADAPTERS, patterns_for_role, from_protocols
from fault_injection.b3.composition_prediction import predict

MODEL='vllm.model_executor.models.glm4.Glm4ForCausalLM'
ROLE='decoder.input_and_post_attention_norm'

class Tests(unittest.TestCase):
    def test_two_images_use_same_five_condition_gate(self):
        for image in REGISTRY['images'].values():
            wiring=image['model_role_wiring'][MODEL][ROLE]
            rule=dict(image['roles'][ROLE],model_wiring=wiring)
            live=from_protocols({'scope':ROLE},rule,model_evidence=wiring['source_evidence'],
                patterns=patterns_for_role(ROLE),adapters=ADAPTERS,sharing_proven=True,
                targets_unique=True,model_wiring=wiring)
            prediction=predict(live['facts'],ADAPTERS,fidelity='effect_proxy')
            self.assertTrue(live['eligible_for_role_trial'])
            self.assertEqual(prediction['static_gate']['eligible_for_role_trial'],live['eligible_for_role_trial'])
            self.assertFalse(prediction['qualification_granted'])
            self.assertFalse(prediction['open'])

    def test_glm_other_roles_are_not_promoted_by_model_presence(self):
        for image in REGISTRY['images'].values():
            self.assertEqual(set(image['model_role_wiring'][MODEL]),{ROLE,'tp.collective_buffers','decoder.mlp_output','decoder.swiglu_output','decoder.generic_activation','attention.new_key_all_layers','decoder.lm_head','decoder.logits','attention.full_attention_backend','decoder.final_mlp_output_projection.last_valid_token'} | ({'sampler.exponential_noise'} if image['profile']=='026' else set()))
            wiring=image['model_role_wiring'][MODEL][ROLE]
            self.assertEqual(wiring['binding_scope'],['layers',['input_layernorm','post_attention_layernorm']])
            self.assertTrue(any(r['path'].endswith('/glm4.py') for r in wiring['source_evidence']))

    def test_generic_activation_covers_four_modules_and_seven_variants(self):
        for image in REGISTRY['images'].values():
            role='decoder.generic_activation'
            wiring=image['model_role_wiring'][MODEL][role]
            self.assertEqual(len(wiring['reviewed_internal_names']),7)
            self.assertEqual(wiring['binding_scope'],['layers',['input_layernorm','post_attention_layernorm','mlp','self_attn|linear_attn']])
            protocol=wiring['protocols'][0]
            self.assertEqual(len(protocol['consumers']),4)
            self.assertTrue(any('self.self_attn hidden output' in value for value in protocol['consumers']))
            impl=image['roles'][role]['implementations']
            self.assertIn('vllm.model_executor.models.glm4.Glm4Attention',impl)
            self.assertIn('vllm.model_executor.models.llama.LlamaMLP',impl)

    def test_kv_review_keeps_native_proof_separate_and_pre_rope_closed(self):
        for image in REGISTRY['images'].values():
            wiring=image['model_role_wiring'][MODEL]['attention.new_key_all_layers']
            self.assertEqual(len(wiring['reviewed_internal_names']),13)
            self.assertFalse(any(n.endswith('_pre') for n in wiring['reviewed_internal_names']))
            self.assertNotIn('conditions',wiring)
            self.assertEqual(wiring['variant_wiring']['b3.row41.kv_tail_corruption']['runtime_requirements'],['glm_native_vtail'])
            self.assertEqual(wiring['variant_wiring']['b3.row14.key_integer_quant.token_post']['runtime_requirements'],['glm_causal_full_attention'])
            self.assertEqual({p['component'] for p in wiring['protocols']},{'KV.paged_attention','GLM.Native_V_tail'})

    def test_attention_output_review_does_not_promote_native_destination(self):
        for image in REGISTRY['images'].values():
            wiring=image['model_role_wiring'][MODEL]['attention.full_attention_backend']
            self.assertEqual(wiring['reviewed_internal_names'],['b3.row15.alias_write_loss','b3.row28.attention_denominator_proxy'])
            self.assertEqual(wiring['runtime_requirements'],['glm_causal_full_attention'])
            self.assertEqual(wiring['protocols'][0]['component'],'GLM.full_attention_output')
            self.assertIn('not an internal denominator replay',wiring['protocols'][0]['semantics'])

    def test_sampling_review_is_v1_only(self):
        for image in REGISTRY['images'].values():
            wiring=image['model_role_wiring'][MODEL]
            if image['profile']=='026':
                self.assertEqual(wiring['sampler.exponential_noise']['runtime_requirements'],['glm_v1_sampling'])
                self.assertEqual(wiring['sampler.exponential_noise']['reviewed_internal_names'],['b3.row24.sampling_noise_bias'])
            else:self.assertNotIn('sampler.exponential_noise',wiring)

    def test_variant_review_is_exact_and_precedes_composition(self):
        from unittest.mock import patch
        from fault_injection.b3.component_registry import ComponentRegistry
        from fault_injection.b3.unreviewed_path import UnreviewedPath
        for digest,image in REGISTRY['images'].items():
            for role,common in image['model_role_wiring'][MODEL].items():
                proofs=list(common['variant_wiring'].values()) if 'variant_wiring' in common else [common]
                for wiring in proofs:
                    names=wiring['reviewed_internal_names'];self.assertTrue(names)
                    rule=dict(image['roles'][role],model_wiring=wiring)
                    registry=ComponentRegistry(digest)
                    with patch('fault_injection.b3.collective_protocol.check') as live, patch.object(registry,'role',return_value=rule), patch(
                            'fault_injection.b3.composition_gate.from_protocols',return_value={'checked':True}) as gate:
                        for name in (None,'unreviewed.same_role',names[0]+'.suffix'):
                            with self.assertRaisesRegex(UnreviewedPath,'M2_VARIANT_COMPOSITION_REVIEW_REQUIRED'):
                                registry.preflight({'scope':role,'name':name},[('target',object())])
                        gate.assert_not_called();live.assert_not_called()
                        for name in names:
                            self.assertTrue(registry.preflight({'scope':role,'name':name},[('@tp' if role=='tp.collective_buffers' else 'target',object())])['checked'])
                        self.assertEqual(gate.call_count,len(names))

    def test_dynamic_missing_ownership_or_unique_target_still_refuses(self):
        for image in REGISTRY['images'].values():
            wiring=image['model_role_wiring'][MODEL][ROLE];rule=image['roles'][ROLE]
            for sharing,unique in ((False,True),(True,False)):
                result=from_protocols({'scope':ROLE},rule,model_evidence=wiring['source_evidence'],
                    patterns=patterns_for_role(ROLE),adapters=ADAPTERS,sharing_proven=sharing,
                    targets_unique=unique,model_wiring=wiring)
                self.assertFalse(result['eligible_for_role_trial'])

if __name__=='__main__':unittest.main()
