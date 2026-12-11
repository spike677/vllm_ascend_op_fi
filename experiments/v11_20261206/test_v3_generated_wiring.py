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
            self.assertEqual(set(image['model_role_wiring'][MODEL]),{ROLE,'decoder.mlp_output','decoder.swiglu_output'})
            wiring=image['model_role_wiring'][MODEL][ROLE]
            self.assertEqual(wiring['binding_scope'],['layers',['input_layernorm','post_attention_layernorm']])
            self.assertTrue(any(r['path'].endswith('/glm4.py') for r in wiring['source_evidence']))

    def test_dynamic_missing_ownership_or_unique_target_still_refuses(self):
        for image in REGISTRY['images'].values():
            wiring=image['model_role_wiring'][MODEL][ROLE];rule=image['roles'][ROLE]
            for sharing,unique in ((False,True),(True,False)):
                result=from_protocols({'scope':ROLE},rule,model_evidence=wiring['source_evidence'],
                    patterns=patterns_for_role(ROLE),adapters=ADAPTERS,sharing_proven=sharing,
                    targets_unique=unique,model_wiring=wiring)
                self.assertFalse(result['eligible_for_role_trial'])

if __name__=='__main__':unittest.main()
