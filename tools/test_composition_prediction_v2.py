import copy,os,unittest
from pathlib import Path
from freeze_composition_predictions_v2 import load,predict

class PredictionTests(unittest.TestCase):
    def test_prediction_and_live_preflight_share_gate_and_role_proof(self):
        product=Path(os.environ['DCAT_PRODUCT_SOURCE'])
        gate=load(product/'fault_injection/b3/composition_gate.py','test_gate')
        registry=load(product/'fault_injection/b3/component_rules.py','test_registry').REGISTRY
        role='decoder.input_and_post_attention_norm'
        name='vllm.model_executor.models.deepseek_v2:DeepseekV2ForCausalLM'
        row=dict(row=30,public_name='norm.variance',internal_name='arbitrary_variant_not_an_allowlist',component_role=role,fidelity='mechanism')
        for original in registry['images'].values():
            image=copy.deepcopy(original);wiring=image['model_role_wiring'][name.replace(':','.')][role]
            offline=predict(row,image,name,gate,[])
            live=gate.from_protocols({'scope':role},image['roles'][role],model_evidence=wiring['source_evidence'],
                patterns=gate.patterns_for_role(role),adapters=gate.ADAPTERS,sharing_proven=True,targets_unique=True,model_wiring=wiring)
            self.assertTrue(offline['static_gate']['eligible_for_role_trial'])
            self.assertEqual(offline['static_gate']['eligible_for_role_trial'],live['eligible_for_role_trial'])
            wiring['conditions']['producer_consumer']['state']='UNKNOWN'
            self.assertIn('producer_consumer',predict(row,image,name,gate,[])['static_gate']['missing'])
            self.assertFalse(predict(row,image,name,gate,['actual model mapping unknown'])['static_gate']['eligible_for_role_trial'])

if __name__=='__main__':unittest.main()
