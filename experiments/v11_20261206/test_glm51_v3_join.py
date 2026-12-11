import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
from fault_injection.b3.component_rules import REGISTRY
from fault_injection.b3.component_registry import ComponentRegistry
from fault_injection.b3.recipes import recipe


class Tests(unittest.TestCase):
    def test_exact_head_variants_only_and_actual_protocol_still_required(self):
        for image,rules in REGISTRY['images'].items():
            full=('vllm.model_executor.models.deepseek_v2.GlmMoeDsaForCausalLM' if rules['profile']=='026' else 'vllm_ascend.models.deepseek_mtp.AscendGlmMoeDsaForCausalLM')
            module,name=full.rsplit('.',1);model=type(name,(),{'__module__':module})();model.model=NS()
            reg=ComponentRegistry(image,model=model,runner=NS())
            roles=rules['model_role_wiring'][full];self.assertEqual(set(roles),{'decoder.lm_head','decoder.logits'})
            count=0
            for role,decl in roles.items():
                ref=next(r for r in decl['source_evidence'] if r['path']==module.replace('.','/')+'.py')
                with patch.object(reg,'source',return_value={'path':ref['path'],'sha256':ref['sha256']}),patch('fault_injection.b3.head_protocol.check') as check:
                    for name in decl['reviewed_internal_names']:
                        result=reg.preflight(recipe(name)[0],[('real_head',object())]);count+=1
                        self.assertTrue(result['eligible_for_role_trial']);self.assertFalse(result['qualification_granted'])
                    self.assertEqual(check.call_count,len(decl['reviewed_internal_names']))
                    with self.assertRaisesRegex(ValueError,'VARIANT_COMPOSITION'):
                        reg.preflight(dict(scope=role,name='foreign'),[('real_head',object())])
                with patch.object(reg,'source',return_value={'path':ref['path'],'sha256':ref['sha256']}),patch('fault_injection.b3.head_protocol.check',side_effect=ValueError('HEAD_CHANGED')):
                    with self.assertRaisesRegex(ValueError,'HEAD_CHANGED'):reg.preflight(recipe(decl['reviewed_internal_names'][0])[0],[('real_head',object())])
            self.assertEqual(count,5)
            with self.assertRaisesRegex(ValueError,'ROLE_COMPOSITION'):
                reg.role('attention.new_key_all_layers')

    def test_changed_model_source_is_rejected_before_head_guard(self):
        for image,rules in REGISTRY['images'].items():
            full=next(n for n in rules['model_role_wiring'] if n.endswith('GlmMoeDsaForCausalLM'))
            module,name=full.rsplit('.',1);model=type(name,(),{'__module__':module})();model.model=NS()
            reg=ComponentRegistry(image,model=model,runner=NS())
            with patch.object(reg,'source',return_value={'path':'foreign.py','sha256':'0'*64}),patch('fault_injection.b3.head_protocol.check') as check:
                with self.assertRaisesRegex(ValueError,'MODEL_SOURCE_CHANGED'):reg.role('decoder.logits')
                check.assert_not_called()
