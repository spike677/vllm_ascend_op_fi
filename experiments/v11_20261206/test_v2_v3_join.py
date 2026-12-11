import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
from fault_injection.b3.component_rules import REGISTRY
from fault_injection.b3.component_registry import ComponentRegistry
from fault_injection.b3.recipes import recipe
from fault_injection.b3.unreviewed_path import UnreviewedPath


class V2V3JoinTests(unittest.TestCase):
    def test_eight_variants_use_exact_names_and_same_live_requirement(self):
        cls=type('DeepseekV2ForCausalLM',(),{'__module__':'vllm.model_executor.models.deepseek_v2'})
        key=cls.__module__+'.'+cls.__name__
        for image,rules in REGISTRY['images'].items():
            count=0
            for role in ('decoder.input_and_post_attention_norm','decoder.lm_head','decoder.logits'):
                decl=rules['model_role_wiring'][key][role]
                self.assertEqual(len(decl['supersedes_m1_wiring_sha256']),64)
                ref=next(r for r in decl['source_evidence'] if r['path']=='vllm/model_executor/models/deepseek_v2.py')
                model=cls();model.model=NS(layers=[])
                reg=ComponentRegistry(image,model=model,runner=NS())
                guard='mla_norm_protocol' if 'norm' in role else 'head_protocol'
                with patch.object(reg,'source',return_value={'path':ref['path'],'sha256':ref['sha256']}),patch('fault_injection.b3.'+guard+'.check') as check:
                    for name in decl['reviewed_internal_names']:
                        definition,_=recipe(name);before=check.call_count
                        result=reg.preflight(definition,[('real_site',object())])
                        self.assertTrue(result['eligible_for_role_trial']);self.assertFalse(result['qualification_granted'])
                        self.assertEqual(check.call_count,before+1);count+=1
                    with self.assertRaisesRegex(UnreviewedPath,'VARIANT_COMPOSITION'):
                        reg.preflight({'name':'foreign_variant','scope':role},[('real_site',object())])
                with patch.object(reg,'source',return_value={'path':ref['path'],'sha256':ref['sha256']}),patch('fault_injection.b3.'+guard+'.check',side_effect=ValueError('actual branch differs')):
                    with self.assertRaisesRegex(ValueError,'actual branch differs'):
                        reg.preflight(recipe(decl['reviewed_internal_names'][0])[0],[('real_site',object())])
            self.assertEqual(count,8)
