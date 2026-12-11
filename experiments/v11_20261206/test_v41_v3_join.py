import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
from fault_injection.b3.component_rules import REGISTRY
from fault_injection.b3.component_registry import ComponentRegistry
from fault_injection.b3.recipes import recipe

class Tests(unittest.TestCase):
    def test_v41_only_standard_tp_and_live_group_guard(self):
        root='vllm_ascend.models.deepseek_v41.vl_model.AscendDeepseekV41ForCausalLM'
        for digest,rules in REGISTRY['images'].items():
            if rules['profile']=='026':
                self.assertNotIn(root,rules['model_role_wiring']);continue
            roles=rules['model_role_wiring'][root]
            self.assertEqual(set(roles),{'tp.collective_buffers'})
            module,name=root.rsplit('.',1);model=type(name,(),{'__module__':module})();model.model=NS()
            reg=ComponentRegistry(digest,model=model,runner=NS())
            decl=roles['tp.collective_buffers'];ref=next(r for r in decl['source_evidence'] if r['path']==module.replace('.','/')+'.py')
            self.assertEqual(len(decl['reviewed_internal_names']),2)
            with patch.object(reg,'source',return_value={'path':ref['path'],'sha256':ref['sha256']}),patch('fault_injection.b3.collective_protocol.check') as check:
                for variant in decl['reviewed_internal_names']:
                    result=reg.preflight(recipe(variant)[0],[('@tp',object())])
                    self.assertTrue(result['eligible_for_role_trial']);self.assertFalse(result['qualification_granted'])
                self.assertEqual(check.call_count,2)
                with self.assertRaisesRegex(ValueError,'ROLE_COMPOSITION'):reg.role('decoder.logits')
            with patch.object(reg,'source',return_value={'path':ref['path'],'sha256':ref['sha256']}),patch('fault_injection.b3.collective_protocol.check',side_effect=ValueError('TP_CHANGED')):
                with self.assertRaisesRegex(ValueError,'TP_CHANGED'):reg.preflight(recipe(decl['reviewed_internal_names'][0])[0],[('@tp',object())])
            with patch.object(reg,'source',return_value={'path':'foreign.py','sha256':'0'*64}):
                with self.assertRaisesRegex(ValueError,'MODEL_SOURCE_CHANGED'):reg.role('tp.collective_buffers')
