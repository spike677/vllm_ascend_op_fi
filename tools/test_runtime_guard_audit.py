"""Offline tooling tests; no device evidence or product switches."""
import json
import types
import unittest
from unittest import mock
from pathlib import Path
from tools.component_change_impact import impact
from tools.audit_runtime_device_guards import inventory,ROOT


class GuardAuditTests(unittest.TestCase):
    def test_old_lm_head_guard_is_visible_to_impact_tool(self):
        r=impact(['src/demoncat/runtime/vllm_ascend/worker_extension/qwen38/lm_head_provider.py'])
        self.assertFalse(r['unmapped'])
        self.assertTrue(any(x['function']=='audit_sources' for x in r['legacy_and_device_guards']))
        self.assertTrue(r['retest_names'])
        self.assertFalse(r['qualification_transferred'])

    def test_guard_inventory_includes_tensor_device_and_legacy_boundaries(self):
        rows=inventory()['guards']; by={(Path(r['path']).name,r['function']):r for r in rows}
        for key in [('weights.py','prepare_metadata'),('runtime.py','_describe'),
                    ('runner_adapters.py','select_adapter'),('rope_contracts.py','validate_parent')]:
            self.assertTrue(by[key]['device_conditions'])
        self.assertEqual(by['lm_head_provider.py','audit_sources']['boundary']['caught'],['Exception'])
        self.assertEqual(by['sampling.py','validate']['boundary']['caught'],['Exception'])

    def test_missing_sampling_module_only_disables_sampling(self):
        from fault_injection.b3.runtime import Runtime
        from fault_injection.b3.group import Group
        from fault_injection.b3.recipes import RECIPES
        from test_runtime_candidate import Runner,Norm
        runner=Runner();runner.sampler=Norm()
        subset={n:r for n,r in RECIPES.items() if r['kind']=='sampling' or n=='b3.row18.norm_output'}
        with mock.patch.dict(RECIPES,subset,clear=True), mock.patch.dict('sys.modules',{
                'vllm_ascend.sample.sampler':None}):
            runtime=Runtime(types.SimpleNamespace(rank=0,model_runner=runner),group=Group((0,1),0),
                        exchange=lambda r:[dict(r,rank=i) for i in (0,1)])
            for name in subset:
                self.assertEqual(runtime.catalogue[name]['supported'],name=='b3.row18.norm_output')

    def test_public_foundation_and_provider_reasons_both_visible(self):
        from fault_injection.b3.contract_runtime import catalogue
        from fault_injection.b3.recipes import RECIPES
        name=next(n for n,r in RECIPES.items() if r['handler']=='vocabulary_zero')
        store=types.SimpleNamespace(foundation=lambda:dict(status='UNKNOWN'),report=lambda _:dict(),
            recipe_state=lambda *args:dict(allowed=False,state='unknown',reason='FOUNDATION_UNPROVEN'))
        r=types.SimpleNamespace(contract_store=store,catalogue={name:dict(supported=False,
            reason='LM_HEAD_SOURCE_CHANGED',environment=dict(state='unavailable',allowed=False))})
        entries,_=catalogue(r)
        self.assertEqual(entries[name]['reason'],'LM_HEAD_SOURCE_CHANGED')
        self.assertEqual(entries[name]['foundation_reason'],'FOUNDATION_UNPROVEN')
        self.assertEqual(r.catalogue[name]['reason'],'LM_HEAD_SOURCE_CHANGED')


if __name__=='__main__':unittest.main()
