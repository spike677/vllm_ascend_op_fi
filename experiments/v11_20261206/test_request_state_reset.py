import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch
from fault_injection.b3.request_state_reset import reset, prepare


def runtime():
    spec = type('MambaSpec', (), {'__module__':'vllm.v1.kv_cache_interface'})()
    caches = [torch.ones(2,3), torch.ones(2,4)]
    runner=NS(vllm_config=NS(model_config=NS(enforce_eager=True),speculative_config=None),
        cache_config=NS(cache_dtype='auto'), kv_caches=[caches],
        compilation_config=NS(static_forward_context={'state':NS(kv_cache=caches)}),
        kv_cache_config=NS(kv_cache_groups=[NS(layer_names=['state'],kv_cache_spec=spec,is_eagle_group=False)]))
    return NS(runner=runner, model=torch.nn.Linear(3,4), owner=None,in_step=False,
        runner_adapter=NS(require_idle=lambda:None), group=NS(members=(2,4,6,8)),rank=2,
        boot_id='boot2',fence=lambda:None,quarantined=False)


class RequestStateResetTests(unittest.TestCase):
    def payload(self):return dict(phase='prepare',prefix_reset_confirmed=True,boot_ids={str(r):'boot'+str(r) for r in (2,4,6,8)})
    def test_prepare_does_not_write_commit_clears_both_state_views(self):
        r=runtime();before=r.model.weight.detach().clone();p=self.payload()
        with patch('fault_injection.b3.request_state_reset.verify_sources',return_value={'CPU_FIXTURE':'test'}):
            prepared=reset(r,p)
            self.assertTrue(all(t.count_nonzero()>0 for t in r.runner.kv_caches[0]))
            p.update(phase='commit',tokens={str(i):prepared['token'] for i in (2,4,6,8)})
            done=reset(r,p)
        self.assertTrue(done['request_state_resolved'])
        self.assertTrue(all(t.count_nonzero()==0 for t in r.runner.kv_caches[0]))
        self.assertTrue(torch.equal(before,r.model.weight))
    def test_parameter_alias_and_unreviewed_spec_reject_before_write(self):
        for change in ('alias','spec','active','draft'):
            r=runtime()
            if change=='alias':r.runner.kv_caches[0][0]=r.model.weight
            if change=='spec':r.runner.kv_cache_config.kv_cache_groups[0].kv_cache_spec=NS()
            if change=='active':r.owner='owner'
            if change=='draft':r.runner.vllm_config.speculative_config=NS()
            with self.assertRaises(ValueError):prepare(r)
            self.assertTrue(r.runner.kv_caches[0][1].count_nonzero()>0)
    def test_missing_prepare_or_changed_storage_rejects(self):
        r=runtime();p=self.payload()
        with patch('fault_injection.b3.request_state_reset.verify_sources',return_value={}):
            prepared=reset(r,p)
            p.update(phase='commit',tokens={'2':prepared['token']})
            with self.assertRaisesRegex(ValueError,'ALL_PREPARES'):reset(r,p)
            p['tokens']={str(i):prepared['token'] for i in (2,4,6,8)}
            r.runner.kv_caches[0][0]=torch.ones(2,3)
            with self.assertRaisesRegex(ValueError,'PREPARE_CHANGED'):reset(r,p)

    def test_new_group_direct_specs_reset_without_legacy_field(self):
        r=runtime();old=r.runner.kv_cache_config.kv_cache_groups[0]
        r.runner.kv_cache_config.kv_cache_groups=[NS(layer_names=['state'],
            kv_cache_specs={'state':old.kv_cache_spec},host_resident=False,role='default')]
        p=self.payload()
        with patch('fault_injection.b3.request_state_reset.verify_sources',return_value={}):
            receipt=reset(r,p)
            self.assertTrue(all(t.count_nonzero()>0 for t in r.runner.kv_caches[0]))
            p.update(phase='commit',tokens={str(i):receipt['token'] for i in (2,4,6,8)})
            result=reset(r,p)
        self.assertTrue(result['evidence']['all_views_zero_verified'])
    def test_new_group_unreviewed_pool_and_layer_map_rejected_without_write(self):
        for change in ('host','role','map'):
            r=runtime();spec=r.runner.kv_cache_config.kv_cache_groups[0].kv_cache_spec
            group=NS(layer_names=['state'],kv_cache_specs={'state':spec},host_resident=False,role='default')
            if change=='host':group.host_resident=True
            if change=='role':group.role='hisparse_indexer'
            if change=='map':group.kv_cache_specs['unbound']=spec
            r.runner.kv_cache_config.kv_cache_groups=[group]
            with self.assertRaises(ValueError):prepare(r)
            self.assertTrue(all(t.count_nonzero()>0 for t in r.runner.kv_caches[0]))

    def test_ascend_compat_specs_and_draft_guard(self):
        for name in ('FullAttentionSpec','LegacyMambaSpec'):
            r=runtime();g=r.runner.kv_cache_config.kv_cache_groups[0]
            g.kv_cache_spec=type(name,(),{'__module__':'vllm_ascend.core.kv_cache_compat'})()
            self.assertEqual(prepare(r)[0],['state'])
            g.kv_cache_spec.is_draft=True
            with self.assertRaisesRegex(ValueError,'SPEC_FEATURE_UNREVIEWED'):prepare(r)
            self.assertTrue(all(t.count_nonzero()>0 for t in r.runner.kv_caches[0]))
    def test_same_name_foreign_spec_is_not_accepted(self):
        r=runtime();r.runner.kv_cache_config.kv_cache_groups[0].kv_cache_spec=type('FullAttentionSpec',(),{'__module__':'other_plugin'})()
        with self.assertRaisesRegex(ValueError,'SPEC_UNREVIEWED'):prepare(r)

    def test_framework_inference_tensors_reset_in_inference_mode(self):
        with torch.inference_mode():r=runtime()
        p=self.payload()
        with patch('fault_injection.b3.request_state_reset.verify_sources',return_value={}):
            receipt=reset(r,p)
            p.update(phase='commit',tokens={str(i):receipt['token'] for i in (2,4,6,8)})
            result=reset(r,p)
        self.assertTrue(result['request_state_resolved'])
        self.assertFalse(r.quarantined)
        self.assertTrue(all(t.count_nonzero()==0 for t in r.runner.kv_caches[0]))
