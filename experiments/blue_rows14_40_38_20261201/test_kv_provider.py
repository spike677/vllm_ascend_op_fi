import unittest,torch
from types import SimpleNamespace as NS
from fault_injection.engines.region_lease import RegionLeases
from demoncat.runtime.vllm_ascend.worker_extension.persistent_kv_regions import RequestKVRegions
from kv_rows_provider import Row14Provider,outside_digest

class KVProviderTests(unittest.TestCase):
    def test_actual_slot_only_change_non_targets_and_before_free_restore(self):
        storage=torch.linspace(-3,2,144).to(torch.bfloat16)
        key=storage[:72].reshape(3,4,2,3);value=storage[72:].reshape(3,4,2,3);before=storage.clone()
        p=object.__new__(Row14Provider);p.current_request='req';p.sequence=0;p.peak_bytes=0;p.call_events=[];p.readers=[];p.inside=0;p.slot_by_name={};p.format='int8';p.granularity='per_token'
        p.sites=[('layer',None)]
        notice=dict(request_id='req',request_generation=1,pages=[[0,0],[0,1]],full_attention_layers=['layer'],allocation_block_sizes={'0':4},before_free=False)
        p.worker=NS(_v2_kv_notice=notice)
        p.runner=NS(input_batch=NS(block_table=NS(block_tables=[NS(physical_block_size=4,block_size=4,blocks_per_phys_block=1,dcp_world_size=1)])))
        leases=RegionLeases('owner',1,stream=lambda:0,complete=lambda s:None)
        p.regions=RequestKVRegions(leases,owner_observation=p.owner_observation,maximum_bytes=4096)
        p.after_writer('layer',NS(key_cache=key,value_cache=value),dict(slot_mapping=torch.tensor([5,6]),key=key[1,1:3].clone()))
        self.assertEqual(len(p.regions.entries),1);self.assertTrue(p.call_events[0]['non_target_exact'])
        self.assertTrue(torch.equal(storage[72:],before[72:]));self.assertEqual(p.peak_bytes,24)
        for name in p.regions.entries:p.regions.consumed(name)
        notice['before_free']=True;p.before_free()
        self.assertEqual(leases.count(),0);self.assertTrue(torch.equal(storage,before))

    def test_whole_non_target_hash_detects_distant_slot_and_value_changes(self):
        k=torch.ones(3,4,2,3,dtype=torch.bfloat16)
        before=outside_digest(k,[(1,1,3)])
        k[1,1:3]*=2;self.assertEqual(before,outside_digest(k,[(1,1,3)]))
        k[2,3,1,2]=7;self.assertNotEqual(before,outside_digest(k,[(1,1,3)]))

    def test_unknown_mode_refused_before_provider(self):
        with self.assertRaisesRegex(RuntimeError,'ROW14_UNKNOWN_MODE'):Row14Provider(None,None,None,mechanism='external.row14_bad',region_kind='persistent_kv')

    def test_identity_rotary_control_does_not_modify_actual_input(self):
        from kv_pre_rope import identity_cos_sin
        actual=torch.randn(3,7,64);before=actual.clone();identity=identity_cos_sin(actual,64)
        self.assertTrue(torch.equal(actual,before));self.assertTrue(torch.equal(identity[...,:32],torch.ones(3,7,32)))
        self.assertEqual(int(torch.count_nonzero(identity[...,32:])),0)
        with self.assertRaisesRegex(RuntimeError,'UNPROVEN'):identity_cos_sin(actual,32)
if __name__=='__main__':unittest.main()
