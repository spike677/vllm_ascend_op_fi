import unittest,torch
from types import SimpleNamespace as NS
from kv_misdirect_provider import Row40Provider,choose_destination
from fault_injection.engines.region_lease import RegionLeases
from demoncat.runtime.vllm_ascend.worker_extension.persistent_kv_regions import RequestKVRegions

class DestinationTests(unittest.TestCase):
    def test_exact_both_caches_old_source_real_destination_and_restore(self):
        for mode in ['in_block_offset','cross_block']:
            with self.subTest(mode=mode):
                storage=torch.arange(96,dtype=torch.float32).to(torch.bfloat16);k=storage[:48].reshape(3,4,2,2);v=storage[48:].reshape(3,4,2,2)
                p=object.__new__(Row40Provider);p.mode=mode;p.current_request='req';p.sequence=0;p.peak_bytes=0;p.call_events=[];p.readers=[];p.inside=0;p.slot_by_name={};p.histories={};p.pending={};p.pre_observer=None
                p.sites=[('layer',None)];notice=dict(request_id='req',request_generation=1,pages=[[0,0],[0,1]],full_attention_layers=['layer'],allocation_block_sizes={'0':4},before_free=False)
                p.worker=NS(_v2_kv_notice=notice);p.runner=NS(input_batch=NS(block_table=NS(block_tables=[NS(physical_block_size=4,block_size=4,blocks_per_phys_block=1,dcp_world_size=1)])))
                leases=RegionLeases('owner',1,stream=lambda:0,complete=lambda s:None);p.regions=RequestKVRegions(leases,owner_observation=p.owner_observation,maximum_bytes=4096)
                impl=NS(key_cache=k,value_cache=v);clean=storage.clone()
                for slots in [list(range(7)),[7]]:
                    keys=torch.full((len(slots),2,2),-7.,dtype=torch.bfloat16);values=keys+3
                    args=dict(key=keys,value=values,slot_mapping=torch.tensor(slots));p.before_writer('layer',impl,args)
                    oldk=p.pending['layer']['old_key'].clone();oldv=p.pending['layer']['old_value'].clone()
                    k.reshape(-1,2,2)[slots]=keys;v.reshape(-1,2,2)[slots]=values
                    clean[:48].reshape(-1,2,2)[slots]=keys;clean[48:].reshape(-1,2,2)[slots]=values
                    p.after_writer('layer',impl,args);event=p.call_events[-1];s=event['source_slot'];d=event['destination_slot']
                    self.assertTrue(torch.equal(k.reshape(-1,2,2)[s:s+1],oldk));self.assertTrue(torch.equal(v.reshape(-1,2,2)[s:s+1],oldv))
                    self.assertTrue(torch.equal(k.reshape(-1,2,2)[d:d+1],keys[-1:]));self.assertTrue(torch.equal(v.reshape(-1,2,2)[d:d+1],values[-1:]))
                    for name in p.regions.entries:p.regions.consumed(name)
                notice['before_free']=True;p.before_free();self.assertEqual(leases.count(),0);self.assertTrue(torch.equal(storage,clean))

    def test_destination_is_earlier_in_request_not_arbitrary_physical_neighbor(self):
        history=[20,21,22,8,9]
        self.assertEqual(choose_destination(history,9,set(),4,'cross_block'),20)
        self.assertEqual(choose_destination(history,9,set(),4,'in_block_offset'),8)
        with self.assertRaisesRegex(RuntimeError,'NO_PREVIOUS'):choose_destination(history,9,{8},4,'in_block_offset')
        with self.assertRaisesRegex(RuntimeError,'UNKNOWN_MODE'):choose_destination(history,9,set(),4,'cross_request')

    def test_no_prior_owned_destination_leaves_real_writer_untouched(self):
        p=object.__new__(Row40Provider);p.mode='cross_block';p.current_request='req';p.sequence=0;p.call_events=[];p.histories={};p.pending={}
        p.regions=NS(entries={});p.slots=lambda args:args['slot_mapping'].tolist();p.owned=lambda k:({0},1)
        k=torch.zeros((2,4,2,2),dtype=torch.bfloat16);v=k.clone();impl=NS(key_cache=k,value_cache=v)
        args=dict(key=torch.ones((1,2,2),dtype=torch.bfloat16),value=torch.full((1,2,2),2.,dtype=torch.bfloat16),slot_mapping=torch.tensor([0]))
        p.before_writer('layer',impl,args)
        self.assertEqual(p.pending['layer']['inapplicable'],'ROW40_NO_PREVIOUS_OWNED_UNLEASED_SLOT')
        k[0,0]=args['key'][0];v[0,0]=args['value'][0];expected_k=k.clone();expected_v=v.clone()
        p.after_writer('layer',impl,args)
        self.assertTrue(torch.equal(k,expected_k));self.assertTrue(torch.equal(v,expected_v));self.assertFalse(p.pending);self.assertFalse(p.regions.entries)
        event=p.call_events[0];self.assertEqual(event['observed'],1)
        self.assertTrue(all(event[key]==0 for key in ['eligible','attempted','applied','changed','consumed','restored','failed']))

if __name__=='__main__':unittest.main()
