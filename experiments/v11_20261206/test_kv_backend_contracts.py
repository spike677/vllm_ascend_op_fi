import unittest
from unittest.mock import patch
from types import SimpleNamespace as NS
import torch
import test_kv_backend_observer as fixtures
from test_kv_slot_contract import notice
from fault_injection.b3.kv_backend_contracts import KVBackendContracts,NAME
from fault_injection.b3.environment import fingerprint


class Backend(fixtures.Backend):
    num_heads=2;num_kv_heads=2;head_size=8;scale=.25
    def reshape_and_cache(self,query,key,value,kv_cache,attn_metadata,output):
        return super().writer(query,key,value,kv_cache,attn_metadata,output)
    def forward_impl(self,query,key,value,kv_cache,attn_metadata,output):
        return super().reader(query,key,value,kv_cache,attn_metadata,output)
    def forward(self,*args):
        self.reshape_and_cache(*args)
        return self.forward_impl(*args)


class Module(torch.nn.Module):
    def __init__(self):super().__init__();self.impl=Backend()
    def forward(self,*args):return self.impl.forward(*args)


class Table:
    physical_block_size=4;logical_block_size=4;blocks_per_phys_block=1
    block_size=4;use_hybrid_blocks=False;dcp_world_size=1;dcp_rank=0
    def _convert_physical_to_logical_blocks(self,blocks):return blocks
    def compute_slot_mapping(self,*args):pass


class Tables:
    def __init__(self):self.block_tables=[NS(is_mamba_group=True),NS(is_mamba_group=True),Table()]
    def __getitem__(self,index):return self.block_tables[index]


class KVSurveyTests(unittest.TestCase):
    def test_actual_writer_reader_capture_does_not_grant_admission(self):
        m=Module();runner=NS(input_batch=NS(_req_ids=['actual'],req_id_to_index={'actual':0},block_table=Tables()))
        r=NS(owner=None,in_step=False,audit=lambda:{'recovery_required':False},model=m,runner=runner,
            rank=0,group=NS(members=(0,1)),boot_id='boot',modules={'layer.3':m},permanent_bindings=[],
            target_cache={NAME:[('layer.3',m)]},request_ids=['actual'],kv_notices={'actual':notice()},
            kv_release_monitor=NS(capturing=True,tickets={},engine_id='engine',sources={}))
        c=KVBackendContracts(r);r.kv_backend_contracts=c
        with patch('fault_injection.b3.attention_contracts.current'),patch('fault_injection.b3.attention_contracts.validate'):
            self.assertFalse(c.begin('baseline')['binding_granted'])
        key=torch.arange(48,dtype=torch.bfloat16).reshape(3,2,8)
        metadata=NS(num_actual_tokens=3,slot_mapping=torch.tensor([39,16,17]),block_tables=torch.tensor([[9,4]]),seq_lens=torch.tensor([6]))
        with c.scope(NS(num_scheduled_tokens={'actual':3})):
            result=m(key,key,key+2,(m.impl.key_cache,m.impl.value_cache),metadata,torch.zeros_like(key))
        self.assertTrue(torch.equal(result,key.sum(dim=-1)))
        report=c.stop();self.assertTrue(report['complete']);self.assertFalse(report['binding_granted'])
        self.assertEqual(report['block_table_sources'][0]['group'],2)
        self.assertEqual(len(report['block_table_sources'][0]['functions']),2)
        self.assertEqual(report['sha256'],fingerprint({k:v for k,v in report.items() if k!='sha256'}))
        events=[e for p in report['pages'] for e in p['events']]
        self.assertEqual([e['boundary'] for e in events if e['kind']=='kv_backend_end'],['writer','reader'])
        self.assertIsNone(c.observer)
        # This evidence remains tied to the actual method object and source.
        original=runner.input_batch.block_table[2].compute_slot_mapping
        runner.input_batch.block_table[2].compute_slot_mapping=lambda *args:None
        with self.assertRaisesRegex(ValueError,'CALLABLE_CHANGED'):c.check_current(bound=False)
        del runner.input_batch.block_table[2].compute_slot_mapping

    def test_owner_missing_release_or_live_ticket_refuses_before_observation(self):
        for owner,monitor,phase in [('owner',None,'baseline'),(None,None,'baseline'),
            (None,NS(capturing=False,tickets={}), 'baseline'),(None,NS(capturing=True,tickets={'r':{}}),'baseline'),(None,None,'fault')]:
            c=KVBackendContracts(NS(owner=owner,kv_release_monitor=monitor))
            with self.assertRaises(ValueError):c.begin(phase)
            self.assertIsNone(c.observer)


if __name__=='__main__':unittest.main()
