import inspect
import types
import unittest
from unittest import mock
import numpy as np
import torch
from fault_injection.b3.kv_batch_writer import call, token_rows
from fault_injection.b3.storage import SlotLedger
from fault_injection.b3.kv_slot_access import write
from fault_injection.b3.primitives import key_quant
from test_kv_request_rows import fixture

class Tests(unittest.TestCase):
    def build(self):
        rows,notices,cache,slots=fixture()
        key=torch.tensor([[[1.,-3.]],[[2.,-4.]],[[5.,-8.]],[[77.,88.]]],dtype=torch.bfloat16)
        value=key.clone()
        metadata=types.SimpleNamespace(slot_mapping=slots,num_actual_tokens=3,actual_seq_lengths_q=[2,3])
        batch=types.SimpleNamespace(_req_ids=['later','first'],req_id_to_index={'later':0,'first':1})
        r=types.SimpleNamespace(runner=types.SimpleNamespace(input_batch=batch,
                query_start_loc=types.SimpleNamespace(np=np.array([0,2,3,99],dtype=np.int32))),
            request_ids=['first','later'],kv_notices=notices,targets=['a'],
            recipe=dict(kind='kv',handler='key_quant',granularity='token',format='integer'),
            indices={'a':0},counts=torch.zeros((1,3),dtype=torch.int64),call_ordinals=[0],
            failure=None,pre_rope={},kv_ledger=SlotLedger(4096),kv_batch_frame_rows={},
            acceptance_trace=None,sequence=7,effect_changes=None)
        calls=[]
        def writer(key,value,attn_metadata):
            calls.append((key.clone(),value.clone()))
            write(cache,attn_metadata.slot_mapping,key[:3])
            return 'real-writer-result'
        return r,types.SimpleNamespace(key_cache=cache),inspect.signature(writer).bind(key,value,metadata),writer,calls

    def test_one_writer_actual_order_padding_and_independent_release(self):
        r,impl,binding,writer,calls=self.build();before=impl.key_cache.clone();original=binding.arguments['key'].clone()
        self.assertEqual(call(r,'a',impl,binding,writer,'do_kv_cache_update'),'real-writer-result')
        self.assertEqual(len(calls),1);self.assertIsNone(r.failure)
        expected,_=key_quant(original[:3],granularity='token',format='integer')
        self.assertTrue(torch.equal(calls[0][0][:3],expected))
        self.assertTrue(torch.equal(calls[0][0][3:],original[3:]))
        self.assertEqual(r.kv_batch_frame_rows['a'],(7,('later','first')))
        self.assertEqual(set(r.kv_ledger.entries),{('a','later'),('a','first')})
        with self.assertRaisesRegex(RuntimeError,'CONSUMER_MISSING'):r.kv_ledger.release(r.kv_notices['first'])
        for rid in ('first','later'):r.kv_ledger.consumed('a',rid)
        r.kv_ledger.release(r.kv_notices['first'])
        self.assertEqual(set(r.kv_ledger.entries),{('a','later')})
        r.kv_ledger.release(r.kv_notices['later'])
        self.assertTrue(torch.equal(before.view(torch.int16),impl.key_cache.view(torch.int16)))
        self.assertEqual(r.kv_ledger.bytes,0)

    def test_single_prefill_lease_joins_batch_decode_then_restores(self):
        from fault_injection.b3.runtime import Consumption
        from test_runtime_candidate import real_cache_read
        r,impl,binding,writer,calls=self.build();before=impl.key_cache.clone()
        # Real UUID generation persists from an earlier singleton prefill.
        notice=dict(r.kv_notices['first'],token_start=0)
        r.kv_ledger.capture('a',impl.key_cache,[0],notice,torch.tensor(True))
        write(impl.key_cache,torch.tensor([0]),torch.zeros((1,1,2),dtype=torch.bfloat16))
        call(r,'a',impl,binding,writer,'do_kv_cache_update')
        self.assertIsNone(r.failure);self.assertEqual(len(calls),1)
        r.owner='owner';r.pending={};r.weight_pointers={};r.consumer_operations=[]
        r.kv_pointers={(impl.key_cache.data_ptr(),impl.key_cache.numel()):(0,'a')}
        with Consumption(r):real_cache_read(impl.key_cache,impl.key_cache.clone())
        for rid in ('first','later'):r.kv_ledger.release(r.kv_notices[rid])
        self.assertEqual(len(r.kv_ledger.proofs),3)
        self.assertEqual(r.kv_ledger.entries,{})
        self.assertEqual(r.kv_ledger.bytes,0)
        self.assertTrue(torch.equal(before.view(torch.int16),impl.key_cache.view(torch.int16)))

    def test_prewrite_refusals_call_original_once_and_create_no_lease(self):
        for reason in ('mapping','count','budget','rows','metadata','generation','unsupported'):
            r,impl,binding,writer,calls=self.build();original=binding.arguments['key'].clone()
            if reason=='mapping':binding.arguments['attn_metadata'].slot_mapping[0]=18
            if reason=='count':r.kv_notices['first']['token_count']=2
            if reason=='budget':r.kv_ledger.budget=1
            if reason=='rows':r.runner.input_batch.req_id_to_index={'first':0,'later':1}
            if reason=='metadata':binding.arguments['attn_metadata'].actual_seq_lengths_q=[1,3]
            if reason=='generation':r.kv_notices['first']['request_generation']=True
            if reason=='unsupported':r.recipe['handler']='misdirect'
            with self.subTest(reason=reason):
                call(r,'a',impl,binding,writer,'do_kv_cache_update')
                self.assertEqual(len(calls),1);self.assertIsNotNone(r.failure)
                self.assertTrue(torch.equal(calls[0][0],original))
                self.assertEqual(r.kv_ledger.entries,{})
                self.assertEqual(int(r.counts[0,0]),0)

    def test_failed_real_writer_is_not_replayed_or_hidden(self):
        r,impl,binding,writer,calls=self.build()
        def fail(*args,**kwargs):
            writer(*args,**kwargs)
            raise RuntimeError('real-writer-failed')
        with self.assertRaisesRegex(RuntimeError,'real-writer-failed'):call(r,'a',impl,binding,fail,'do_kv_cache_update')
        self.assertEqual(len(calls),1);self.assertEqual(len(r.kv_ledger.entries),2)

    def test_real_reader_counts_only_current_prepared_request_ledger(self):
        from fault_injection.b3.runtime import Consumption
        from test_runtime_candidate import real_cache_read
        for stale in (False,True):
            r,impl,binding,writer,calls=self.build()
            call(r,'a',impl,binding,writer,'do_kv_cache_update')
            r.owner='owner';r.pending={};r.weight_pointers={};r.consumer_operations=[]
            r.kv_pointers={(impl.key_cache.data_ptr(),impl.key_cache.numel()):(0,'a')}
            if stale:r.sequence+=1
            with Consumption(r):real_cache_read(impl.key_cache,impl.key_cache.clone())
            for entry in r.kv_ledger.entries.values():
                self.assertEqual(int(entry['read_count']),0 if stale else 1)

    def test_fia_padding_is_not_a_request_or_slot_lease(self):
        r,impl,binding,writer,calls=self.build()
        binding.arguments['attn_metadata'].actual_seq_lengths_q=[2,3,4]
        original=binding.arguments['key'].clone()
        call(r,'a',impl,binding,writer,'do_kv_cache_update')
        self.assertIsNone(r.failure)
        self.assertEqual(set(r.kv_ledger.entries),{('a','later'),('a','first')})
        self.assertTrue(torch.equal(calls[0][0][3:],original[3:]))
        for lengths in ([2,2,4],[2,3,3],[2,3,5],[2,3,True]):
            r,impl,binding,writer,calls=self.build()
            binding.arguments['attn_metadata'].actual_seq_lengths_q=lengths
            call(r,'a',impl,binding,writer,'do_kv_cache_update')
            self.assertIsNotNone(r.failure)
            self.assertEqual(r.kv_ledger.entries,{})
            self.assertEqual(len(calls),1)

    def test_prepared_v2_rows_require_same_total_and_request_set(self):
        r,impl,binding,writer,calls=self.build();rows=fixture()[0]
        with mock.patch('fault_injection.b3.contract_observer.request_rows',return_value=rows):
            self.assertEqual(token_rows(r,None,3),rows)
            with self.assertRaisesRegex(ValueError,'TOKEN_COUNT'):token_rows(r,None,4)
            r.request_ids=['other']
            with self.assertRaisesRegex(ValueError,'REQUEST_SET'):token_rows(r,None,3)

if __name__=='__main__':unittest.main()
