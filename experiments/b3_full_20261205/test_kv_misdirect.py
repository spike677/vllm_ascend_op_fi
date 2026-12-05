import inspect
import types
import unittest
import torch
from fault_injection.b3.storage import SlotLedger
from fault_injection.b3.kv_misdirect import call,select_destination
from fault_injection.b3.acceptance_trace import AcceptanceTrace
from fault_injection.b3 import kv_trace


class KVWrongDestinationTests(unittest.TestCase):
    def trace(self,r):
        r.acceptance_trace=AcceptanceTrace(mode='acceptance',rank=0,owner='o',generation=1,recipe_sha256='a'*64)
        r.sequence=1;r.kv_trace_events={};r.failure=None

    def read(self,r):
        for site in ('s','s/value'):
            r.kv_ledger.consumed(site,'a');kv_trace.consumed(r,site,'a','ACTUAL_FIA')

    def test_acceptance_each_slot_and_legal_writer_replaces_without_stale_writeback(self):
        r,impl,writer=self.make('in_block');self.trace(r)
        notice=dict(request_id='a',request_generation='g',allocation_block_size=2,group_id=0,
                    pages=[[0,0]],token_start=0,token_count=2)
        key=torch.ones((2,1,2),dtype=torch.bfloat16)*100
        call(r,'s',impl,notice,[0,1],torch.tensor(True),inspect.signature(writer).bind(key,key,torch.tensor([0,1])),writer)
        self.read(r)
        fresh=key[:1]*9;second=dict(notice,token_count=1)
        call(r,'s',impl,second,[0],torch.tensor(True),inspect.signature(writer).bind(fresh,fresh,torch.tensor([0])),writer)
        r.kv_ledger.release(notice);kv_trace.restored(r,'a')
        self.assertTrue(r.acceptance_trace.summary()['complete']);self.assertFalse(r.misdirect_trace_events)
        self.assertTrue(torch.equal(impl.key_cache.view(-1,1,2)[0],fresh[0]))
        self.assertTrue(torch.equal(impl.key_cache.view(-1,1,2)[1],key[1]))
        rows=[e for e in r.acceptance_trace.events if e['counts']['eligible']]
        self.assertEqual(len(rows),4)
        for event in rows:
            if event['slot']==0:
                self.assertEqual(event['recovery']['boundary'],'ACTUAL_LEGAL_WRITER_REPLACES_OLD_LEASE')
                self.assertFalse(event['recovery']['old_snapshot_written_back'])
            else:self.assertEqual(event['recovery']['boundary'],'STANDARD_SLOT_LEDGER_BEFORE_FREE')

    def test_acceptance_cross_block_byte_restore_and_trace_budget_refusal_before_fault_write(self):
        for refuse in (False,True):
            r,impl,writer=self.make('cross_block');self.trace(r)
            if refuse:r.acceptance_trace.capacity=1
            notice=dict(request_id='a',request_generation='g',allocation_block_size=2,group_id=0,
                pages=[[0,i] for i in range(3)],token_start=0,token_count=5)
            key=torch.arange(10).reshape(5,1,2).to(torch.bfloat16)+100
            call(r,'s',impl,notice,list(range(5)),torch.tensor(True),
                 inspect.signature(writer).bind(key,key,torch.arange(5)),writer)
            if not refuse:
                self.read(r);r.kv_ledger.release(notice);kv_trace.restored(r,'a')
            self.assertTrue(torch.equal(impl.key_cache.view(-1,1,2)[:5],key))
            self.assertEqual(r.acceptance_trace.summary()['complete'],not refuse)
            self.assertFalse(r.kv_ledger.entries)

    def test_skip_trace_full_still_returns_completed_writer_value(self):
        r,impl,writer=self.make('cross_block');self.trace(r);r.acceptance_trace.capacity=1
        notice=dict(request_id='a',request_generation='g',allocation_block_size=2,group_id=0,
            pages=[[0,0]],token_start=0,token_count=1)
        key=torch.ones((1,1,2),dtype=torch.bfloat16)*100
        call(r,'s',impl,notice,[0],torch.tensor(True),inspect.signature(writer).bind(key,key,torch.tensor([0])),writer)
        self.assertTrue(torch.equal(impl.key_cache.view(-1,1,2)[0],key[0]))
        self.assertFalse(r.kv_ledger.entries);self.assertFalse(r.acceptance_trace.summary()['complete'])
        self.assertIn('CAPACITY',r.failure)

    def make(self,relation):
        impl=types.SimpleNamespace(key_cache=torch.arange(24).reshape(6,2,1,2).to(torch.bfloat16),
                                   value_cache=torch.arange(24,48).reshape(6,2,1,2).to(torch.bfloat16))
        r=types.SimpleNamespace(indices={'s':0},recipe={'block_relation':relation},kv_ledger=SlotLedger(1024),
            counts=torch.zeros(1,3,dtype=torch.int64),call_ordinals=[0])
        def writer(key,value,slot_mapping):
            impl.key_cache.view(-1,1,2).index_copy_(0,slot_mapping,key)
            impl.value_cache.view(-1,1,2).index_copy_(0,slot_mapping,value)
        return r,impl,writer

    def test_in_block_and_cross_block_source_old_destination_new_then_restore(self):
        for relation,count in (('in_block',2),('cross_block',5)):
            r,impl,writer=self.make(relation)
            notice=dict(request_id='a',request_generation='g',allocation_block_size=2,group_id=0,
                pages=[[0,i] for i in range(3)],token_start=0,token_count=count)
            slots=list(range(count));old=impl.key_cache.clone().view(-1,1,2)[count-1].clone()
            key=torch.arange(count*2).reshape(count,1,2).to(torch.bfloat16)+100;value=key+100
            binding=inspect.signature(writer).bind(key,value,torch.tensor(slots))
            call(r,'s',impl,notice,slots,torch.tensor(True),binding,writer)
            self.assertTrue(torch.equal(impl.key_cache.view(-1,1,2)[0],key[-1]))
            self.assertTrue(torch.equal(impl.key_cache.view(-1,1,2)[count-1],old))
            r.kv_ledger.consumed('s','a');r.kv_ledger.consumed('s/value','a')
            r.kv_ledger.release(notice)
            self.assertTrue(torch.equal(impl.key_cache.view(-1,1,2)[:count],key))
            self.assertTrue(torch.equal(impl.value_cache.view(-1,1,2)[:count],value))
            self.assertEqual(r.kv_ledger.bytes,0)

    def test_later_legal_writer_wins_over_old_backup(self):
        r,impl,writer=self.make('in_block')
        notice=dict(request_id='a',request_generation='g',allocation_block_size=2,group_id=0,
                    pages=[[0,0]],token_start=0,token_count=2)
        key=torch.ones((2,1,2),dtype=torch.bfloat16)*100
        call(r,'s',impl,notice,[0,1],torch.tensor(True),inspect.signature(writer).bind(key,key,torch.tensor([0,1])),writer)
        for site in ('s','s/value'):
            r.kv_ledger.consumed(site,'a')
            r.kv_ledger.supersede_by_legal_writer(site,notice,[0])
        fresh=torch.ones((1,1,2),dtype=torch.bfloat16)*900
        writer(fresh,fresh,torch.tensor([0]))
        r.kv_ledger.release(notice)
        self.assertTrue(torch.equal(impl.key_cache.view(-1,1,2)[0],fresh[0]))
        self.assertTrue(torch.equal(impl.key_cache.view(-1,1,2)[1],key[1]))

    def test_no_legal_destination_skips_and_budget_precedes_writer(self):
        r,impl,writer=self.make('cross_block')
        notice=dict(request_id='a',request_generation='g',allocation_block_size=2,group_id=0,
                    pages=[[0,0]],token_start=0,token_count=1)
        self.assertIsNone(select_destination(notice,0,set(),2,'cross_block'))
        r.recipe['block_relation']='in_block';notice['token_count']=2;r.kv_ledger.budget=1
        before=impl.key_cache.clone();key=torch.ones((2,1,2),dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError,'BUDGET'):
            call(r,'s',impl,notice,[0,1],torch.tensor(True),inspect.signature(writer).bind(key,key,torch.tensor([0,1])),writer)
        self.assertTrue(torch.equal(before,impl.key_cache))
