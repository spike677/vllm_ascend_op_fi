"""Actual wrong-destination values; measurement cannot change writers or restore."""
import inspect
import unittest
import torch
from fault_injection.b3.effect_changes import EffectChanges
from fault_injection.b3.kv_misdirect import call
from test_kv_misdirect import KVWrongDestinationTests

class MisdirectEffectTests(unittest.TestCase):
    def run_case(self, relation, count, measured):
        r,impl,writer=KVWrongDestinationTests().make(relation)
        if measured:r.effect_changes=EffectChanges()
        r.sequence=3;r.request_ids=['a'];calls=[];sentinel=object()
        def original(key,value,slot_mapping):
            calls.append(1);writer(key,value,slot_mapping);return sentinel
        notice=dict(request_id='a',request_generation='g',allocation_block_size=2,group_id=0,
            pages=[[0,i] for i in range(3)],token_start=0,token_count=count)
        key=torch.arange(count*2).reshape(count,1,2).to(torch.bfloat16)+100;value=key+200
        slots=torch.arange(count);args=inspect.signature(original).bind(key,value,slots)
        returned=call(r,'s',impl,notice,list(range(count)),torch.tensor(True),args,original)
        self.assertIs(returned,sentinel);self.assertEqual(len(calls),1)
        altered=(impl.key_cache.clone(),impl.value_cache.clone())
        rows=r.effect_changes.report('s') if measured else []
        if measured and count>1:
            self.assertEqual({x['component'] for x in rows},{'key_wrong_destination','value_wrong_destination'})
            for x in rows:
                self.assertEqual(x['changed_elements'],4);self.assertEqual(x['calls'],1)
                self.assertEqual(x['sample_request_ids'],['a']);self.assertEqual(x['sample_frame'],3)
                self.assertEqual(x['comparison'],'SAME_ACTUAL_VALUES_BEFORE_AFTER')
        else:self.assertEqual(rows,[])
        # Read the changed cache, then use the existing ledger's recovery path.
        self.assertTrue(torch.equal(impl.key_cache.view(-1,1,2)[0],key[-1]))
        for site in ('s','s/value'):r.kv_ledger.consumed(site,'a')
        proofs=r.kv_ledger.release(notice)
        self.assertEqual(r.kv_ledger.bytes,0)
        self.assertTrue(torch.equal(impl.key_cache.view(-1,1,2)[:count],key))
        self.assertTrue(torch.equal(impl.value_cache.view(-1,1,2)[:count],value))
        for proof in proofs:self.assertEqual(proof['before_sha256'],proof['restored_sha256'])
        return altered,r.counts.clone(),(impl.key_cache.clone(),impl.value_cache.clone())

    def test_both_relations_measure_real_changes_without_changing_execution(self):
        for relation,count in [('in_block',2),('cross_block',5)]:
            plain=self.run_case(relation,count,False);measured=self.run_case(relation,count,True)
            for a,b in zip((*plain[0],plain[1],*plain[2]),(*measured[0],measured[1],*measured[2])):
                self.assertTrue(torch.equal(a,b))

    def test_no_destination_does_not_report_a_change(self):
        self.run_case('cross_block',1,True)

    def test_failed_original_has_no_injection_or_measurement(self):
        r,impl,_=KVWrongDestinationTests().make('in_block');r.effect_changes=EffectChanges()
        r.sequence=1;r.request_ids=['a'];before=impl.key_cache.clone();calls=[]
        def original(key,value,slot_mapping):
            calls.append(1);raise RuntimeError('original failed')
        notice=dict(request_id='a',request_generation='g',allocation_block_size=2,group_id=0,
            pages=[[0,0]],token_start=0,token_count=2)
        key=torch.ones(2,1,2,dtype=torch.bfloat16)
        with self.assertRaisesRegex(RuntimeError,'original failed'):
            call(r,'s',impl,notice,[0,1],torch.tensor(True),inspect.signature(original).bind(key,key,torch.arange(2)),original)
        self.assertEqual(calls,[1]);self.assertEqual(r.effect_changes.report('s'),[])
        self.assertEqual(r.kv_ledger.bytes,0);self.assertTrue(torch.equal(impl.key_cache,before))
