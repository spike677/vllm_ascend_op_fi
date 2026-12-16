"""Post-write V or joint-KV damage at a verified new decode slot."""
from dataclasses import replace
import unittest
from unittest.mock import patch
import torch
from fault_injection.b3.service_alias import equal_bits
from fault_injection.b3.service_tail import Target, TailLease


class TestTail(unittest.TestCase):
    def setUp(self):
        self.k=torch.full((4,128,3,64),-3,dtype=torch.bfloat16)
        self.v=torch.arange(4*128*3*64,dtype=torch.float32).reshape(4,128,3,64).remainder(227).bfloat16()+1
        self.v[2,5,0,1]=-0.
        self.t=Target(2,5,133,4,self.v[2,5].clone(),self.k[2,5].clone())
        self.other=Target(3,127,127,6,self.v[3,127].clone(),self.k[3,127].clone())
        self.old=self.v.clone()

    def lease(self,*targets):
        return TailLease(self.v,targets,32,key_pool=self.k,measure=True)

    def test_each_head_two_current_rows_and_only_tail(self):
        expected=self.v.clone()
        expected[2,5,:,-32:]=0
        expected[3,127,:,-32:]=0
        k=self.k.clone()
        observed=[]
        lease=self.lease(self.t,self.other)
        def read():
            observed.append(self.v.clone())
            self.assertTrue(equal_bits(k,self.k))
            return 42
        self.assertEqual(lease.call(read),42)
        self.assertEqual(len(observed),1)
        self.assertTrue(equal_bits(observed[0],expected))
        self.assertTrue(equal_bits(self.v,self.old))
        self.assertEqual(lease.changed,192)
        self.assertEqual([s['query'] for s in lease.entries],[4,6])
        for s in lease.entries:
            self.assertEqual(s['published'],s['before'])
            self.assertEqual(s['restored'],s['before'])
            self.assertEqual(s['key'],s['key_after'])
            self.assertNotEqual(s['before'],s['during'])
            self.assertEqual(s['original_prefix'],s['preserved'])
            self.assertEqual(s['changed'],96)
        self.assertFalse(lease.outstanding)
        with self.assertRaisesRegex(ValueError,'TAIL_REPLAY'):
            lease.call(read)
        self.assertEqual(len(observed),1)

    def test_invalid_or_ambiguous_slot_never_partially_writes(self):
        t=self.t
        for second in (t,replace(t,query=3),replace(self.other,query=4)):
            with self.assertRaisesRegex(ValueError,'TAIL_ADDRESS'):
                self.lease(t,second)
        for other in (replace(t,page=0),
                      replace(t,page=-1),replace(t,page=4),replace(t,position=132),
                      replace(t,offset=-1),replace(t,offset=128),replace(t,query=True)):
            with self.assertRaisesRegex(ValueError,'TAIL_ADDRESS'):
                self.lease(self.other,other)
            self.assertTrue(equal_bits(self.v,self.old))

    def test_reject_stale_or_aliased_publication(self):
        for target in (replace(self.t,published=self.t.published+1),
                       replace(self.t,key=self.t.key+1),
                       replace(self.t,key=self.k[2,5]),
                       replace(self.t,published=self.v[2,5])):
            with self.assertRaisesRegex(ValueError,'PUBLICATION'):
                self.lease(target)
        self.v[2,5,0,0]=float('nan')
        with self.assertRaisesRegex(ValueError,'PUBLICATION'):
            self.lease(replace(self.t,published=self.v[2,5].clone()))

    def test_reader_failure_restores_once(self):
        lease=self.lease(self.t,self.other)
        def bad():
            self.assertFalse(equal_bits(self.v,self.old))
            raise RuntimeError('consumer')
        with self.assertRaisesRegex(RuntimeError,'consumer'):
            lease.call(bad)
        self.assertFalse(lease.outstanding)
        self.assertTrue(equal_bits(self.v,self.old))

    def test_drift_between_acquisition_and_reader(self):
        lease=self.lease(self.t,self.other)
        self.v[3,127,0,0]=0
        with self.assertRaisesRegex(ValueError,'TAIL_VALUE_DRIFT'):
            lease.call(lambda:self.fail('reader cannot run'))
        self.assertFalse(lease.outstanding)
        self.assertTrue(equal_bits(self.v[2,5],self.old[2,5]))

    def test_unknown_completion_prevents_reuse(self):
        lease=self.lease(self.t)
        with patch('fault_injection.b3.service_tail.barrier',side_effect=RuntimeError('device')):
            with self.assertRaisesRegex(RuntimeError,'device'):
                lease.call(lambda:None)
        self.assertTrue(lease.outstanding)
        with self.assertRaisesRegex(ValueError,'TAIL_REPLAY'):
            lease.call(lambda:None)

    def test_all_tail_zeros_skip_without_sign_change(self):
        self.v[2,5,:,-32:]=-0.
        normal=self.v.clone()
        lease=self.lease(replace(self.t,published=self.v[2,5].clone()))
        self.assertTrue(lease.call(lambda:equal_bits(self.v,normal)))
        self.assertEqual((lease.changed,lease.entries),(0,[]))

    def test_joint_kv_changes_values_even_with_identical_scores(self):
        pool=torch.ones(2,128,1,512,dtype=torch.bfloat16)
        pool[1,1,0,0]=2
        old=pool.clone()
        q=torch.zeros(512)
        q[0]=1
        rows=pool[1,:2,0]
        scores=old[1,:2,0].float()@q
        normal=scores.softmax(0)@rows.float()
        lease=TailLease(pool,[Target(1,1,1,0,rows[1:2].clone())],32,measure=True)
        def actual():
            work=rows.float()
            logits=work@q
            self.assertTrue(torch.equal(scores,logits))
            self.assertTrue(torch.equal(normal,logits.softmax(0)@old[1,:2,0].float()))
            return logits.softmax(0)@work
        result=lease.call(actual)
        self.assertTrue(torch.equal(result[:-32],normal[:-32]))
        self.assertFalse(torch.equal(result[-32:],normal[-32:]))
        self.assertTrue(equal_bits(pool,old))
        self.assertIsNone(lease.entries[0]['key'])
