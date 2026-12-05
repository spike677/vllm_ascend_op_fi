import types
import unittest
import torch
from fault_injection.b3.communication import reduce
from fault_injection.b3.group import Group
from fault_injection.b3.acceptance_trace import AcceptanceTrace
from unittest import mock


class CommunicationTests(unittest.TestCase):
    def test_acceptance_four_rank_identity_and_reference_refusal_still_calls_collective_once(self):
        for rank in range(4):
            r=self.make();r.group=Group((0,1,2,3),rank);r.rank=rank;r.sequence=1;r.request_ids=['r'];r.failure=None
            r.acceptance_trace=AcceptanceTrace(mode='acceptance',rank=rank,owner='one',generation=1,recipe_sha256='a'*64)
            x=torch.tensor([1.,2.,4.],dtype=torch.bfloat16);before=x.clone();calls=[]
            def actual(value):calls.append(value.clone());value.mul_(4);return value
            reduce(r,x,actual)
            self.assertEqual(len(calls),1);self.assertTrue(torch.equal(x,before))
            self.assertTrue(r.acceptance_trace.summary()['complete'])
            self.assertEqual(r.acceptance_trace.events[0]['collective']['members'],[0,1,2,3])
        from fault_injection.b3 import quant_trace
        with mock.patch.object(quant_trace,'prepare',side_effect=ValueError('TEST_REFERENCE_REFUSED')):
            calls.clear();result=reduce(r,x,actual)
        self.assertEqual(len(calls),1);self.assertTrue(torch.equal(result,x*4));self.assertTrue(torch.equal(x,before))
        self.assertEqual(r.failure,'TEST_REFERENCE_REFUSED')
    def make(self):
        r=types.SimpleNamespace(group=Group((2,5),0),rank=2,owner='one',recipe_sha256='a'*64,
            recipe={'route':'entry'},collective_sequence=0,counts=torch.zeros(1,3,dtype=torch.int64))
        r.exchange=lambda row:[dict(row,rank=member) for member in r.group.members]
        return r

    def test_full_private_buffer_real_collective_and_original_unchanged(self):
        r=self.make();x=torch.tensor([[-4.,-2.,-1.,0.,1.,2.,4.]],dtype=torch.bfloat16);before=x.clone();seen=[]
        def actual(value):
            seen.append(value.clone());value.mul_(2);return value
        output=reduce(r,x,actual)
        expected=torch.tensor([[-4.,0.,0.,0.,0.,0.,4.]],dtype=torch.bfloat16)
        self.assertTrue(torch.equal(seen[0],expected));self.assertTrue(torch.equal(output,expected*2))
        self.assertTrue(torch.equal(x,before));self.assertEqual(r.counts.tolist(),[[1,1,0]])

    def test_missing_rank_or_different_shape_rejects_before_real_collective(self):
        r=self.make();x=torch.ones(4,dtype=torch.bfloat16);calls=[]
        r.exchange=lambda row:[row]
        with self.assertRaisesRegex(ValueError,'RANK_REPLY'):reduce(r,x,lambda value:calls.append(value))
        self.assertEqual(calls,[])
        r.exchange=lambda row:[row,dict(row,rank=5,shape=[8])]
        with self.assertRaisesRegex(ValueError,'DIVERGED'):reduce(r,x,lambda value:calls.append(value))
        self.assertEqual(calls,[])
