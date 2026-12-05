import types
import unittest
import torch
from fault_injection.b3.communication import reduce
from fault_injection.b3.group import Group


class CommunicationTests(unittest.TestCase):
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
