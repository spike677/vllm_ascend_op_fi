import unittest
import torch
from fault_injection.engines.reverse_splitk import reverse_splitk


class Reverse(unittest.TestCase):
    def test_exact_partition_tail_coverage_and_independent_order(self):
        torch.manual_seed(19)
        x=torch.randn(3,19,dtype=torch.bfloat16);w=torch.randn(19,2,dtype=torch.bfloat16)
        a,b=x.clone(),w.clone();out,info=reverse_splitk(x,w)
        indices=[i for start,stop in info['bounds'] for i in range(start,stop)]
        self.assertEqual(indices,list(range(19)))
        parts=[x[:,:4]@w[:4],x[:,4:9]@w[4:9],x[:,9:14]@w[9:14],x[:,14:]@w[14:]]
        expected=((parts[3]+parts[2])+parts[1])+parts[0]
        self.assertTrue(torch.equal(out,expected));self.assertTrue(torch.equal(x,a));self.assertTrue(torch.equal(w,b))

    def test_order_can_change_result_without_changing_k_set(self):
        x=torch.ones(1,4,dtype=torch.bfloat16)
        w=torch.tensor([[256.],[-256.],[1.],[.5]],dtype=torch.bfloat16)
        reverse,_=reverse_splitk(x,w,splits=4)
        forward=((w[0]+w[1])+w[2])+w[3]
        self.assertNotEqual(reverse.item(),forward.item())

    def test_quantized_and_invalid_partitions_refused(self):
        x=torch.ones(1,4,dtype=torch.bfloat16);w=x.T
        for a,b,n in [(x.to(torch.int8),w,4),(x,w.to(torch.float32),4),(x,w,5),(x,w,True),(x,w,1)]:
            with self.assertRaises(ValueError):reverse_splitk(a,b,splits=n)


if __name__=='__main__':unittest.main()
