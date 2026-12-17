"""Independent non-first-query references for the existing attention engine."""
import math
from unittest import TestCase

import torch

from fault_injection.engines.attention import recompute_attention_row


class AttentionMass(TestCase):
    def evaluate(self, *, dtype=torch.float32, sink=True, repeat=True):
        q=torch.ones((1,1),dtype=dtype)
        k=torch.tensor([0,1,2,-1],dtype=dtype).view(4,1,1)
        v=torch.tensor([1,2,3,4],dtype=dtype).view(4,1,1)
        result=recompute_attention_row(q,k,v,scale=1.,block_size=2,
                sinks=torch.ones(1) if sink else None,replay_blocks=(0,) if repeat else ())
        return result.item()

    @staticmethod
    def reference(sink=True):
        # One global maximum, reached only in the second block.
        w=[math.exp(x-2) for x in (0,1,2,-1)]
        n=sum(t*i for i,t in enumerate(w,1))
        s=math.exp(-1) if sink else 0.
        return n,sum(w)+s,sum(w[:2]),s

    def test_keys_only_with_sink(self):
        n,d,g,s=self.reference()
        self.assertAlmostEqual(self.evaluate(repeat=False),n/d,places=6)
        seen=self.evaluate()
        self.assertAlmostEqual(seen,n/(d+g),places=6)
        self.assertAlmostEqual(seen*(d+g),n,places=5)
        self.assertNotAlmostEqual(seen,n/(d+g+s),places=4)
        self.assertNotAlmostEqual(seen,n/(2*d),places=4)

    def test_later_maximum_rescales_the_replayed_mass(self):
        # Three blocks, including a short tail. Both later maxima displace the first.
        scores=(-4.,-3.,1.,-2.,3.)
        vals=(2.,-7.,4.,6.,1.)
        q=torch.ones(1,1)
        k=torch.tensor(scores).reshape(-1,1,1)
        v=torch.tensor(vals).reshape(-1,1,1)
        w=[math.exp(k-3.) for k in scores]
        sink=math.exp(-3.)
        n=sum(x*y for x,y in zip(vals,w))
        d=sum(w)+sink
        replay=sum(w[:2])
        result=recompute_attention_row(q,k,v,scale=1.,block_size=2,
                    sinks=torch.zeros(1),replay_blocks=(0,)).item()
        self.assertAlmostEqual(result*(d+replay),n,places=6)
        self.assertNotAlmostEqual(result,n/(d+replay+sink),places=4)
        self.assertNotAlmostEqual(result,n/(d+replay*math.exp(2)),places=4)
        self.assertNotAlmostEqual(result,(n+sum(x*y for x,y in zip(vals,w[:2])))/(d+replay),places=4)

    def test_sink_absent(self):
        n,d,g,s=self.reference(False)
        self.assertAlmostEqual(self.evaluate(sink=False),n/(d+g+s),places=6)

    def test_post_cast_scaling_disagrees(self):
        _,d,g,_=self.reference()
        normal=self.evaluate(dtype=torch.bfloat16,repeat=False)
        scaled=torch.tensor(normal*d/(d+g),dtype=torch.bfloat16).item()
        self.assertEqual(scaled,1.6875)
        self.assertEqual(self.evaluate(dtype=torch.bfloat16),1.6796875)
