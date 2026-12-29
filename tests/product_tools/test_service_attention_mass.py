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

class PairedReplay(TestCase):
    def test_first_group_only_after_both_later_groups_and_sink(self):
        from fault_injection.engines.attention import replay_first_key_group
        q = torch.ones((2, 1))
        keys = torch.tensor([2., -1., 9., 1., 88., -2.]).reshape(6, 1, 1)
        values = torch.tensor([4., 3., 2., 1., 9., 8.]).reshape(6, 1, 1)
        kept = (1, 5, 0, 3, 2)
        args = dict(scale=1., block_size=2, key_indices=kept, sinks=torch.tensor([10., -1.]))
        pair = replay_first_key_group(q, keys, values, **args)
        self.assertTrue(torch.equal(pair.normal, recompute_attention_row(q, keys, values, **args)))
        self.assertTrue(torch.equal(pair.fault, recompute_attention_row(
            q, keys, values, replay_blocks=(0,), **args)))
        for i, sink in enumerate([10., -1.]):
            maximum = max(9., sink)
            weights = [math.exp(keys[k].item()-maximum) for k in kept]
            extra = sum(weights[:2])
            single = math.exp(sink-maximum)
            denominator = sum(weights)+single
            numerator = sum(w*values[k].item() for k, w in zip(kept, weights))
            self.assertEqual(pair.maximum[i].item(), maximum)
            for tensor, value in [(pair.replayed, extra), (pair.sink, single),
                                  (pair.numerator, numerator), (pair.denominator, denominator),
                                  (pair.fault_denominator, denominator+extra),
                                  (pair.normal, numerator/denominator),
                                  (pair.fault, numerator/(denominator+extra))]:
                self.assertTrue(math.isclose(tensor[i].item(), value, rel_tol=2e-6))

    def test_need_a_real_second_group(self):
        from fault_injection.engines.attention import replay_first_key_group
        q = torch.ones(1, 1)
        kv = torch.ones(4, 1, 1)
        with self.assertRaisesRegex(ValueError, 'LATER_KEYS'):
            replay_first_key_group(q, kv, kv, scale=1., block_size=2, key_indices=[1, 0])

    def test_absorbed_values_and_grouped_query(self):
        from fault_injection.engines.attention import replay_first_key_group
        # Same page backing the K and V arguments, distinct query heads.
        q = torch.tensor([[2., 1.], [-3., 1.]], dtype=torch.bfloat16)
        kv = torch.tensor([[1., 1.], [2., 0.], [3., -1.]], dtype=q.dtype).unsqueeze(1)
        keep = kv.clone()
        pair = replay_first_key_group(q, kv, kv, scale=.5, block_size=2)
        self.assertTrue(torch.equal(kv, keep))
        self.assertFalse(torch.equal(pair.normal, pair.fault))
        self.assertTrue(torch.equal(pair.sink, torch.zeros(2)))
        self.assertTrue(torch.equal(pair.normal, pair.numerator.div(pair.denominator[:,None]).to(q)))
        self.assertTrue(torch.equal(pair.fault, pair.numerator.div(pair.fault_denominator[:,None]).to(q)))
