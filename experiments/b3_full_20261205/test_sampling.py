import types
import unittest
import torch
from fault_injection.b3.sampling import NoiseMode
from fault_injection.b3.acceptance_trace import AcceptanceTrace


class SamplingTests(unittest.TestCase):
    def test_real_q_division_rng_and_unrelated_divisions_unchanged(self):
        for mode in ('daily','acceptance'):
            with self.subTest(mode=mode):self._noise_cycle(mode)

    def _noise_cycle(self,mode):
        r=types.SimpleNamespace(failure=None,counts=torch.zeros(1,3,dtype=torch.int64))
        if mode=='acceptance':
            r.targets=['sampling'];r.sequence=1;r.request_ids=['r']
            r.acceptance_trace=AcceptanceTrace(mode='acceptance',rank=0,owner='o',generation=1,recipe_sha256='a'*64)
        generator=torch.Generator().manual_seed(42)
        q=torch.empty((2,8)).exponential_(generator=generator)
        before=q.clone();rng=generator.get_state().clone();global_rng=torch.get_rng_state().clone()
        probs=torch.tensor([[.1,.9,.2,.8,.3,.7,.4,.6]]*2)
        expected=probs/q;expected[:,1::2]/=65536
        other=probs.clone()
        with NoiseMode(r,probs) as mode:
            other.div_(q)
            result=probs.div_(q)
        self.assertTrue(torch.allclose(result,expected))
        self.assertTrue(torch.equal(q,before))
        self.assertTrue(torch.equal(generator.get_state(),rng))
        self.assertTrue(torch.equal(torch.get_rng_state(),global_rng))
        self.assertEqual(mode.calls,1)
        self.assertEqual(r.counts.tolist(),[[1,1,0]])
        if hasattr(r,'acceptance_trace'):
            self.assertTrue(r.acceptance_trace.summary()['complete'])
            self.assertEqual(r.acceptance_trace.events[0]['readers'],['aten::div_'])

    def test_noise_layout_failure_calls_original_once_without_rewrite(self):
        r=types.SimpleNamespace(failure=None,counts=torch.zeros(1,3,dtype=torch.int64))
        probs=torch.ones((1,4));q=torch.full((1,4),2.,dtype=torch.bfloat16)
        with NoiseMode(r,probs):result=probs.div_(q)
        self.assertTrue(torch.equal(result,torch.full((1,4),.5)))
        self.assertEqual(r.failure,'B3_SAMPLER_NOISE_SHAPE_CHANGED')
        self.assertEqual(r.counts.tolist(),[[0,0,1]])
