import unittest
from types import SimpleNamespace as N

import torch

from fault_injection.b3.service_sampling_cdf import CategoricalRead,random_rows
from fault_injection.b3.service_sampling_noise import DivisionRead


class Categorical(unittest.TestCase):
    def frame(self, temperatures=(0.,.7,.9,.5)):
        self.t = torch.tensor(temperatures)
        self.seed = torch.tensor([5,42,1,97])
        self.mapping = torch.tensor([3,0,2,1],dtype=torch.int32)
        self.pos = torch.tensor([127,50,7,13])
        b = N(num_reqs=4, num_draft_tokens=0, expanded_idx_mapping=self.mapping,
              idx_mapping_np=self.mapping.numpy(), positions=self.pos, logits_indices=torch.arange(4))
        state = N(temperature=N(gpu=self.t),seeds=N(gpu=self.seed))
        return CategoricalRead(b,state,(0,1,3),1,True)

    def invoke(self, proof):
        def op(logits, mapping, t, seed, pos, **kwargs):
            self.received = pos.tolist()
            self.assertEqual(seed.tolist(),[5,42,1,97])
            return torch.arange(4)
        return proof.call(op,torch.zeros(4,128),self.mapping,self.t,self.seed,self.pos,
                          apply_temperature=False,is_drafting=False,use_fp64=False)

    def test_reordered_rows_and_incomplete_prefill(self):
        proof = self.frame()
        rng = torch.random.get_rng_state()
        ids = self.invoke(proof)
        self.assertEqual(self.received,[0,50,7,0])
        self.assertEqual(self.pos.tolist(),[127,50,7,13])
        facts = proof.review(N(sampled_token_ids=ids[:,None]),torch.tensor([1,1,0,1]))
        self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
        self.assertEqual(facts['changed'],2)
        self.assertEqual(facts['valid'],[0,3])
        self.assertEqual(facts['before'],facts['after'])

    def test_value_must_survive_alias_handoff(self):
        for i in range(4):
            proof=self.frame()
            ids=self.invoke(proof)
            ids[i]+=7
            output=N(sampled_token_ids=ids[:,None])
            counts=torch.tensor([1,1,0,1])
            if i in (0,3):
                with self.assertRaisesRegex(ValueError,'SAMPLE_CDF_OVERWRITTEN'):
                    proof.review(output,counts)
            else:
                self.assertTrue(proof.review(output,counts)['restored'])

    def test_greedy_and_empty_sampling(self):
        proof = self.frame((0.,)*4)
        ids = self.invoke(proof)
        self.assertEqual(self.received,self.pos.tolist())
        self.assertEqual(proof.review(N(sampled_token_ids=ids[:,None]),
                                      torch.tensor([1,1,0,1]))['changed'],0)

    def test_reject_unrelated_view_or_unverified_replay(self):
        proof = self.frame()
        self.seed = self.seed.clone()
        with self.assertRaisesRegex(ValueError,'SAMPLE_CDF_PROTOCOL'):
            self.invoke(proof)
        proof = self.frame()
        ids = self.invoke(proof)
        with self.assertRaisesRegex(ValueError,'SAMPLE_CDF_RESULT'):
            proof.review(N(sampled_token_ids=ids.clone()[:,None]),torch.tensor([1,1,0,1]))
        with self.assertRaisesRegex(ValueError,'SAMPLE_CDF_RESULT'):
            proof.review(N(sampled_token_ids=ids[:,None]),torch.ones(4))

    def test_different_mask_contracts(self):
        vec=torch.tensor([0.,1e-6,1e-5,.87])
        self.assertEqual(random_rows(vec),(False,True,True,True))
        self.assertEqual(random_rows(vec,1e-5),(False,False,True,True))
        with self.assertRaisesRegex(ValueError,'SAMPLE_TEMPERATURE_RANGE'):
            random_rows(torch.tensor([float('nan')]))

    def test_matching_seed_is_not_generator_identity(self):
        g = torch.Generator().manual_seed(42)
        other = torch.Generator().manual_seed(42)
        p = torch.tensor([[.4,.6]])
        d = DivisionRead(p,{0:g},(0,),65536)
        with d:
            q = torch.empty_like(p)
            q[0].exponential_(generator=other)
            ids=p.div_(q).argmax(-1)
        with self.assertRaisesRegex(ValueError,'SAMPLE_ROW_REDRAW'):
            d.review(ids)
