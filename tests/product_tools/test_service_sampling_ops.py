import unittest
import torch

from fault_injection.b3.service_sampling_ops import (
    check_choices, repeat_counter, scale_exponentials, selected_rows,
)


class SamplingControls(unittest.TestCase):
    def test_fixed_seed_mixed_greedy_and_discarded(self):
        g = torch.Generator().manual_seed(58)
        noise = torch.empty(4,128).exponential_(generator=g)
        rng, clean = g.get_state(), noise.clone()
        rows = selected_rows((0,2,3),(True,True,False,True))
        self.assertEqual(rows, (0,3))
        bad = scale_exponentials(noise,rows,65536)
        self.assertTrue(torch.equal(rng,g.get_state()))
        self.assertTrue(torch.equal(noise,clean))
        self.assertTrue(torch.equal(bad[:,::2],noise[:,::2]))
        self.assertTrue(torch.equal(bad[1:3],noise[1:3]))
        self.assertTrue(torch.equal(bad[[0,3],1::2],noise[[0,3],1::2].double()*65536))
        self.assertIs(scale_exponentials(noise,(),65536),noise)

    def test_private_cdf_counter(self):
        x=torch.tensor([127,0,12,54,55])
        out=repeat_counter(x,(0,1,4),1)
        self.assertEqual(x.tolist(),[127,0,12,54,55])
        self.assertEqual(out.tolist(),[0,0,12,54,0])
        self.assertNotEqual(out.data_ptr(),x.data_ptr())
        self.assertIs(repeat_counter(x,(),1),x)

    def test_selection_after_greedy_where(self):
        random=torch.tensor([7,2,1])
        chosen=torch.where(torch.tensor([True,False,True]),random,torch.tensor([4,9,8]))
        check_choices(random,chosen,(0,2))
        with self.assertRaises(ValueError):
            check_choices(random,chosen,(0,1,2))

    def test_indices_and_nonfinite(self):
        for bad in ((-1,),(0,0),(True,),(1,)):
            with self.subTest(idx=bad),self.assertRaises(ValueError):
                selected_rows(bad,(True,))
        with self.assertRaises(ValueError):
            scale_exponentials(torch.tensor([[1.,1e37]]),(0,),65536)

class NoiseChain(unittest.TestCase):
    def test_divisor_then_real_where(self):
        from fault_injection.b3.service_sampling_noise import DivisionRead,SelectionRead
        for n,mixed in ((1,False),(2,True),(3,False)):
            probs=torch.tensor([[.4,.6]]*n)
            mask=tuple(i==0 or not mixed for i in range(n))
            rows=selected_rows(tuple(range(n)),mask)
            generators={i:torch.Generator().manual_seed(23+i) for i in rows}
            picked=SelectionRead(rows)
            with picked:
                t=DivisionRead(probs,generators,rows,65536,measure=True)
                with t:
                    noise=torch.empty_like(probs)
                    if len(generators)!=n:
                        noise.exponential_()
                    for i,g in generators.items():
                        noise[i].exponential_(generator=g)
                    old=noise.clone()
                    tokens=probs.div_(noise).argmax(-1).view(-1)
                picked.random=tokens
                chosen=tokens
                if mixed:
                    greedy=torch.ones_like(tokens)
                    chosen=torch.where(torch.tensor(mask).logical_not(),greedy,tokens,out=greedy)
            picked.review(chosen,mask)
            proof=t.review(tokens)
            self.assertEqual(proof['valid'],list(rows))
            self.assertTrue(torch.equal(noise,old))
            self.assertEqual(proof['divisor'],proof['reference'])
            self.assertEqual(proof['changed'],len(rows))
            if mixed:
                self.assertEqual(chosen.tolist(),[0,1])
                with self.assertRaises(ValueError):
                    picked.review(tokens,mask)

    def test_other_draws_do_not_prove_the_divisor(self):
        from fault_injection.b3.service_sampling_noise import DivisionRead
        p=torch.tensor([[.8,.2]])
        noise=torch.ones_like(p)
        t=DivisionRead(p,{},(0,),65536)
        with t:
            torch.empty_like(p).exponential_()
            tokens=p.div_(noise).argmax(-1)
        self.assertEqual(tokens.tolist(),[0])
        with self.assertRaisesRegex(ValueError,'SAMPLE_GLOBAL_DRAW'):
            t.review(tokens)
