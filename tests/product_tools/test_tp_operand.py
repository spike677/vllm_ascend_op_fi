"""Reference checks for a private BF16 TP sum input. No runtime registration."""
import unittest
from types import SimpleNamespace
import torch
from fault_injection.b3.service_tp_operand import (MAX_ELEMENTS, ballot, decide,
                                                   prepare, unanimous)


class OperandTests(unittest.TestCase):
    def test_independent_scales_and_ties(self):
        for peak, step in ((127.,'3f800000'), (254.,'40000000')):
            source = torch.tensor([[peak, -peak, .5, 1.5, 2.5, -1.5, -.25, 0.]],
                                  dtype=torch.bfloat16)
            item = prepare(source, 1, 8)
            expected = torch.tensor([[peak, -peak, 0., 2., 2., -2., -0., 0.]],
                                    dtype=torch.bfloat16)
            self.assertTrue(torch.equal(item.tensor.view(torch.int16), expected.view(torch.int16)))
            self.assertEqual(item.step_fp32, step)
            self.assertEqual(item.changed, 5)
            self.assertNotEqual(item.send_sha256, item.original_sha256)
            self.assertNotEqual(item.tensor.data_ptr(), source.data_ptr())
            item.verify_source(source)
        # A common maximum or the legacy three-value formula cannot produce this pair.
        x = torch.tensor([[1., .5]], dtype=torch.bfloat16)
        y = torch.tensor([[256., .5]], dtype=torch.bfloat16)
        a, b = prepare(x, 1, 2), prepare(y, 1, 2)
        self.assertNotEqual(a.step_fp32, b.step_fp32)
        self.assertEqual(a.tensor[0,1].item(), .50390625)
        self.assertEqual(b.tensor[0,1].item(), 0.)
        self.assertEqual(prepare(torch.cat((x,y)), 2, 2).tensor[0,1].item(), 0.)

    def test_zero_is_still_a_sender(self):
        source = torch.tensor([[-0.,0.]], dtype=torch.bfloat16)
        item = prepare(source, 1, 2)
        self.assertEqual(item.step_fp32, '00000000')
        self.assertEqual(item.changed, 0)
        self.assertEqual(item.send_sha256, item.original_sha256)
        item.tensor.add_(1)
        item.verify_source(source)
        source.fill_(3)
        with self.assertRaisesRegex(ValueError, 'TP_SOURCE_CHANGED'):
            item.verify_source(source)

    def test_rejection_preserves_local_input(self):
        for value in (float('inf'), float('-inf'), float('nan')):
            original = torch.tensor([[1.,value]], dtype=torch.bfloat16)
            before = original.view(torch.int16).clone()
            with self.assertRaisesRegex(ValueError, 'NONFINITE'):
                prepare(original,1,2)
            self.assertTrue(torch.equal(original.view(torch.int16), before))
        source = torch.zeros((2,3), dtype=torch.bfloat16)
        for x,r,c in [(source.T,3,2), (source,1,3), (source.float(),2,3),
                      (source,0,3), (source,True,3), (source,MAX_ELEMENTS+1,1)]:
            self.assertRaises(ValueError, prepare, x,r,c)

    def test_rank_and_epoch_are_not_inferred_from_the_sum(self):
        for members in ((4,1), (12,4,6,10,7,9,1,0)):
            key = 'service/boot-set/owner/7/attention'
            shape = (71,2048)
            votes = [ballot(members,r,key,17,shape,True) for r in members]
            self.assertTrue(unanimous(members, key, 17, shape, votes))
            reject = ballot(members, members[-1], key,17,shape,False)
            for bad in (votes[:-1],votes[::-1],votes+[votes[0]],votes[:-1]+[reject],
                        votes[:-1]+[votes[0]],votes[:-1]+[None]):
                self.assertFalse(unanimous(members,key,17,shape,bad))
            self.assertFalse(unanimous(members,key,18,shape,votes))
            self.assertFalse(unanimous(members,key,17,(72,2048),votes))
            self.assertFalse(unanimous(members,'other-boot',17,shape,votes))
            self.assertFalse(unanimous(members[::-1],key,17,shape,votes[::-1]))
        self.assertRaises(ValueError,ballot,(0,),0,'x',1,(2,3),True)

    def test_whole_group_agrees_before_substitution(self):
        order = (5,2)
        group = SimpleNamespace(ranks=order, rank_in_group=1)
        value = torch.tensor([[.25,127]], dtype=torch.bfloat16)
        saved = value.clone()
        calls = []

        def submit(eligible=True, peer_ready=True, stale=False, lose=False):
            def exchange(observed, own):
                calls.append(own)
                self.assertIs(observed,group)
                if lose:
                    raise TimeoutError('exchange')
                peer = ballot(order,5,'owner',6 if stale else 5,value.shape,peer_ready)
                return [peer, own]
            return decide(value,group,'owner',5,1,2,eligible,exchange=exchange)

        result, reason = submit()
        self.assertIsNone(reason)
        self.assertEqual(result.changed,1)
        self.assertEqual(submit(peer_ready=False), (None,'TP_PEER_REFUSED'))
        self.assertEqual(submit(eligible=False), (None,'TP_LOCAL_BRANCH'))
        with self.assertRaisesRegex(ValueError,'TP_VOTE_DRIFT'):
            submit(stale=True)
        with self.assertRaises(TimeoutError):
            submit(lose=True)
        self.assertTrue(torch.equal(value,saved))
        value[0,0] = torch.inf
        item, failure = submit()
        self.assertIsNone(item)
        self.assertIn('NONFINITE',failure)
        self.assertEqual(len(calls),6)
        self.assertEqual(calls[-1],ballot(order,2,'owner',5,value.shape,False))
