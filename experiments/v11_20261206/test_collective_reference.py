import unittest
import torch
from fault_injection.b3.collective_reference import reference, fixture, classify, observe_policy
from fault_injection.b3.vision import quant2


class CollectiveReferenceTests(unittest.TestCase):
    def test_actual_cpu_probe_and_two_exact_zero_sign_conventions(self):
        value=fixture()
        self.assertEqual(observe_policy('cpu')['policy'],'signed_zero')
        self.assertTrue(torch.equal(reference(value,'signed_zero').view(torch.int16),quant2(value,1).view(torch.int16)))
        for policy in ('signed_zero','positive_zero'):
            self.assertEqual(classify(value,reference(value,policy))['policy'],policy)

    def test_reference_does_not_normalize_or_relax_actual_operand(self):
        value=fixture();signed=reference(value,'signed_zero');positive=reference(value,'positive_zero')
        different=signed.view(torch.int16)!=positive.view(torch.int16)
        self.assertTrue(bool(different.any()))
        self.assertTrue(bool(((signed[different]==0)&(positive[different]==0)).all()))
        wrong=positive.clone();wrong[0,0]+=1
        with self.assertRaisesRegex(ValueError,'SEMANTICS_UNPROVEN'):classify(value,wrong)
        mixed=positive.clone();mixed[0,2]=-0.0
        with self.assertRaisesRegex(ValueError,'SEMANTICS_UNPROVEN'):classify(value,mixed)
        self.assertTrue(torch.signbit(signed[0,2]))
        self.assertFalse(torch.signbit(positive[0,2]))


if __name__=='__main__':unittest.main()
