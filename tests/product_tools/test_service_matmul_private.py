from unittest import TestCase
from unittest.mock import patch
import torch

from fault_injection.b3.service_matmul_ops import cancellation
from fault_injection.b3.service_matmul_private import private_inputs


class FullContraction(TestCase):
    def setUp(self):
        self.opts = dict(grouped=False, storage_format=lambda t: 2,
                         live_rows=(0, 1), available_bytes=1 << 20)
        self.plan = cancellation(2048, pattern='half')
        self.x = torch.randn((2, 2048), dtype=torch.bfloat16)
        self.w = torch.randn((3, 2048), dtype=torch.bfloat16)

    def test_full_k_and_offset_views(self):
        w = torch.cat((self.w,self.w))[3:]
        x0, w0 = self.x.clone(), w.clone()
        a,b = private_inputs(self.x,w,self.plan,**self.opts)
        self.assertEqual(self.plan.exponent,59)
        self.assertTrue((a.double() @ b.double().T == 0).all())
        self.assertTrue((a == float(2**59)).all())
        self.assertTrue((b[:,:1024] == float(2**59)).all())
        self.assertTrue((b[:,1024:] == -float(2**59)).all())
        a.zero_()
        b.zero_()
        self.assertTrue(torch.equal(x0,self.x) and torch.equal(w0,w))

    def test_grouped_fills_contraction_axis_only(self):
        x = self.x[:,None,:].repeat(1,2,1)
        w = self.w.T[None].repeat(2,1,1)
        a,b = private_inputs(x,w,self.plan,**dict(self.opts,grouped=True))
        self.assertEqual(b.shape,(2,2048,3))
        self.assertTrue((b[:,1024:,:] == -float(2**59)).all())
        self.assertTrue((torch.einsum('tgk,gkn->tgn',a.double(),b.double())==0).all())

    def test_reject_nonlive_and_no_budget_before_allocation(self):
        with patch('fault_injection.b3.service_matmul_private.cancellation_vectors') as build:
            for rows in [(-1,), (1,0), (0,0), (0,True), (), (2,)]:
                with self.assertRaisesRegex(ValueError,'PARTIAL_ROWS'):
                    private_inputs(self.x,self.w,self.plan,**dict(self.opts,live_rows=rows))
            with self.assertRaisesRegex(ValueError,'PRIVATE_BUDGET'):
                private_inputs(self.x,self.w,self.plan,**dict(self.opts,available_bytes=32767))
            with self.assertRaisesRegex(ValueError,'PLAN_INPUT'):
                private_inputs(self.x,self.w,cancellation(1024,pattern='half'),**self.opts)
            build.assert_not_called()
