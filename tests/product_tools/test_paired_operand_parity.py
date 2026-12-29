"""Numerical controls for the dev112/113 rounding split and dev177 residual extension."""
import unittest

import torch

from fault_injection.b3.quant_squeeze import Span
from fault_injection.b3.service_projection import Projection, transform_projection
from fault_injection.b3.service_destination_ops import capture


class OperandParity(unittest.TestCase):
    def test_inline_floor_reference_and_disagreeing_codes(self):
        # Include ties, saturation, negative fractions and mismatches. Recreate
        # the previous inline relation on each valid run, including split runs.
        spans=[Span('first',0,2),Span('second',3,5)]
        values=torch.arange(-520,521,dtype=torch.float32).div(4)
        for dtype in (torch.float16,torch.bfloat16,torch.float32):
            for column in (False,True):
                scale=torch.tensor([0.25,0.75,1.,2.,1.375,4.])
                x=(values[None,:]*scale[:,None]).to(dtype)
                if column:
                    scale=scale[:,None]
                q=(x.float()/scale.reshape(-1,1)).round().clamp(-128,127).to(torch.int8)
                q[:,::11]^=1
                before=[t.clone() for t in (x,q,scale)]
                expected=q.clone()
                for run in spans:
                    ix=slice(run.start,run.stop)
                    r=x[ix].float()/scale[ix].reshape(-1,1)
                    nearest=r.round().clamp(-128,127).to(q.dtype)
                    floored=r.floor().clamp(-128,127).to(q.dtype)
                    expected[ix]=torch.where(nearest==q[ix],floored,q[ix])
                    self.assertTrue((expected[ix]!=q[ix]).any())
                changed,factor,skip=transform_projection(x,q,scale,spans,Projection('floor_fixed'))
                self.assertIsNone(skip)
                self.assertIs(factor,scale)
                self.assertTrue(torch.equal(changed,expected))
                self.assertTrue(torch.equal(changed[:,::11],q[:,::11]))
                for t,copy in zip((x,q,scale),before,strict=True):
                    self.assertTrue(torch.equal(t,copy))

    def test_bad_divisors_and_nonfinite_source(self):
        for x,s in ((1.,0.),(1.,float('nan')),(float('inf'),1.)):
            with self.assertRaises(ValueError):
                transform_projection(torch.full((1,2),x),torch.zeros(1,2,dtype=torch.int8),
                                     torch.tensor([s]),[Span('x',0,1)],Projection('floor_fixed'))

    def test_unpadded_and_private_padded_operand(self):
        for n in (1,3,5,31):
            spans=([Span('a',0,1)] if n==1 else [Span('a',0,1),Span('b',1,n)])
            source=torch.arange(n*6).reshape(n,3,2).to(torch.bfloat16)
            for flattened in (False,True):
                for rows in (n,n+1):
                    residual=torch.full((rows,4,5),-2.,dtype=torch.bfloat16)
                    if rows>n:
                        residual[-1,0,0]=float('nan')
                        residual[-1,2,3]=-0.
                    if flattened:
                        residual=residual.view(rows,-1)
                    original=residual.clone()
                    expected=original.clone()
                    # Two complete heads fit, with the fifth column untouched.
                    expected.view(rows,4,5)[:n,2,:4]=source[:,:2].reshape(n,4)
                    for extent in ((None,n) if rows==n else (rows,)):
                        op=capture(source,spans,channels=4,width=5,heads=3,head_dim=2)
                        out,metrics=op.operand(residual,spans,channel=2,physical_rows=extent)
                        self.assertEqual(metrics['untouched'],rows*20-n*4)
                        self.assertFalse(metrics['original_written'])
                        self.assertNotEqual(out.data_ptr(),residual.data_ptr())
                        self.assertTrue(torch.equal(out.view(torch.int16),expected.view(torch.int16)))
                        self.assertTrue(torch.equal(residual.view(torch.int16),original.view(torch.int16)))
                    if rows>n:
                        op=capture(source,spans,channels=4,width=5,heads=3,head_dim=2)
                        with self.assertRaises(ValueError):
                            op.operand(residual,spans,channel=2)
