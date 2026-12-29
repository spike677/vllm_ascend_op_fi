from unittest import TestCase

import torch

from fault_injection.b3.service_matmul_trace import ProjectionTrace


_stub = None


def unquantized_stub():
    # Keep the schema registered as long as torch.ops caches the packet.
    global _stub
    if _stub is None:
        lib=torch.library.Library('vllm','FRAGMENT')
        lib.define('unquantized_gemm(Tensor x, Tensor weight, Tensor? bias=None) -> Tensor')
        lib.impl('unquantized_gemm', torch.nn.functional.linear, 'CPU')
        _stub = lib
    return torch.ops.vllm.unquantized_gemm.default


class LinearTests(TestCase):
    def setUp(self):
        self.x = torch.ones((3,16),dtype=torch.bfloat16)
        self.w = torch.ones((7,16),dtype=torch.bfloat16)
        self.trace = ProjectionTrace(self.x,self.w,storage_format=lambda t:2)

    @torch.inference_mode()
    def test_linear_distinct_from_mm(self):
        for linear in (True, False):
            with ProjectionTrace(self.x,self.w,storage_format=lambda t:2) as watch:
                y=(torch.nn.functional.linear(self.x,self.w) if linear
                   else torch.mm(self.x,self.w.t()))
            result=watch.review(y)
            self.assertEqual(result['dispatch'], 'aten.linear.default' if linear else 'aten.mm.default')
            self.assertEqual(result['weight_view'], 'direct' if linear else 'transpose')
            self.assertFalse(result['native_call_proven'])

    @torch.inference_mode()
    def test_linear_bias_and_transpose_are_not_equivalent(self):
        with self.trace:
            y=torch.nn.functional.linear(self.x,self.w,torch.zeros(7,dtype=self.x.dtype))
        self.assertEqual(self.trace.review(y)['reason'],'RANGE_LINEAR_BIAS')
        w=torch.ones(16,16,dtype=self.x.dtype)
        with ProjectionTrace(self.x,w,storage_format=lambda t:2) as watch:
            y=torch.nn.functional.linear(self.x,w.t())
        self.assertEqual(watch.review(y)['reason'],'RANGE_WEIGHT_VIEW')

    @torch.inference_mode()
    def test_unquantized_gemm_requires_explicit_operator(self):
        op=unquantized_stub()
        with self.trace:
            y=op(self.x,self.w)
        self.assertEqual(self.trace.review(y)['reason'],'RANGE_MM_DISPATCH')
        self.assertEqual(self.trace.review(y,linear_op=torch.ops.aten.mm.default)['reason'],
                         'RANGE_MM_DISPATCH')
        proof=self.trace.review(y,linear_op=op)
        self.assertEqual(proof['weight_view'],'direct')
        self.assertFalse(proof['native_call_proven'])
        with ProjectionTrace(self.x,self.w,storage_format=lambda t:2) as watch:
            y=op(self.x,self.w,torch.zeros(7,dtype=self.x.dtype))
        self.assertEqual(watch.review(y,linear_op=op)['reason'],'RANGE_LINEAR_BIAS')
