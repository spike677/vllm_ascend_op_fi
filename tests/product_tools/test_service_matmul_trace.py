from unittest import TestCase

import torch

from fault_injection.b3.service_matmul_trace import ProjectionTrace


class TraceTests(TestCase):
    def setUp(self):
        self.x = torch.ones((3,16),dtype=torch.bfloat16)
        self.w = torch.ones((7,16),dtype=torch.bfloat16)
        self.trace = ProjectionTrace(self.x,self.w,storage_format=lambda t:2)

    def test_float_dispatch_no_binary_claim(self):
        with self.trace:
            out = torch.nn.functional.linear(self.x, self.w)
        self.assertEqual(out.tolist(), [[16.0]*7]*3)
        facts=self.trace.review(out)
        self.assertEqual(facts['dispatch'],'aten.mm.default')
        self.assertEqual(facts['layout']['weight_backing'],224)
        self.assertFalse(facts['native_call_proven'])
        self.assertFalse(facts['qualified'])

    def test_grouped_dispatch_checks_actual_options_not_just_declared(self):
        lib = torch.library.Library('range_trace_cpu', 'FRAGMENT')
        lib.define('project(Tensor x, Tensor w, Tensor? bias=None, Tensor? scale=None, '
                   '*, int[] perm_x1, int[] perm_x2, int[] perm_y, int batch_split_factor=1) -> Tensor')
        def project(x, w, *args, **kwargs):
            return torch.einsum('tgk,gkn->tgn', x, w).contiguous()
        lib.impl('project', project, 'CPU')
        op = torch.ops.range_trace_cpu.project.default
        x = self.x[:,None,:].repeat(1,2,1)
        w = self.w.T[None].repeat(2,1,1)
        declared=dict(bias=None,scale=None,perm_x1=(1,0,2),perm_x2=(0,1,2),
                      perm_y=(1,0,2),batch_split_factor=1)
        for extra, error in [({}, None),({'bias':self.w},'RANGE_WO_A_AUXILIARY'),
                             ({'perm_y':(0,1,2)}, 'RANGE_WO_A_ARGS'),
                             ({'batch_split_factor':2},'RANGE_WO_A_ARGS')]:
            trace = ProjectionTrace(x,w,storage_format=lambda t:2,grouped=True)
            with trace:
                result = op(x,w,**{**declared,**extra})
            report = trace.review(result,transpose_op=op,transpose_options=declared)
            self.assertEqual(report.get('reason'),error)
            if not error:
                self.assertEqual(report['operator_options'],declared)

    def test_bias_is_different_operator(self):
        with self.trace:
            out = torch.nn.functional.linear(self.x, self.w, torch.ones(7,dtype=self.x.dtype))
        self.assertEqual(self.trace.review(out)['reason'],'RANGE_MM_DISPATCH')

    def test_unrelated_and_copied_output(self):
        with self.trace:
            out = torch.nn.functional.linear(self.x,self.w.clone())
        self.assertEqual(self.trace.review(out)['reason'],'RANGE_OUTPUT_DISPATCH')
        with self.trace:
            y = torch.nn.functional.linear(self.x,self.w)
        self.assertEqual(self.trace.review(y.clone())['reason'],'RANGE_OUTPUT_DISPATCH')

    def test_other_input_does_not_match(self):
        with self.trace:
            out = torch.nn.functional.linear(self.x.clone(),self.w)
        self.assertEqual(self.trace.review(out)['reason'],'RANGE_INPUT_VIEW')
