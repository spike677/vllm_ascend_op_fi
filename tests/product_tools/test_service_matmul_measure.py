from unittest import TestCase
from unittest.mock import patch

import torch

from fault_injection.b3.service_matmul_measure import controls,local_controls
from fault_injection.b3.service_matmul_trace import ProjectionTrace


class PrivateMeasure(TestCase):
    def setUp(self):
        self.x=torch.randn(1,2048,dtype=torch.bfloat16)
        self.w=torch.randn(6,2048,dtype=self.x.dtype)
        self.fmt=lambda t:2

    def measure(self, op, *, free=4<<30, valid=(0,)):
        with ProjectionTrace(self.x,self.w,storage_format=self.fmt) as watch:
            y=op(self.x,self.w)
        custom=None if op is torch.ops.aten.linear.default else op
        actual=dict(watch.review(y,linear_op=custom),bias=False)
        result=local_controls(self.x,self.w,y,actual,linear_op=custom,storage_format=self.fmt,
                              live_rows=valid,free_bytes=free)
        self.assertTrue(torch.equal(y,op(self.x,self.w)))
        return result

    @torch.inference_mode()
    def test_original_preserved(self):
        x,w=self.x.clone(),self.w.clone()
        result=self.measure(torch.ops.aten.linear.default)
        self.assertTrue(torch.equal(x,self.x) and torch.equal(w,self.w))
        self.assertFalse(result['business_consumed'] or result['accumulator_proven'])
        self.assertEqual([r['exponent'] for r in result['controls']],[58,59,59,59,59])
        self.assertTrue(all(r['exact_dot']==0 and r['operands_verified'] for r in result['controls']))

    @torch.inference_mode()
    def test_scoped_composite(self):
        from test_service_matmul_linear import unquantized_stub
        result=self.measure(unquantized_stub())
        self.assertFalse(result['native_proven'])
        self.assertEqual({v['dispatch'] for v in result['controls']},{'vllm.unquantized_gemm.default'})

    @torch.inference_mode()
    def test_no_copy_on_refusal(self):
        for opts,error in [(dict(free=1024),'PROBE_SPACE'),(dict(valid=()),'PARTIAL_ROWS'),
                           (dict(free=(2<<30)+200),'PRIVATE_BUDGET')]:
            with patch('fault_injection.b3.service_matmul_private.cancellation_vectors') as allocate:
                with self.assertRaisesRegex(ValueError,error):
                    self.measure(torch.ops.aten.linear.default,**opts)
                allocate.assert_not_called()

    @torch.inference_mode()
    def test_control_failure_preserves_original_and_does_not_retry(self):
        import json
        import tempfile
        from pathlib import Path
        from test_projection_survey import Runner, Obj, ProjectionSurvey
        runner=Runner()
        runner.weight=runner.layer.weight=self.w
        batch=Obj(num_reqs=1,req_ids=['a'],logits_indices=torch.arange(1),
                  num_draft_tokens=0,query_start_loc_np=[0,1],positions=torch.arange(1),
                  num_computed_prefill_tokens_np=[0],prefill_len_np=[1],num_scheduled_tokens=[1])
        expected=torch.nn.functional.linear(self.x,self.w)
        identity=dict(rank=0,tp=[0,1],boot='test')
        with tempfile.TemporaryDirectory() as d, patch.object(
                torch,'npu',Obj(mem_get_info=lambda:(4<<30,8<<30)),create=True), patch(
                'fault_injection.b3.service_matmul_measure.local_controls',
                side_effect=ValueError('TEST_LAYOUT')) as compare:
            tap=ProjectionSurvey(runner,identity,Path(d),self.fmt,q4=True)
            try:
                self.assertTrue(torch.equal(expected,runner.sample(self.x,batch)))
                compare.assert_not_called()
                tap.measure_start.touch()
                for _ in range(2):
                    self.assertTrue(torch.equal(expected,runner.sample(self.x,batch)))
                self.assertEqual(runner.processor.calls,3)
                compare.assert_called_once()
                data=[json.loads(line) for line in tap.file.read_text().splitlines()]
                self.assertEqual(data[1]['applications'][0]['control_error'],'ValueError:TEST_LAYOUT')
                self.assertTrue(all(r['gathers']==[True] for r in data))
                self.assertEqual(tap.status()['failed'],'RANGE_CONTROL')
            finally:
                tap.detach()

    def test_actual_geometry(self):
        for k,power,n in ((1024,60,4),(2048,59,5),(4096,59,6)):
            plans=list(controls(k))
            self.assertEqual(len(plans),n)
            self.assertEqual(plans[1].exponent,power)
            self.assertFalse(plans[0].reference_overflow)
            self.assertTrue(plans[1].reference_overflow)
