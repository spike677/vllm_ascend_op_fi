import copy
import unittest
from public_trace import capture, stable_baseline, verify


def trace(*, finite=True, steps=4):
    tensor=dict(sha256='a'*64,shape=[1,128],dtype='torch.bfloat16',finite=finite)
    return [dict(rank=r,pid=100+r,hidden=[[copy.deepcopy(tensor)] for _ in range(steps)],
                 logits=[[copy.deepcopy(tensor)] for _ in range(steps)]) for r in (0,1)]


class Executor:
    def __init__(self,traces):self.traces=iter(traces);self.actions=[]
    def collective_rpc(self,method,*,args):
        self.actions.append(args[0])
        return next(self.traces) if args[0]=='trace_stop' else []


class TraceTests(unittest.TestCase):
    def test_real_observer_hash_only_accepts_batch_without_weakening_row38_default(self):
        import sys,torch
        from types import SimpleNamespace,ModuleType
        from unittest.mock import patch
        from row38_product import RowsExtension
        class Processor(torch.nn.Module):
            def forward(self,x):return x
        class Model(torch.nn.Module):
            def __init__(self):super().__init__();self.processor=Processor()
            def forward(self,x):return x
        fake=ModuleType('vllm.model_executor.layers.logits_processor');fake.LogitsProcessor=Processor
        model=Model();worker=SimpleNamespace(model_runner=SimpleNamespace(model=model),rank=0)
        with patch.dict(sys.modules,{'vllm.model_executor.layers.logits_processor':fake}):
            RowsExtension.rows_control(worker,'trace_start',dict(phase='normal'))
            model.processor(torch.arange(32).float().reshape(1,32))
            RowsExtension.rows_control(worker,'trace_stop',{})
            serial_reference=copy.deepcopy(worker._row_reference_ids)
            RowsExtension.rows_control(worker,'trace_start',dict(phase='normal',hash_only=True))
            model(torch.ones(8,32));model.processor(torch.ones(8,32))
            record=RowsExtension.rows_control(worker,'trace_stop',{})
            self.assertEqual(record['logits'][0][0]['shape'],[8,32])
            self.assertEqual(len(record['logits'][0][0]['sha256']),64)
            self.assertNotIn('fixed_token_logprobs',record['logits'][0][0])
            self.assertEqual(worker._row_reference_ids,serial_reference)
            RowsExtension.rows_control(worker,'trace_start',dict(phase='off'))
            model.processor(torch.arange(32).float().reshape(1,32))
            off=RowsExtension.rows_control(worker,'trace_stop',{})
            self.assertEqual([r['token_id'] for r in off['logits'][0][0]['fixed_token_logprobs']],serial_reference[0])
            RowsExtension.rows_control(worker,'trace_start',dict(phase='normal'))
            try:
                with self.assertRaisesRegex(AssertionError,'ROW38_LOGITS_REQUEST_ROW_UNPROVEN'):
                    model.processor(torch.ones(8,32))
            finally:RowsExtension.rows_control(worker,'trace_stop',{})
        self.assertFalse(model._forward_hooks);self.assertFalse(model.processor._forward_hooks)

    def test_b8_is_one_real_batch_not_eight_serial_canaries(self):
        from test_recovery_request_rows import fixture
        batch=fixture([[(i,pos) for i in range(8)] for pos in range(4)],'batch')
        ex=Executor([copy.deepcopy(batch),copy.deepcopy(batch)]);calls=[]
        def infer(prompts):
            calls.append(prompts)
            return dict(choices=[dict(index=i) for i in range(8)],usage=dict(completion_tokens=32))
        prompts=['prompt-'+str(i) for i in range(8)]
        result=stable_baseline(ex,infer,prompts,batched=True)
        self.assertEqual(calls,[prompts,prompts])
        self.assertEqual(result['steps'],4)
        self.assertEqual(result['request_mode'],'B8_REQUEST_LIST')

    def test_eight_replies_do_not_prove_eight_rows_in_the_actual_forward(self):
        ex=Executor([trace()])
        with self.assertRaisesRegex(ValueError,'B8_COMPLETE_32_LOGITS_ROWS_AND_ACTUAL_B8_REQUIRED'):
            capture(ex,lambda p:dict(choices=[dict(index=i) for i in range(8)],usage=dict(completion_tokens=32)),['p']*8,'normal',batched=True)

    def test_staggered_actual_b8_covers_all_32_generated_positions(self):
        from public_trace import validate_batch
        batch=trace(steps=5)
        for rank in batch:
            for step,n in zip(rank['logits'],[2,8,8,8,6]):step[0]['shape'][0]=n
        self.assertEqual(validate_batch(batch),5)
        bad=copy.deepcopy(batch);bad[1]['logits'][-1][0]['shape'][0]=5
        with self.assertRaisesRegex(ValueError,'COMPLETE_32'):validate_batch(bad)
        bad=copy.deepcopy(batch)
        for rank in bad:
            for step,n in zip(rank['logits'],[6,6,6,7,7]):step[0]['shape'][0]=n
        with self.assertRaisesRegex(ValueError,'ACTUAL_B8'):validate_batch(bad)
        record=dict(request_mode='B8_REQUEST_LIST',steps=5,warmup=[batch,batch],normal=batch,off=batch,health=batch)
        self.assertTrue(verify(record))

    def test_missing_b8_response_still_removes_hooks(self):
        ex=Executor([trace()])
        with self.assertRaisesRegex(ValueError,'B8_REAL_REQUEST_CHOICES_REQUIRED'):
            capture(ex,lambda p:dict(choices=[dict(index=0)]),['p']*8,'normal',batched=True)
        self.assertEqual(ex.actions,['trace_start','trace_stop'])

    def test_nonfinite_first_warmup_does_not_abort_stable_baseline(self):
        ex=Executor([trace(finite=False),trace(),trace()])
        result=stable_baseline(ex,lambda p:None,'hello')
        self.assertEqual(len(result['warmup']),3)

    def test_warmup_has_a_hard_limit(self):
        ex=Executor([trace(finite=False) for _ in range(6)])
        with self.assertRaisesRegex(ValueError,'BASELINE_UNSTABLE'):
            stable_baseline(ex,lambda p:None,'hello')
        self.assertEqual(ex.actions.count('trace_stop'),6)

    def test_http_failure_still_removes_observation_hooks(self):
        ex=Executor([trace()])
        def fail(p):raise RuntimeError('http failure')
        with self.assertRaisesRegex(RuntimeError,'http failure'):capture(ex,fail,'hello','normal')
        self.assertEqual(ex.actions,['trace_start','trace_stop'])

    def test_missing_health_or_last_decode_is_rejected(self):
        record=dict(steps=4,warmup=[trace(),trace()],normal=trace(),off=trace(),health=trace())
        self.assertTrue(verify(record))
        bad=copy.deepcopy(record);bad.pop('health')
        with self.assertRaises(ValueError):verify(bad)
        bad=copy.deepcopy(record);bad['health'][1]['logits'].pop()
        with self.assertRaisesRegex(ValueError,'ALL_STEPS'):verify(bad)

    def test_finite_but_changed_health_is_rejected(self):
        record=dict(steps=4,warmup=[trace(),trace()],normal=trace(),off=trace(),health=trace())
        record['health'][1]['logits'][3][0]['sha256']='b'*64
        with self.assertRaisesRegex(ValueError,'OFF_HEALTH_FULL_OUTPUT_NOT_EXACT'):verify(record)


if __name__=='__main__':unittest.main()
