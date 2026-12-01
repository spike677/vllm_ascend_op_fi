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
    def test_b8_is_one_real_batch_not_eight_serial_canaries(self):
        batch=trace()
        for rank in batch:
            for step in rank['logits']:step[0]['shape'][0]=8
        ex=Executor([copy.deepcopy(batch),copy.deepcopy(batch)]);calls=[]
        def infer(prompts):
            calls.append(prompts)
            return dict(choices=[dict(index=i) for i in range(8)])
        prompts=['prompt-'+str(i) for i in range(8)]
        result=stable_baseline(ex,infer,prompts,batched=True)
        self.assertEqual(calls,[prompts,prompts])
        self.assertEqual(result['steps'],4)
        self.assertEqual(result['request_mode'],'B8_REQUEST_LIST')

    def test_eight_replies_do_not_prove_eight_rows_in_the_actual_forward(self):
        ex=Executor([trace()])
        with self.assertRaisesRegex(ValueError,'B8_ACTUAL_LOGITS_ROWS_REQUIRED'):
            capture(ex,lambda p:dict(choices=[dict(index=i) for i in range(8)]),['p']*8,'normal',batched=True)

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
