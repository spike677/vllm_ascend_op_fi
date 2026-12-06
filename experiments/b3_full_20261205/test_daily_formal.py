import copy
import importlib
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
from daily_formal_review import review


class DailyFormalTests(unittest.TestCase):
    def test_daily_executor_keeps_clean_after_fault_error_and_never_completes_bad_item(self):
        with patch.dict(sys.modules,{'fcntl':sys.modules.get('fcntl',types.ModuleType('fcntl'))}):
            module=importlib.import_module('daily_formal_executor')
        for fault_error in (False,True):
            with tempfile.TemporaryDirectory() as directory:
                args=self.inputs();events=[];completed=[]
                runner=object.__new__(module.DailyFormal)
                runner.mode='daily';runner.output=Path(directory);runner.state={};runner.hung=False
                runner.plan={'members':[0,1],'source_manifest_sha256':'a'*64}
                runner.save=lambda:None
                runner.ledger=types.SimpleNamespace(complete=lambda *a:completed.append(a))
                def control(path,label,action,payload=None):
                    events.append(action)
                    if action=='measurement':self.assertEqual(payload,{'enabled':False})
                    return args[5] if action=='audit' else {}
                def cli(path,label,verb,name):
                    events.append(verb);return args[4] if verb=='query' else {}
                def stage(path,label,item):
                    events.append(label)
                    if fault_error and label=='fault':raise RuntimeError('REQUEST_FAILED')
                    rows=copy.deepcopy(args[{'baseline':0,'baseline-repeat':1,'fault':2,'restored':3}[label]])
                    for row in rows:row.update(seconds=1.,completion_tokens=4)
                    return rows
                runner.control_call=control;runner.cli=cli;runner.stage=stage
                if fault_error:
                    with self.assertRaisesRegex(RuntimeError,'REQUEST_FAILED'):runner.run_item({'name':'example'})
                    self.assertEqual(events[-1],'clean');self.assertFalse(completed)
                else:
                    runner.run_item({'name':'example'})
                    self.assertEqual(events,['measurement','list','show','baseline','baseline-repeat',
                                             'inject','fault','query','clean','restored','audit'])
                    self.assertEqual(len(completed),1)
                self.assertFalse(runner.state['active'])

    def test_daily_requests_have_distinct_phase_ids_and_do_not_enable_measurement(self):
        # fcntl is only used by the server's executor constructor, not this method.
        with patch.dict(sys.modules,{'fcntl':sys.modules.get('fcntl',types.ModuleType('fcntl'))}):
            daily=importlib.import_module('daily_speed')
        sent=[]
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);instance=object.__new__(daily.DailySpeed)
            instance.output=root/'queue';instance.timing=types.SimpleNamespace(request_seconds=1)
            instance.begin=lambda *_:None;instance.end=lambda:None
            def post(path,body,timeout):
                self.assertEqual(path,'/v1/completions');self.assertNotIn('logprobs',body)
                sent.append(body['request_id'])
                return dict(choices=[dict(text='reply')],usage=dict(completion_tokens=4)),'a'*64
            instance.post=post
            for phase in ('baseline','baseline-repeat','fault','restored'):
                target=root/'row'/phase;target.mkdir(parents=True)
                result=instance.generate(target,'0-4','prompt',4,0)
                self.assertEqual(result['completion_tokens'],4)
        self.assertEqual(len(set(sent)),4)

    def inputs(self):
        baseline=[dict(choices=[{'text':'correct'}],nonfinite=False)]
        fault=[dict(choices=[{'text':'changed'}],nonfinite=False)]
        status=dict(exit_code=0,ranks=[dict(rank=r,ok=True,value=dict(
            targets=[dict(applied=4,consumed=4,failed=0)],failure=None,vocabulary_guards=[])) for r in (0,1)])
        audit=dict(exit_code=0,ranks=[dict(rank=r,ok=True,value=dict(owner=None,recovery_required=False,
            **{k:0 for k in ('active_hooks','method_pins','snapshots','pending','kv_leases','native_regions',
                            'hccl_state','hccl_buffer_bytes')})) for r in (0,1)])
        return [baseline,copy.deepcopy(baseline),fault,copy.deepcopy(baseline),status,audit,[0,1]]

    def test_current_answers_consumers_and_zero_audit_required(self):
        args=self.inputs();result=review(*args)
        self.assertEqual(result['status'],'PASSED')
        self.assertFalse(result['qualification_granted']);self.assertFalse(result['full_logits_recovery_verified'])
        for index,key,value in [(1,'choices',[{'text':'unstable'}]),(3,'choices',[{'text':'not recovered'}]),
                                (0,'nonfinite',True)]:
            args=self.inputs();args[index][0][key]=value
            self.assertEqual(review(*args)['status'],'FAILED')

    def test_missing_rank_or_consumer_and_live_native_buffer_cannot_pass(self):
        for doc in (4,5):
            args=self.inputs();args[doc]['ranks'].pop()
            with self.assertRaisesRegex(ValueError,'RANK'):review(*args)
        args=self.inputs();args[4]['ranks'][1]['value']['targets'][0]['consumed']=0
        self.assertEqual(review(*args)['status'],'FAILED')
        args=self.inputs();args[5]['ranks'][1]['value']['hccl_buffer_bytes']=16
        self.assertEqual(review(*args)['status'],'FAILED')

    def test_no_effect_fails_but_attributed_nonfinite_can_pass(self):
        args=self.inputs();args[2]=copy.deepcopy(args[0])
        self.assertEqual(review(*args)['status'],'FAILED')
        args[2]=[dict(choices=[],nonfinite=True)]
        result=review(*args)
        self.assertEqual(result['status'],'PASSED');self.assertEqual(result['finite_answer_changes'],0)

