"""Boundary checks for long responses. Synthetic replies are never device evidence."""
import unittest
from types import SimpleNamespace as NS

from tools.service_validation.effect_long import plan, payload, MODES
from tools.service_validation.effect_long_review import assess, grade


class Boundary(unittest.TestCase):
    def setUp(self):
        tok=NS(encode=lambda txt,**_: [33],decode=lambda _: '\n',eos_token_id=9)
        self.spec=plan(tok)

    def test_same_plan_separate_sampling_and_limits(self):
        for i in range(8):
            a,b=[payload(self.spec,'x',m,i) for m in MODES]
            self.assertEqual({**a,'temperature':0.85},b)
            self.assertEqual(a['max_tokens'],64 if i<4 else 512)
            self.assertEqual(a.get('stop_token_ids'),[33] if i==1 else None)
            self.assertEqual(a.get('ignore_eos'),True if i==2 else None)
            self.assertEqual(a.get('min_tokens'),4 if i==5 else None)

    def test_empty_stop_is_not_a_wrong_answer(self):
        keys=set()
        p=payload(self.spec,'acceptance','random',1)
        arg=dict(start=1,end=3,requested_dp=1,payload=p,
                 response=dict(usage=dict(completion_tokens=0),id='A',
                 choices=[dict(token_ids=[],text='',finish_reason='stop',stop_reason=33)]))
        def call(x):
            return assess(x,self.spec,'random',1,0,5,keys)
        for change in [dict(requested_dp=0),dict(payload={**p,'seed':0}),dict(end=9)]:
            with self.assertRaises(ValueError):
                call({**arg,**change})
        r=call(arg)
        self.assertEqual((r['finish'],r['stop'],r['first']['first']),('stop',33,None))
        with self.assertRaisesRegex(ValueError,'RESPONSE'):
            call(arg)

    def test_expression_check_does_not_execute_code(self):
        self.assertEqual(grade('def triple_plus_one(x):return 3*x+1'),'6_of_6')
        self.assertEqual(grade('def triple_plus_one(x):return x*2'),'incorrect')
        for item in ('x**1000000000','f(x)','x.real','x//3','True'):
            self.assertEqual(grade('def triple_plus_one(x): return '+item),'not_checked')
        self.assertEqual(grade('import math\ndef triple_plus_one(x): return 3*x+1'),'not_checked')

    def test_temporary_three_level_receipts(self):
        import json
        import logging
        import os
        import tempfile
        import time
        from pathlib import Path
        from unittest.mock import patch
        from dcatpfi_tools import effect_client as client
        from dcatpfi_tools.effect_distribution import require
        from tools.service_validation import effect_long as trial
        from tools.service_validation.effect_live_review import receipts
        from tools.service_validation.effect_long_review import review
        from tools.service_validation.effect_receipts import cycle
        from test_effect_client import Native, scores
        with tempfile.TemporaryDirectory() as scratch, self.assertLogs(
            logging.getLogger('vllm.dcat.effects'),level='INFO') as evidence:
            root=Path(scratch)
            api=NS(MODEL='acceptance',PORT=19749,OUT=root/'device',GROUPS=((0,),(1,)),
                   require=require,cycle=cycle,audit_lines=lambda:evidence.output)
            from functools import partial
            api.cycle=partial(cycle,confirm_port=api.PORT)
            api.OUT.mkdir()
            cfg=root/client._CONFIG
            cfg.parent.mkdir(parents=True)
            cfg.write_text(json.dumps(dict(default=dict(port=api.PORT,model=api.MODEL))))
            (root/'check').mkdir()
            def save(path,x):
                (api.OUT/path).write_text(json.dumps(x))
            api.save=save
            save(root/'check/matrix.json',self.spec)
            native=Native(api.GROUPS)
            native.visible='first'
            for w in native.workers:
                w.vllm_config.model_config.served_model_name=api.MODEL
            def service(port,msg=None):
                self.assertEqual(port,api.PORT)
                return native(1234,msg) if msg else dict(data=[dict(id=api.MODEL)])
            def control(folder,step,op,name,registry):
                target,levels=client._load(cfg)
                if op=='query' and step=='02-active':
                    for w in native.workers:
                        x=scores()
                        x[:,7]=-5
                        for i in range(40):
                            w.model_runner.input_batch.req_output_token_ids=[[2]*i,[2]*i]
                            w.model_runner._sample(x)
                with client._receipt(target) as key:
                    obj=client._run(target,op,name,levels[name],key)
                alias={'inject':'enable','clean':'disable','query':'status'}[op]
                argv=['dcatpfi-registry',alias,name] if registry else ['dcat',op+' '+name]
                save(folder/(step+'.json'),dict(out=json.dumps(obj),at=time.time(),argv=argv,exit=3))
                return obj
            def request(path,*_,**kwargs):
                if path=='/health':
                    return True
                from uuid import uuid4
                return dict(id=str(uuid4()),usage=dict(completion_tokens=1),
                            choices=[dict(text='abc',token_ids=[2],finish_reason='stop')])
            api.request=request
            api.control=control
            with patch.object(Path,'home',return_value=root), patch.object(trial,'local_plan',return_value=self.spec), \
                    patch.object(client,'_request',service), patch.dict(os.environ,{'VLLM_SERVER_DEV_MODE':'1'}), \
                    patch.object(time,'sleep',return_value=None):
                trial.paired(api)
            boots={r['rank']:r['boot'] for r in receipts(evidence.output)}
            keys=set()
            verified=review(api.OUT,evidence.output,keys,boots,set(),receipts)
            self.assertEqual(len(keys),144)
            self.assertEqual([v['level'] for v in verified],list(trial.LEVELS))
            with self.assertRaisesRegex(ValueError,'EFFECT_CHECK_INCOMPLETE'):
                review(api.OUT,evidence.output[:-1],set(),boots,set(),receipts)
            with self.assertRaisesRegex(ValueError,'WORKER'):
                review(api.OUT,evidence.output,set(),{**boots,1:'wrong'},set(),receipts)

    def test_ambiguous_truncation_and_explicit_conversions(self):
        from tools.service_validation.effect_long_summary import stats
        def rec(label,before):
            return dict(answer=label,first_correct=None,readable=True,relevant=True,
                        finish='native_stop' if before else 'length',tokens=1 if before else 2,
                        matched_before=before,adjacent=0,max_run=1,fragments=False,
                        replacement_count=0,code=None)
        items=[dict(baseline=rec(a,True),active=rec(b,False)) for a,b in zip('CCCFWS','WFNUCS')]
        r=stats(items,'active')
        self.assertEqual((r['correct'],r['lost'],r['gain'],r['ambiguous']),(3,1,1,2))
        self.assertEqual((r['became_length'],r['truncated']),(6,6))
