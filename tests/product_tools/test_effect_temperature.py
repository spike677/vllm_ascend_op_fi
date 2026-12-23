"""Same-coordinate controls and fail-closed cleanup. No device access."""
from pathlib import Path
from types import SimpleNamespace as NS
import json
import tempfile
import time
import unittest
from unittest.mock import patch

from tools.service_validation import effect_temperature as test
from dcatpfi_tools.effect_distribution import NAMES,require


class Check(unittest.TestCase):
    def test_prompts(self):
        spec=test.plan(('spring','night','rainbows','village'))
        self.assertEqual(len(spec['conditions']),6)
        for trial in spec['conditions']:
            self.assertEqual(len({c['prompt'] for c in trial['cases']}),8)
            for k in (0,1):
                batch=test.batch(k)
                self.assertEqual(len(set(batch)),8)
                for i in range(k*4,k*4+4):
                    a,b=(test.payload(trial,'acceptance',i,m) for m in spec['mode_order'])
                    self.assertEqual(a['temperature'],0.)
                    self.assertEqual({**a,'temperature':.85},b)
                    self.assertEqual(a['ignore_eos'],False)
                    self.assertNotIn('stop',a)
                    self.assertNotIn('stop_token_ids',a)

    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out=Path(tmp.name)
        cfg=self.out/'.config/dcat/accuracy_injection_effects.json'
        cfg.parent.mkdir(parents=True)
        cfg.write_text(json.dumps(dict(default=dict(model='x',port=1))))
        self.saved={}
        self.ops=[]
        self.fail_active=False
        self.api=NS(OUT=self.out,require=require,meta={'scope':list(NAMES),'temperature_pairs':test.VERSION},
                    PROMPTS=list('abcd'),GROUPS=((0,1),),NAMES=NAMES,MODEL='x',PORT=1,
                    save=lambda k,x:self.saved.__setitem__(str(k),x),
                    control=self.control,request=self.request,audit_lines=lambda:[],
                    cycle=lambda *_:dict(counters_per_worker={i:dict(changed=1) for i in range(2)}))
        self.enterContext(patch.object(Path,'home',return_value=self.out))
        self.enterContext(patch.object(time,'sleep'))

    def request(self,path,*args,**kw):
        if self.fail_active and self.ops and self.ops[-1]=='inject':
            raise RuntimeError('failed generation')
        return dict(choices=[{}])

    def control(self,folder,step,action,name,timeout):
        self.ops.append(action)
        return dict(effect=name,level='high',confirmation='all_groups')

    def test_live_order(self):
        test.paired(self.api,time.monotonic()+2000)
        self.assertEqual(self.ops,['inject','query','query','clean','query','query']*6)
        self.assertEqual(sum('payload' in value for value in self.saved.values()),288)

    def test_failure_and_insufficient_budget(self):
        self.fail_active=True
        with self.assertRaisesRegex(RuntimeError,'failed generation'):
            test.paired(self.api,time.monotonic()+2000)
        self.assertEqual(self.ops,['inject','clean'])

    def test_no_late_activation(self):
        with self.assertRaisesRegex(ValueError,'PAIR_ACTIVATION_BUDGET'):
            test.paired(self.api,time.monotonic()+500)
        self.assertFalse(self.ops)


class OfflineReplay(unittest.TestCase):
    def test_pair_coordinates(self):
        from tools.service_validation.effect_temperature_review import check_request
        trial=test.plan(('a','b','c','d'))['conditions'][0]
        active=dict(payload=test.payload(trial,'acceptance',0,'random'),start=3,end=4,
                    case='library',wave=0,response=dict(id='resp-1',usage=dict(
                        prompt_tokens=34,completion_tokens=1),choices=[dict(
                            token_ids=[55],index=0,finish_reason='stop',text='80')]))
        def read(item, ids=None):
            return check_request(item,trial,0,'random',(2,5),ids if ids is not None else set())
        state=set()
        self.assertEqual(read(active,state)['finish'],'stop')
        with self.assertRaisesRegex(ValueError,'PAIRED_RESPONSE'):
            read(active,state)
        for key,value in [('prompt','similar'),('seed',91),('max_tokens',512),
                          ('ignore_eos',True),('temperature',0),('stop_token_ids',[77])]:
            with self.subTest(field=key),self.assertRaisesRegex(ValueError,'PAIRED_REQUEST'):
                read(dict(active,payload={**active['payload'],key:value}))
        for key,value in [('case','race'),('wave',1),('end',6),('start',1)]:
            with self.subTest(field=key),self.assertRaisesRegex(ValueError,'PAIRED_REQUEST'):
                read({**active,key:value})
        active['response']['choices'][0]['finish_reason']='length'
        with self.assertRaisesRegex(ValueError,'PAIRED_OUTPUT'):
            read(active)


class Scores(unittest.TestCase):
    def test_answer_categories(self):
        from tools.service_validation.effect_paired_score import transitions
        def rows(values):
            return [dict(case=k,answer=v) for k,v in enumerate(values)]
        x=rows(['correct']*4+['wrong'])
        y=rows(['wrong','unfinished','unclear','unanswered','correct'])
        data=transitions(x,y)
        self.assertEqual(data['correct->wrong'],[0])
        self.assertEqual(data['wrong->correct'],[4])
        self.assertEqual(len(data),5)
        with self.assertRaisesRegex(ValueError,'PAIRED_CASES'):
            transitions(x,y[::-1])

    def test_token_evidence(self):
        from tools.service_validation.effect_paired_score import token_obs,identity
        k=token_obs([1,1,2,3,2,3,2,3],{2:'桥'})
        self.assertEqual((k['run'],k['period'],k['repeats']),(2,2,True))
        self.assertEqual((k['candidates'],k['unique_candidates']),('桥桥桥',1))
        self.assertFalse(token_obs([2,2,3],{})['repeats'])
        self.assertTrue(token_obs([1,1,1],{})['repeats'])
        self.assertNotEqual(identity('a','bc'),identity('ab','c'))

    def test_nonexclusive(self):
        from tools.service_validation.effect_paired_score import describe,token_obs
        r=dict(**token_obs([22],{}),tokens=1,exact=False,finish='stop',
               tags=['incoherent','fragment','switch'])
        x=describe([r],'effect.garbled')
        self.assertEqual((x['any_label'],x['overlapping'],x['switch']),(1,1,1))
        with self.assertRaisesRegex(ValueError,'TEXT_LABEL'):
            describe([dict(r,tags=['guess'])],'effect.garbled')
        with self.assertRaisesRegex(ValueError,'ANSWER_LABEL'):
            describe([dict(r,answer='wrong',self_corrected=True,reason='conflict')],
                     'effect.output_degrade')
