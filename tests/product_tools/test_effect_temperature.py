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
