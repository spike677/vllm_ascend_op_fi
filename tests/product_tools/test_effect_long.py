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
