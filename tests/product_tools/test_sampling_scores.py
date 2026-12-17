"""A random choice cannot identify an anonymous logit vector by its maximum."""
import json
import math
import unittest
from unittest.mock import patch

import numpy as np

from pathlib import Path
import sys

with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[2] / 'tools/weekend_lab'), *sys.path]):
    import score_reference62 as s


def response(tokens, scores, *, seed=42):
    doc=dict(prompts=['same'],sampling=dict(temperature=0.8,seed=seed,ignore_eos=True),
             tokens=[tokens],text=['result'])
    choice=dict(index=0,token_ids=tokens,text='result',prompt_token_ids=[4,5,6],
                logprobs=dict(token_logprobs=scores))
    return doc,json.dumps(dict(choices=[choice])).encode()


def trace():
    return [dict(step=i+1,row=0,vector=np.log([.8,.2]),top=math.log(.8),
                 special=False,sha256='c'*64) for i in range(2)]


class RandomScore(unittest.TestCase):
    def test_nonmax_and_greedy_guard(self):
        p=response([1,1],[math.log(.2)]*2)
        self.assertEqual(s.bind(trace(),json.loads(p[1])['choices'])[1],'TRACE_UNRESOLVED')
        with patch.object(s,'bind',side_effect=AssertionError):
            x=s.triple([p]*3,[trace()]*3)
        self.assertEqual(x['trace'],['RANDOM_UNBOUND']*3)
        self.assertEqual(x['effective'],2)
        self.assertAlmostEqual(x['score']['fault']['ppl'],5)

    def test_divergence_and_missing(self):
        a=response([1,0],[-.4,-.2])
        b=response([0,0],[-.2,-.2])
        x=s.triple([a,b,a],[trace()]*3)
        self.assertEqual(x['effective'],0)
        self.assertEqual([p['reason'] for p in x['choices'][0]['positions']],
                         ['TARGET_SCORE_MISSING','PREFIX_DIVERGED'])
        c=response([1,0],[None,-.2])
        self.assertEqual(s.triple([a,c,a],[[],[],[]])['choices'][0]['mask'],[0,1])

    def test_nonfinite_or_protocol_mismatch(self):
        a=response([1,1],[-.4,-.4])
        v=trace()
        v[0]['special']=True
        self.assertEqual(s.triple([a]*3,[trace(),v,trace()])['effective'],0)
        with self.assertRaisesRegex(ValueError,'SCORE_SAMPLING_PROTOCOL'):
            s.triple([a,a,response([1,1],[-.4,-.4],seed=0)],[[],[],[]])
