import json
import math
import unittest

import numpy as np
from score_reference62 import triple, log_row, bind, scores


def stage(seq,lp,ids=(30,31)):
    item=dict(index=0,text='x',token_ids=seq,prompt_token_ids=list(ids),
              logprobs=dict(token_logprobs=lp,top_logprobs=[{'x':-1}] *len(seq)))
    return dict(prompts=['a'],tokens=[seq],text=['x']),json.dumps(dict(choices=[item])).encode()


def vector(values,step=1):
    bits=(np.array(values,dtype='<f4').view('<u4')>>16).astype('<u2')
    return log_row(bits,step,0)


class FixedReference(unittest.TestCase):
    def test_nll_and_mask(self):
        b=stage([0,1],[-math.log(2)]*2)
        f=stage([0,1],[-math.log(4)]*2)
        m=triple([b,f,b],[[],[],[]])
        self.assertAlmostEqual(m['score']['fault']['ppl_ratio'],2)
        self.assertAlmostEqual(m['score']['baseline']['ppl'],2)
        self.assertEqual(m['effective'],2)
        self.assertEqual(m['choices'][0]['mask'],[1,1])
        with self.assertRaisesRegex(ValueError,'MASK'):
            scores([[1],[],[1]])

    def test_first_different_token_then_reconvergence(self):
        lp=-math.log1p(math.exp(-1))
        lp2=-math.log1p(math.exp(-2))
        a=[vector([1,0]),vector([2,0],2)]
        b=stage([0,0],[lp,lp2])
        f=stage([1,0],[lp,lp2])
        m=triple([b,f,b],[a,[vector([0,1]),a[1]],a])
        self.assertEqual(m['choices'][0]['mask'],[1,0])
        self.assertAlmostEqual(m['score']['fault']['delta_nll'],1)
        self.assertEqual(m['choices'][0]['positions'][1]['reason'],'PREFIX_DIVERGED')
        self.assertIsNone(triple([b,f,b],[[],[],[]])['score'])

    def test_bad_scores(self):
        for ab in [None,[float('inf')],[float('nan')],[.1],[-9999.0]]:
            z=stage([0],ab)
            self.assertIsNone(triple([z,z,z],[[],[],[]])['score'])
        z=stage([0],[-.1])
        for special in [float('nan'),float('inf'),float('-inf')]:
            m=triple([z,z,z],[[vector([0,special])],[],[]])
            self.assertIsNone(m['score'])
            self.assertEqual(m['choices'][0]['positions'][0]['reason'],'NONFINITE_LOGITS')

    def test_unknown_and_nonfinite_have_distinct_status(self):
        a=stage([0],None)
        b=stage([0],[float('nan')])
        c=stage([0],[-9999])
        m=triple([a,b,c],[[],[],[]])
        self.assertIsNone(m['score'])
        self.assertEqual([r['nonfinite_selected'] for r in m['health']],[None,1,0])
        self.assertEqual([r['invalid_or_clamped'] for r in m['health']],[0,1,1])
        self.assertEqual([r['nonfinite_logits'] for r in m['health']],[None]*3)

    def test_no_top5_substitution_or_mixed_methods(self):
        b=stage([0],[-math.log(2)])
        f=stage([1],[-math.log(2)])
        self.assertIsNone(triple([b,f,b],[[vector([0,0])],[],[]])['score'])
        m=triple([b,b,b],[[vector([0,0])],[],[]])
        self.assertEqual(m['choices'][0]['positions'][0]['method'],'API_ACTUAL_TOKEN')

    def test_input_length_and_ids(self):
        a=stage([0],[-.5])
        for b in [stage([0],[-.5],ids=[30,32]),stage([0,1],[-.5,-.5])]:
            with self.assertRaisesRegex(ValueError,'SCORE_'):
                triple([a,b,a],[[],[],[]])

    def test_excess_and_ambiguous_vectors(self):
        x=vector([1,0,-2])
        y=vector([1,-2,0])
        c=json.loads(stage([0],[x['top']])[1])['choices']
        self.assertEqual(bind([vector([0,1,0]),x],c)[1],'EXCESS_ROWS_RESOLVED')
        self.assertEqual(bind([x,y],c),({},'AMBIGUOUS_ROWS'))
        self.assertEqual(bind([x],c+[dict(c[0],index=1)])[1],'TRACE_UNRESOLVED')

    def test_no_guess_on_out_of_order(self):
        a,b=vector([1,0],5),vector([0,1],3)
        c=json.loads(stage([0,1],[a['top'],b['top']])[1])['choices']
        self.assertEqual(bind([a,b],c),({},'UNPROVEN_STEP_ORDER'))
