"""The logprob of a different chosen token is not a fixed-target score."""
import unittest
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools/service_validation'))
from visual_repeat import compare


def one(number, values=(1,2,3)):
    return {'id':number, 'prompt_token_ids':[4,5], 'usage':dict(prompt_tokens=2),
            'choices':[dict(index=0, token_ids=list(values), message=dict(content='x'),
                            logprobs=dict(content=[dict(logprob=p) for p in (-.2,-.5,-.75)]))]}


class Repeat(unittest.TestCase):
    def test_reconvergence_and_different_targets(self):
        other=one('b',(1,7,3))
        other['choices'][0]['logprobs']['content'][0]['logprob']=-.4
        delta=compare(one('a'),other)
        self.assertEqual(delta['mask'],[True,False,False])
        self.assertAlmostEqual(delta['delta_nll'],.2)
        self.assertTrue(delta['text_equal'])
        self.assertEqual(compare(one('a'),one('b',(8,2,3)))['unavailable'],'NO_SHARED_TARGET')

    def test_bad_or_missing_scores(self):
        y=one('b')
        logs=y['choices'][0]['logprobs']['content']
        for v in (None,True,1.,float('inf'),float('nan'),-9999):
            logs[1]['logprob']=v
            self.assertEqual(compare(one('a'),y)['mask'],[True,False,True])
        logs.pop()
        self.assertEqual(compare(one('a'),y)['unavailable'],'INCOMPLETE_API')

    def test_against_reference_driver(self):
        from dcatpfi_tools.b3_effect import metric
        for scores in ((-.2, -.5, -.75), (-.0, -9999, -2.), (-709., -856., -1111.)):
            left, right = one('a'), one('b')
            for choice, value in zip(right['choices'][0]['logprobs']['content'], scores):
                choice['logprob'] = value
            result = compare(left, right)
            for label, answer in [('reference',left), ('replay',right)]:
                content = answer['choices'][0]['logprobs']['content']
                expected = [dict(score=dict(status='FINITE', logprob=r['logprob']))
                            for r, keep in zip(content, result['mask']) if keep]
                self.assertEqual(result[label], metric(expected))

    def test_protocol_drift(self):
        for field,invalid in [('prompt_token_ids',[4,0]),('id','a'),('usage',{'prompt_tokens':1})]:
            y=one('b')
            y[field]=invalid
            with self.assertRaisesRegex(ValueError,'PROMPT'):
                compare(one('a'),y)
