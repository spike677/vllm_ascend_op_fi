"""Logical positions count once, including when two samplers receive the same row."""
from collections import Counter
from copy import deepcopy
from unittest import TestCase

from tools.service_validation.effect_tp_review import axis_counts, paired_text
from tools.service_validation.effect_questions import QUESTIONS


def state(rank,n,sharded=False):
    return dict(rank=rank,runner='MRv2',engine=0,tp=[0,1],dp=[rank],
                sampling=dict(batch_sharder=sharded,axis_sha256=str(n),max_local_rows=int(n>0)),
                counters=dict(eligible=n,greedy_rows=n,changed=n,changed_scores=n,calls=n))


class TPAccounting(TestCase):
    def test_replicated(self):
        base={k:state(k,1) for k in range(2)}
        end={k:state(k,7) for k in range(2)}
        self.assertEqual(axis_counts(base,end,Counter(greedy=6))['changed'],6)
        for field,where,value in [('axis_sha256','sampling','another-request'),
                                  ('batch_sharder','sampling',True),('eligible','counters',9)]:
            copy=deepcopy(end)
            copy[1][where][field]=value
            with self.assertRaises(ValueError):
                axis_counts(base,copy,Counter(greedy=6))
        with self.assertRaises(ValueError):
            axis_counts(base,end,Counter(greedy=12))
        with self.assertRaises(ValueError):
            axis_counts(base,{0:end[0]},Counter(greedy=6))

    def test_empty_or_asymmetric_shards(self):
        base={k:state(k,0,True) for k in range(2)}
        for n in (0,2):
            end={0:state(0,n,True),1:state(1,6,True)}
            value=axis_counts(base,end,Counter(greedy=n+6))
            self.assertEqual(value['layout'],'sharded')
            self.assertEqual(value['changed'],6+n)
            end[1]['tp']=[1,0]
            with self.assertRaises(ValueError):
                axis_counts(base,end,Counter(greedy=n+6))

    def test_text_keeps_unparsed_and_repeated_prompts_separate(self):
        def request(temperature,text):
            p=dict(prompt=QUESTIONS[0][1],temperature=temperature)
            baseline=dict(text=' 13',token_ids=[1],finish='stop')
            active=dict(text=text,token_ids=[2,2],finish='length')
            return dict(payload=p,baseline=baseline,after=baseline,active=active)
        name='effect.output_degrade'
        runs=[dict(name=name,pool_details={},records=[request(0,' 14'),request(.85,'$13$')])]
        info=paired_text(runs)[name]
        self.assertEqual((info['prompts'],info['paired']),(1,2))
        self.assertEqual(info['first_answer']['baseline']['correct'],2)
        self.assertEqual(info['first_answer']['active']['parsed'],1)
        self.assertEqual(info['all']['active']['finish'],{'length':2})
        self.assertEqual(info['random']['active']['adjacent'],1)
        self.assertEqual(info['greedy']['after']['same_as_baseline'],1)
