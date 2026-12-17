"""Failure and control examples for seeded sampler evidence."""
from copy import deepcopy
import unittest

from tools.service_validation import sampling as ev


def counts(changed,random,greedy,mixed):
    t=dict(valid=random+greedy,eligible=random,greedy=greedy,discarded=0,changed=changed,mixed=mixed,
           operation=ev.CDF[1],version=ev.CDF[3])
    return dict(reader=ev.CDF[0],mode=t['operation'],gain=1,sampling=t,role='sampler',
                first_failure=None,rejected=0,missing=0,persistent_writes=0,
                membership_sha256='c'*64,readers=random,padding=0,
                batches={'2-single':mixed,'1-single':random+greedy-2*mixed})


def point():
    return dict(rows=[0,1],step=5,
                read=dict(valid=[1],random=[False,True,True],rows=3,columns=8,changed=1,
                          before='a'*64,after='a'*64,chosen='c'*64,restored=True,
                          source_positions=[10,20,30],counters=[10,0,30],state_indices=[4,5,6],
                          counter='d'*64,logits='b'*64))


class SamplingEvidence(unittest.TestCase):
    def test_non_random_and_discarded_untouched(self):
        x=point()
        self.assertEqual(ev.sample_values(x,False)['selected'],[1])
        for field,value in [('valid',[1,2]),('source_positions',[10,0,30]),
                            ('counters',[0,0,30]),('counters',[10,0,0]),('state_indices',[1,1,1]),
                            ('after','f'*64)]:
            changed=deepcopy(x)
            changed['read'][field]=value
            with self.assertRaises(ValueError):
                ev.sample_values(changed,False)

    def test_draws(self):
        x=point()
        x['read'].update(overrides=[0,1],full_draw=True,changed=4,divisor='7'*64,
                         reference='7'*64,probabilities='8'*64,quotient='9'*64,random_choices='f'*64)
        self.assertEqual(ev.sample_values(x,True)['changed'],4)
        for field,value in [('full_draw',False),('reference','0'*64),('changed',12),
                            ('overrides',[1,1]),('after','e'*64)]:
            changed=deepcopy(x)
            changed['read'][field]=value
            with self.assertRaises(ValueError):
                ev.sample_values(changed,True)

    def test_greedy_zero_write(self):
        on={r:counts(4,4,0,0) for r in (0,1)}
        off={r:counts(4,4,4,0) for r in (0,1)}
        self.assertEqual(ev.wave(off,on,micro=False,random=0,greedy=4)['changed'],0)
        off[1]['sampling']['changed']+=1
        with self.assertRaisesRegex(ValueError,'SAMPLING_DELTA'):
            ev.wave(off,on,micro=False,random=0,greedy=4)

    def test_require_both_ranks_and_real_mixed(self):
        before={r:counts(4,4,0,0) for r in (0,1)}
        after={r:counts(8,8,4,4) for r in (0,1)}
        with self.assertRaisesRegex(ValueError,'GROUP'):
            ev.wave({0:after[0]},before,micro=False,random=4,greedy=4)
        self.assertEqual(ev.wave(after,before,micro=False,random=4,greedy=4)['mixed'],4)
        after[1]=counts(8,8,4,0)
        with self.assertRaisesRegex(ValueError,'MEMBERSHIP'):
            ev.wave(after,before,micro=False,random=4,greedy=4)

    def test_versions_not_interchangeable(self):
        recipe=dict(name=ev.NAME,role='sampler',consumer=ev.CDF[0],mode=ev.CDF[1],
                    gain=ev.CDF[2],semantic_version=ev.CDF[3])
        self.assertFalse(ev.recipe_check(recipe))
        with self.assertRaises(ValueError):
            ev.recipe_check(dict(recipe,consumer=ev.EXP[0]))

    def test_request_seed_and_temperature(self):
        x=dict(tokens=[[11,33]],prompts=[[4]],sampling=dict(temperature=.8,seed=42,ignore_eos=True))
        self.assertEqual(ev.request(x),2)
        with self.assertRaises(ValueError):
            ev.request(x,greedy=True)
        x['sampling']['seed']=43
        with self.assertRaises(ValueError):
            ev.request(x)
