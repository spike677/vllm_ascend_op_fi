"""Verify the blue scope using real binding reports and simulated TP peers."""
import json
from copy import deepcopy
import unittest
import torch

from test_vocabulary_service75 import (layout, local_tp, Runner, Binding, Q4Vocabulary,
    V41Vocabulary, VOCAB, VOCAB_NAME, stamp, describe, SITE)
import vocabulary_trial75 as review


def replay(micro):
    """Exercise the real primitive on small backing arrays. Expand metadata only."""
    ids=(0,1)
    heads,_=layout(ids)
    size,width=review.dimensions(micro)
    waves=[{},{}]
    final={}
    for i,head in heads.items():
        # This CPU test uses 16 rows per rank, with the same three target IDs.
        head.weight=torch.arange(16*width,dtype=torch.float32).reshape(16,width).bfloat16()
        with local_tp(ids,i):
            runner=Runner(head,ids,i)
            binding=Binding(runner,head,V41Vocabulary if micro else Q4Vocabulary,None,
                            measure=True,role=VOCAB)
            for phase in ('drained','applied'):
                binding.step(phase,stamp('enable'),VOCAB_NAME)
            for j in range(2):
                runner.sample(torch.ones(2,width,dtype=torch.bfloat16),runner.input_batch)
                waves[j][i]=binding.snapshot()
            binding.step('drained',stamp('disable'),VOCAB_NAME)
            final[i]=binding.step('applied',stamp('disable'),VOCAB_NAME)['final']
    for views in [*waves,final]:
        for rank,r in views.items():
            p=r['vocabulary']['partition']
            p.update(org_vocab_size=size,vocab_size=size,org_vocab_size_padded=size,
                     vocab_size_padded=size,weight_rows=size//2)
            lo,hi=rank*size//2,(rank+1)*size//2
            p['shard']=dict(org_vocab_start_index=lo,org_vocab_end_index=hi,
                            padded_org_vocab_start_index=lo,padded_org_vocab_end_index=hi,
                            added_vocab_start_index=size,added_vocab_end_index=size,
                            padded_added_vocab_start_index=size,padded_added_vocab_end_index=size)
    def wire(v):
        return {k:json.loads(json.dumps(r)) for k,r in v.items()}
    return wire(waves[0]),wire(waves[1]),wire(final)


class VocabularyProof(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.traces={m:replay(m) for m in (False,True)}

    def test_two_calls_and_recovery(self):
        for m,(first,last,final) in self.traces.items():
            recipe=describe(VOCAB_NAME,'v41' if m else 'q4',SITE)
            proof=review.wave(first,{0:{},1:{}},micro=m)
            self.assertTrue(proof['verified'])
            self.assertEqual(review.wave(last,first,micro=m)['by_rank'][1]['hits'],0)
            for rank,r in final.items():
                review.recovery(r,rank,m)
                review.samples(recipe,r['examples'],r['physical_recovery'],rank)

    def test_forged_or_stale_observation(self):
        first,last,_=self.traces[False]
        for key in ('stale','missing','rank','wrong_owner','shard','remote_write','extra_hit','membership',
                    'lost_collision','remote_read','unconsumed','unchanged_codes'):
            bad=deepcopy(last)
            with self.subTest(key=key),self.assertRaises(ValueError):
                if key=='stale': bad=first
                if key=='missing': del bad[1]
                if key=='rank': bad[1]['vocabulary']['rank']=0
                if key=='wrong_owner': bad[0]['vocabulary']['owner']=1
                if key=='shard': bad[0]['vocabulary']['partition']['weight_rows']-=1
                if key=='remote_write': bad[1]['persistent_writes']=1
                if key=='extra_hit': bad[1]['attempts']['hits']+=1
                if key=='membership': bad[1]['membership_sha256']='c'*64
                if key=='lost_collision': bad[0]['vocabulary']['patch']['equal_rows']=[]
                if key=='remote_read': bad[1]['vocabulary']['output_rows']-=1
                if key=='unconsumed': bad[0]['attempts']['consumed']-=1
                if key=='unchanged_codes':
                    p=bad[0]['vocabulary']['patch']
                    p['fault_codes']=p['codes']
                review.wave(bad,first,micro=False)

    def test_padded_original_shard_is_not_added_vocab(self):
        for i in (0,1):
            correct=deepcopy(self.traces[False][2][i]['vocabulary']['partition'])
            review.partition(correct,i,False)
            correct['shard']['padded_org_vocab_start_index']=248320
            with self.assertRaisesRegex(ValueError,'VOCAB_ACTUAL_PARTITION'):
                review.partition(correct,i,False)

    def test_snapshot_scope(self):
        for i in (0,1):
            wrong=deepcopy(self.traces[True][2][i])
            wrong['physical_recovery']=self.traces[True][2][1-i]['physical_recovery']
            with self.assertRaises(ValueError):
                review.recovery(wrong,i,True)
        wrong=deepcopy(self.traces[False][2][0])
        wrong['physical_recovery'][0]['restored_sha256']='0'*64
        with self.assertRaises(ValueError):
            review.recovery(wrong,0,False)

    def test_sample_not_valid(self):
        recipe=describe(VOCAB_NAME,'q4',SITE)
        for key in ('position','columns','ownership'):
            r=deepcopy(self.traces[False][2][0])
            fact=r['examples']['2']['read']
            if key=='position': fact['valid']=[1,1]
            if key=='columns': fact['columns'][0][0]+=1
            if key=='ownership': fact['owner']=False
            with self.assertRaises(ValueError):
                review.samples(recipe,r['examples'],r['physical_recovery'],0)
