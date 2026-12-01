import unittest
from test_persistent_wave_review import sample
from experiments.q38_a2_full_20261201.review_lm_head_wave import review

def head_sample():
    d=sample();d.update(status='TWO_OWNER_ROW12_LM_HEAD_WEIGHT_EXAMPLE_COMPLETE_NOT_RELEASE_QUALIFICATION',mode='persistent_row12_lm_head_weight_example')
    for scope in d['scopes']:
        for r in scope['disable']['cleanup']['disable']:
            rank=r['worker']['rank'];v=r['response']['provider_state']
            v.update(named_variant='token_rows_10_11_12_half',target_token_ids=[10,11,12],local_rows=[10,11,12] if rank==0 else [],guard_reason=None if rank==0 else 'TARGET_VOCAB_ROWS_OWNED_BY_OTHER_RANK',derived_copy='SOURCE_AUDITED_NO_DERIVED_COPIES',failure=None,
                sampler_readers=[dict(request_id='actual',consumed=True,failed=False) for _ in range(4)])
            for x in v['readers']:x.update(consumed=rank==0,guard=rank==1)
            if rank==1:v.update(events=[],reader_observations=0)
    return d

class HeadReviewTests(unittest.TestCase):
    def test_proven_nonowner_is_guard_not_fake_injection(self):
        r=review(head_sample());self.assertEqual(r['status'],'PASSED',r);self.assertFalse(r['qualification_granted'])
        self.assertEqual([x['persistent_writes'] for x in r['summary']],[1,0,1,0])
    def test_missing_guard_reader_join_and_crossowner_are_rejected(self):
        for key in ('guard','reader','owner','write'):
            d=head_sample();v=d['scopes'][0]['disable']['cleanup']['disable'][1]['response']['provider_state']
            if key=='guard':v['guard_reason']=None
            elif key=='reader':v['sampler_readers'][0]['request_id']='other'
            elif key=='owner':v['owner']='other'
            else:v['events']=[dict(applied=1)]
            self.assertEqual(review(d)['status'],'NOT_PASSED',key)
