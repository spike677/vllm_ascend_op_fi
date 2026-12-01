import copy,unittest
from test_persistent_wave_review import sample as scale_sample
from experiments.q38_a2_full_20261201.review_weight_body_wave import review


def sample():
    d=scale_sample();d.update(mode='persistent_row2_faulty_requant_example',status='TWO_OWNER_ROW2_FAULTY_REQUANT_EXAMPLE_COMPLETE_NOT_RELEASE_QUALIFICATION')
    for s in d['scopes']:
        for row in s['disable']['cleanup']['disable']:
            v=row['response']['provider_state']
            v.update(named_variant='weight_faulty_requant',derived_copy='SOURCE_AUDITED_SINGLE_NZ_BODY_AUXILIARIES_UNCHANGED',
                write_count_basis='persistent_region_writes',reader_count_basis='actual_qmm_calls',reserved_backup_bytes=256,
                physical_byte_proofs={n:dict(bytes=16,format=29 if n=='weight' else 2,includes_padding=True,before_sha256='a'*64,restored_sha256='a'*64)
                for n in ('weight','weight_scale','weight_offset','weight_scale_fp32')})
            for r in v['readers']:r.update(consumed_changed_body=True,scale_reader_proven=True)
        s['enable']=dict(ranks=copy.deepcopy(s['disable']['cleanup']['disable']))
        s['status']=dict(ranks=copy.deepcopy(s['disable']['cleanup']['disable']))
    return d


class WeightBodyReviewTests(unittest.TestCase):
    def test_full_allocation_proof_is_development_only(self):
        r=review(sample());self.assertTrue(r['passed'],r);self.assertFalse(r['qualification_granted'])
    def test_padding_auxiliary_consumer_owner_budget_refuse(self):
        for kind in ('padding','aux','consumer','owner','budget','variant','incomplete'):
            d=sample();v=d['scopes'][0]['disable']['cleanup']['disable'][0]['response']['provider_state']
            if kind=='padding':v['physical_byte_proofs']['weight']['restored_sha256']='b'*64
            elif kind=='aux':v['physical_byte_proofs'].pop('weight_scale_fp32')
            elif kind=='consumer':v['readers'][0]['consumed_changed_body']=False
            elif kind=='owner':v['owner']='other'
            elif kind=='budget':v['reserved_backup_bytes']=1
            elif kind=='variant':v['named_variant']='other'
            else:d['status']='STARTED'
            self.assertFalse(review(d)['passed'],kind)
