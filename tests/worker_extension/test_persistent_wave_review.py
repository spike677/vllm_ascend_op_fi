import copy,unittest
from test_persistent_example_review import receipt
from experiments.q38_a2_full_20261201.review_persistent_wave import review


def sample():
    data=receipt();data.update(mode='persistent_row21_param_perturb_example',status='TWO_OWNER_ROW21_PARAM_PERTURB_EXAMPLE_COMPLETE_NOT_RELEASE_QUALIFICATION')
    for s in data['scopes']:
        rows=[dict(rank=r,all_finite=True,output={k:[[dict(finite=True,sha256='a'*64)] for _ in range(4)] for k in ('hidden','logits')}) for r in (0,1)]
        s.update(baseline=rows,off=copy.deepcopy(rows),health=copy.deepcopy(rows),warmup=[rows,rows],fault_hidden_changed=True,fault_hidden=[dict(changed=True)])
        for r in s['disable']['cleanup']['disable']:
            v=r['response']['provider_state'];v.update(owner='rank-local-nonce-'+str(r['worker']['rank']),generation=1,named_variant='scale_add_0p001',reserved_backup_bytes=24)
            for x in v['readers']:x.update(input_before_sha256='a'*64,input_after_sha256='b'*64,paired_output={'changed_elements':2})
        for r in s['disable']['cleanup']['disable']:
            ticket=dict(owner=s['owner'],worker=r['worker'],generation=1)
            r['ticket']=ticket;r['response']['ticket']=ticket
        s['enable']=dict(ranks=copy.deepcopy(s['disable']['cleanup']['disable']))
        s['status']=dict(ranks=copy.deepcopy(s['disable']['cleanup']['disable']))
    return data


class PersistentWaveReview(unittest.TestCase):
    def test_complete_development_never_qualifies(self):
        r=review(sample());self.assertTrue(r['passed'],r);self.assertFalse(r['qualification_granted'])
    def test_receipt_missing_pairstep_identity_restore_fail(self):
        for kind in ('pair','step','owner','restore','finite','variant'):
            d=sample();s=d['scopes'][0];v=s['disable']['cleanup']['disable'][0]['response']['provider_state']
            if kind=='pair':v['readers'][0]['paired_output']={}
            elif kind=='step':v['readers'].pop()
            elif kind=='owner':v['owner']='other'
            elif kind=='restore':s['off']=[]
            elif kind=='finite':s['baseline'][0]['output']['logits'][0][0]['finite']=False
            else:v['named_variant']='other'
            self.assertFalse(review(d)['passed'],kind)
