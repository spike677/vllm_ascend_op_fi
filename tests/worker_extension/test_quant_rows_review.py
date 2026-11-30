"""All-rank review regressions; no device or model required."""
import copy
import importlib.util
from pathlib import Path
import unittest

path=Path(__file__).resolve().parents[2]/'experiments/worker_core_v11_20261118/review_quant_rows31_34.py'
spec=importlib.util.spec_from_file_location('quant_review',path)
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)


def document():
    coverage=dict(observed=1,eligible=1,attempted=1,applied=1,changed=1,consumed=1,restored=1,failed=0)
    call=dict(changed=1,consumed=True,restored=True,parameter_sha256_before={'w':'abc'},parameter_sha256_after={'w':'abc'},
              consumer_operator='npu::swiglu',mse=1.,relative_max_error=.0004)
    scopes=[]
    for owner in ('owner0','owner1'):
        requests=[]
        for phase in ('normal','fault','off','health'):
            ranks={}
            for rank in (0,1):
                obs=dict(phase=phase,coverage=coverage,output='changed' if phase=='fault' else 'normal',
                         resources=dict(leases=0,hooks=0,inflight=0),bytes_restored=True,all_finite=True,
                         quant_rows_effect=dict(observed=1,eligible=1,calls=[call],ineligible_groups=[]))
                ranks[str(rank)]=dict(owner=owner,worker={'rank':rank},proof=copy.deepcopy(obs))
            requests.append(dict(phase=phase,result={'ranks':ranks},text='same',logprobs=phase=='fault'))
        scopes.append(dict(owner=owner,requests=requests,negative_missing_permit=[{'can_prepare':False} for _ in (0,1)],
            negative_missing_permit_creation=[dict(rank=x,prepare={'status':'REJECTED'},detach={'status':'DETACHED'},snapshot={'ticket':None}) for x in (0,1)],
            negative_extra_advance='GROUP_PHASES_EXHAUSTED',cleanup=[dict(rank=x,permit_remaining=False,runtime_leases=0,runtime_tenants=0) for x in (0,1)]))
    return dict(tp=2,status='PUBLIC_TWO_SCOPES_COMPLETED_PENDING_INDEPENDENT_REVIEW',actual_model_inventory=[{'rank':0},{'rank':1}],scopes=scopes)


class RankReview(unittest.TestCase):
    def test_both_ranks_reviewed(self):
        result=r.review_multirank(document(),b'fixture')
        self.assertEqual(result['status'],'PASSED');self.assertEqual([x['rank'] for x in result['rank_reviews']],[0,1])
    def test_rank_zero_failure_not_overwritten_by_rank_one(self):
        doc=document();doc['scopes'][0]['requests'][1]['result']['ranks']['0']['proof']['coverage']['failed']=1
        self.assertEqual(r.review_multirank(doc,b'fixture')['status'],'NOT_PASSED')
    def test_wrong_rank_owner_refuses(self):
        doc=document();doc['scopes'][0]['requests'][0]['result']['ranks']['1']['owner']='other'
        self.assertIn('RANK_OWNER_IDENTITY_MISMATCH',r.review_multirank(doc,b'fixture')['issues'])
    def test_missing_rank_refuses(self):
        doc=document();del doc['scopes'][0]['requests'][0]['result']['ranks']['1']
        self.assertEqual(r.review_multirank(doc,b'fixture')['status'],'NOT_PASSED')
    def test_one_rank_error_threshold_refuses(self):
        doc=document();doc['scopes'][0]['requests'][1]['result']['ranks']['1']['proof']['quant_rows_effect']['calls'][0]['relative_max_error']=.0011
        self.assertEqual(r.review_multirank(doc,b'fixture')['status'],'NOT_PASSED')

if __name__=='__main__':unittest.main()
