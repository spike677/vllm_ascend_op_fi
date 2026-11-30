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
    def test_second_owner_on_restarted_worker_refuses(self):
        doc=document();doc['scopes'][1]['requests'][0]['result']['ranks']['1']['worker']['pid']=123
        self.assertIn('SAME_WORKERS_ACROSS_OWNERS_UNPROVEN',r.review_multirank(doc,b'fixture')['issues'])
    def test_wrong_rank_owner_refuses(self):
        doc=document();doc['scopes'][0]['requests'][0]['result']['ranks']['1']['owner']='other'
        self.assertIn('RANK_OWNER_IDENTITY_MISMATCH',r.review_multirank(doc,b'fixture')['issues'])
    def test_missing_rank_refuses(self):
        doc=document();del doc['scopes'][0]['requests'][0]['result']['ranks']['1']
        self.assertEqual(r.review_multirank(doc,b'fixture')['status'],'NOT_PASSED')
    def test_one_rank_error_threshold_refuses(self):
        doc=document();doc['scopes'][0]['requests'][1]['result']['ranks']['1']['proof']['quant_rows_effect']['calls'][0]['relative_max_error']=.0011
        self.assertEqual(r.review_multirank(doc,b'fixture')['status'],'NOT_PASSED')


class NegativeRankReview(unittest.TestCase):
    def fixture(self):
        ranks=[]
        for rank in (0,1):
            ranks.append(dict(rank=rank,coverage=dict(observed=1,eligible=0,attempted=0,applied=0,changed=0,consumed=0,restored=0,failed=0),
                quant_rows_effect=dict(calls=[],ineligible_groups=[dict(reason='TOKEN_COUNT_NOT_MATCHED',observed=1)]),resources=dict(leases=0,hooks=0,inflight=0)))
        outputs=[[dict(finite=True,sha256=str(i)) for i in range(8)] for _ in (0,1)]
        scopes=[]
        for owner in ('a','b'):
            scopes.append(dict(owner=owner,members=[dict(rank=x,pid=x+10) for x in (0,1)],status={'requests':[{'ranks':copy.deepcopy(ranks)}]},
                baseline_outputs=outputs,enabled_outputs=outputs,health_outputs=outputs,
                baseline={'logprobs':[]},user_request={'logprobs':[]},health={'logprobs':[]},disable={'recovery':{'restored':True}},
                cleanup=[dict(leases=0,owners=0,bindings=0,permit_remaining=False) for _ in (0,1)]))
        return dict(tp=2,status='PRODUCT_NONMATCHING_TWO_SCOPES_PASSED',prompt_token_ids=[1]*200,
            quant_options=[dict(options={'token_count':201}) for _ in (0,1)],scopes=scopes,
            observer_cleanup=[dict(readonly_hooks=0) for _ in (0,1)],mechanism='34.shape_splitk_cast',source_manifest_sha256='fixture')
    def test_nonmatching_two_rank_two_owner_proof(self):
        self.assertEqual(r.review_nonmatching(self.fixture(),b'fixture')['status'],'NEGATIVE_CASE_PASSED')
    def test_nonmatching_restarted_worker_refuses(self):
        doc=self.fixture();doc['scopes'][1]['members'][1]['pid']=99
        self.assertEqual(r.review_nonmatching(doc,b'fixture')['status'],'NOT_PASSED')

if __name__=='__main__':unittest.main()
