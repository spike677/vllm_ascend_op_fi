import copy,json,math,unittest
from kv_effect_evidence import json_observation,completed_fault_request,completion_snapshot
from types import SimpleNamespace as NS

class EffectEvidenceTests(unittest.TestCase):
    def test_nonfinite_is_null_plus_explicit_kind_never_zero(self):
        source={'values':[float('nan'),float('inf'),float('-inf'),1.25]}
        result=json_observation(source);json.dumps(result,allow_nan=False)
        self.assertEqual(result['values'],[None,None,None,1.25]);self.assertTrue(math.isnan(source['values'][0]))
        self.assertEqual([x['kind'] for x in result['nonfinite_numeric_fields']],['nan','positive_inf','negative_inf'])
        self.assertEqual(json_observation({'v':1.25}),{'v':1.25})

    def test_completion_requires_both_ranks_same_owner_generation_and_real_end(self):
        proofs=[dict(rank=r,owner='owner',provider_owner_join=True,request_id='req',request_generation='gen',before_free=True,request_status='FINISHED_LENGTH_CAPPED',tickets=0,leases=0,inflight=0,bytes_restored=True) for r in [0,1]]
        traces=[dict(rank=r,hidden=[[dict(finite=False)] for _ in range(16)],logits=[[dict(finite=False)] for _ in range(16)]) for r in [0,1]]
        self.assertEqual(completed_fault_request(proofs,traces,'owner'),'req')
        for key,value in [('rank',0),('owner','other'),('request_generation','stale'),('request_id','other'),('before_free',False),('request_status','RUNNING'),('leases',1),('tickets',1),('inflight',1),('bytes_restored',False)]:
            broken=copy.deepcopy(proofs);broken[1][key]=value
            with self.subTest(key=key),self.assertRaises(RuntimeError):completed_fault_request(broken,traces,'owner')
        bad=copy.deepcopy(traces);bad[1]['logits'].pop()
        with self.assertRaises(RuntimeError):completed_fault_request(proofs,bad,'owner')

    def test_public_owner_joins_distinct_provider_owner_through_actual_lease(self):
        p=NS(_ticket=('private-token',7),current_request='req',inside=0,regions=NS(leases=NS(count=lambda:0),entries={}))
        lease=NS(provider=p,owner='public-owner',native_owner='private-token',generation=7)
        w=NS(rank=0,_v2_active_kv_provider=p,_v2_page_tickets={},_v2_kv_notice=dict(request_id='req',request_generation='gen',request_status='FINISHED_LENGTH_CAPPED',before_free=True),_demoncat_worker_fault_runtime=NS(_leases={'mechanism':lease}))
        result=completion_snapshot(w,'public-owner');self.assertEqual(result['owner'],'public-owner');self.assertTrue(result['provider_owner_join'])
        self.assertNotIn('private-token',str(result))
        with self.assertRaisesRegex(RuntimeError,'PUBLIC_OWNER'):completion_snapshot(w,'other')
        p._ticket=('stale-token',7)
        with self.assertRaisesRegex(RuntimeError,'PROVIDER_OWNER'):completion_snapshot(w,'public-owner')

if __name__=='__main__':unittest.main()
