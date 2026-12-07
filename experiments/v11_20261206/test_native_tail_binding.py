import copy
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from test_contract_topology import fixture as store_fixture
from test_shared_contracts import pass_contract
from test_kv_head_contract import fixture as head_fixture
from fault_injection.b3.native_tail_binding import bind,check_bound,CONTRACTS
from fault_injection.b3.entry_contract_catalog import REGISTRY
from fault_injection.b3.foundation_binding import ZERO


class NativeTailBindingTests(unittest.TestCase):
    def runtime(self,size):
        store=store_fixture(size)
        pass_contract(store,'C20')
        for cid in CONTRACTS:store.observe_failure(cid,'NOT_OBSERVED')
        hs=head_fixture(tuple(range(size)),4)
        proof=dict(sha256='a'*64,heads={'layer':hs[0]},io=dict(engine_proof_sha256='b'*64,calls=[dict(site='layer',step=['r','gen',3,1])]))
        p=NS(last_report=dict(phase='baseline',rank=0,members=list(range(size)),sha256='c'*64),
            layouts={'layer':{}},role_sites={'attention.full_attention_backend':['layer']},sources={'layer':[]},
            refs=[],table_sources=[],route_sources={'layer':{}},head_sources={'layer':{}},fact_objects=[],table_objects=[],cache_objects=[],check_current=lambda **kw:None)
        obj=object()
        r=NS(kv_backend_contracts=NS(),native_tail_contracts=p,contract_store=store,owner=None,in_step=False,rank=0,boot_id=store.boot_id,
            group=NS(members=tuple(range(size))),modules={'layer':obj},target_cache={n:[('layer',obj)] for n,x in REGISTRY['recipes'].items() if 'C31' in x['required_contract_ids']},
            kv_release_contracts=NS(last_report={}),audit=lambda:dict(recovery_required=False,**{k:0 for k in ZERO}))
        r.exchange=lambda row:[dict(copy.deepcopy(row),rank=i,heads={'layer':hs[i]}) for i in r.group.members]
        return r,proof

    def test_all_rank_bind_and_live_change_revokes_only_related_contracts(self):
        for size in (1,2,4,8):
            r,p=self.runtime(size);release=copy.deepcopy(r.contract_store.bindings['C20'])
            with patch('fault_injection.b3.native_tail_binding.current'),patch('fault_injection.b3.native_tail_binding.review',return_value=p):bind(r)
            self.assertTrue(all(r.contract_store.bindings[c]['status']=='PASS' for c in CONTRACTS))
            self.assertEqual(r.contract_store.bindings['C20'],release)
            def changed(**kw):raise ValueError('changed')
            r.native_tail_contracts.check_current=changed
            with self.assertRaisesRegex(ValueError,'changed'):check_bound(r)
            self.assertTrue(all(r.contract_store.bindings[c]['status']!='PASS' for c in CONTRACTS))
            self.assertEqual(r.contract_store.bindings['C20'],release)

    def test_missing_or_refused_rank_never_partially_records(self):
        for exchange in (lambda row:[row],lambda row:[row,row],lambda row:[row,dict(row,rank=1,reason='REFUSED')],
                         lambda row:[row,dict(row,rank=1,steps='foreign')]):
            r,p=self.runtime(2);r.exchange=exchange
            with patch('fault_injection.b3.native_tail_binding.current'),patch('fault_injection.b3.native_tail_binding.review',return_value=p):
                with self.assertRaisesRegex(ValueError,'ALL_RANK'):bind(r)
            self.assertTrue(all(r.contract_store.bindings[c]['status']!='PASS' for c in CONTRACTS))

    def test_local_review_failure_still_participates_in_all_rank_exchange(self):
        r,p=self.runtime(2);called=[]
        def exchange(row):called.append(row);return [row,dict(row,rank=1)]
        r.exchange=exchange
        with patch('fault_injection.b3.native_tail_binding.current'),patch('fault_injection.b3.native_tail_binding.review',side_effect=ValueError('LOCAL_REVIEW_FAILED')):
            with self.assertRaisesRegex(ValueError,'ALL_RANK'):bind(r)
        self.assertEqual(len(called),1);self.assertEqual(called[0]['reason'],'LOCAL_REVIEW_FAILED')
