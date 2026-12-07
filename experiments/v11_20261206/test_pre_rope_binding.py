import copy
import unittest
from unittest.mock import patch
import test_kv_backend_binding as shared
from test_shared_contracts import pass_contract
from fault_injection.b3.pre_rope_binding import bind,check_bound,DEPENDENCIES


class PreRopeBindingTests(unittest.TestCase):
    def fixture(self,size):
        r,_=shared.KVBindingTests().runtime(size)
        for cid in DEPENDENCIES:pass_contract(r.contract_store,cid)
        r.contract_store.observe_failure('C15','NOT_OBSERVED')
        p=r.kv_backend_contracts;p.pre_rope_refs=[];p.pre_rope_parents={};p.pre_rope_layouts={};p.pre_rope_caches={}
        p.last_report['pre_rope_sources']=[{'source_sha256':'a'*64}]
        r.exchange=lambda row:[dict(copy.deepcopy(row),rank=i) for i in r.group.members]
        return r,dict(sha256='d'*64,proofs=[dict(site='layer',frame=1,step=['r','g',0,3])])

    def context(self):
        from contextlib import ExitStack
        stack=ExitStack()
        for name,value in [('current',None),('backend_review',{'io':{'sha256':'e'*64}}),
                ('collect',([],[{'source_sha256':'a'*64}],{},{})),('check_objects',None)]:
            stack.enter_context(patch('fault_injection.b3.pre_rope_binding.'+name,return_value=value))
        return stack

    def binding(self,r,proof):
        with self.context(),patch('fault_injection.b3.pre_rope_binding.review',return_value=proof):return bind(r)

    def test_all_rank_binding_and_dependency_invalidation(self):
        for size in (1,2,4,8):
            r,p=self.fixture(size);self.binding(r,p)
            with self.context():check_bound(r)
            self.assertEqual(r.contract_store.bindings['C15']['status'],'PASS')
            r.contract_store.observe_failure('C18','changed')
            with self.context(),self.assertRaisesRegex(ValueError,'DEPENDENCY'):check_bound(r)
            self.assertNotEqual(r.contract_store.bindings['C15']['status'],'PASS')
            self.assertEqual(r.contract_store.bindings['C20']['status'],'PASS')

    def test_missing_duplicate_refused_or_mismatched_rank_refuses(self):
        for exchange in (lambda row:[row],lambda row:[row,row],
                lambda row:[row,dict(row,rank=1,reason='REFUSED')],
                lambda row:[row,dict(row,rank=1,semantics='foreign')]):
            r,p=self.fixture(2);r.exchange=exchange
            with self.assertRaisesRegex(ValueError,'ALL_RANK'):self.binding(r,p)
            self.assertNotEqual(r.contract_store.bindings['C15']['status'],'PASS')

    def test_local_failure_participates_and_records_no_binding(self):
        r,p=self.fixture(2);r.kv_backend_contracts.last_report['pre_rope_sources']=[];rows=[]
        def exchange(row):rows.append(row);return [row,dict(row,rank=1)]
        r.exchange=exchange
        with self.assertRaisesRegex(ValueError,'ALL_RANK'):self.binding(r,p)
        self.assertEqual(len(rows),1);self.assertIn('SOURCE_CHANGED',rows[0]['reason'])
        self.assertNotEqual(r.contract_store.bindings['C15']['status'],'PASS')

    def test_live_function_identity_change_revokes_only_c15(self):
        r,p=self.fixture(2);self.binding(r,p)
        r.kv_backend_contracts.bound_pre_rope_refs=[(object(),'forward',object(),None)]
        with self.context(),self.assertRaisesRegex(ValueError,'SOURCE_CHANGED'):check_bound(r)
        self.assertNotEqual(r.contract_store.bindings['C15']['status'],'PASS')
        self.assertTrue(all(r.contract_store.bindings[c]['status']=='PASS' for c in DEPENDENCIES))
