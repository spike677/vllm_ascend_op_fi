import copy
import unittest
from unittest.mock import patch
import test_kv_backend_binding as shared
from test_shared_contracts import pass_contract
from fault_injection.b3.kv_misdirect_binding import bind,check_bound,DEPENDENCIES
from fault_injection.b3.kv_misdirect_sources import collect


class KVMisdirectBindingTests(unittest.TestCase):
    def fixture(self,size):
        r,_=shared.KVBindingTests().runtime(size)
        for cid in DEPENDENCIES:pass_contract(r.contract_store,cid)
        r.contract_store.observe_failure('C21','NOT_OBSERVED')
        p=r.kv_backend_contracts;p.misdirect_refs,sources=collect();p.last_report['misdirect_sources']=sources
        r.exchange=lambda row:[dict(copy.deepcopy(row),rank=i) for i in r.group.members]
        proof=dict(sha256='d'*64,proofs=[dict(site='layer',frame=1,relation=x) for x in ('in_block','cross_block')])
        return r,proof

    def binding(self,r,proof):
        with patch('fault_injection.b3.kv_misdirect_binding.current'),\
             patch('fault_injection.b3.kv_misdirect_binding.backend_review',return_value={'io':{'sha256':'e'*64}}),\
             patch('fault_injection.b3.kv_misdirect_binding.review',return_value=proof):return bind(r)

    def test_all_rank_binding_and_dependency_invalidation(self):
        for size in (1,2,4,8):
            r,p=self.fixture(size);self.binding(r,p);check_bound(r)
            self.assertEqual(r.contract_store.bindings['C21']['status'],'PASS')
            r.contract_store.observe_failure('C18','changed')
            with self.assertRaisesRegex(ValueError,'DEPENDENCY'):check_bound(r)
            self.assertNotEqual(r.contract_store.bindings['C21']['status'],'PASS')
            self.assertEqual(r.contract_store.bindings['C20']['status'],'PASS')

    def test_missing_duplicate_refused_or_mismatched_rank_refuses(self):
        for exchange in (lambda row:[row],lambda row:[row,row],
                lambda row:[row,dict(row,rank=1,reason='REFUSED')],
                lambda row:[row,dict(row,rank=1,semantics='foreign')]):
            r,p=self.fixture(2);r.exchange=exchange
            with self.assertRaisesRegex(ValueError,'ALL_RANK'):self.binding(r,p)
            self.assertNotEqual(r.contract_store.bindings['C21']['status'],'PASS')

    def test_local_source_failure_still_exchanges_and_never_records(self):
        r,p=self.fixture(2);r.kv_backend_contracts.last_report['misdirect_sources']=[];rows=[]
        def exchange(row):rows.append(row);return [row,dict(row,rank=1)]
        r.exchange=exchange
        with self.assertRaisesRegex(ValueError,'ALL_RANK'):self.binding(r,p)
        self.assertEqual(len(rows),1);self.assertIn('SOURCE_CHANGED',rows[0]['reason'])
        self.assertNotEqual(r.contract_store.bindings['C21']['status'],'PASS')

    def test_replaced_function_rejected_without_other_contract_revocation(self):
        from fault_injection.b3 import kv_misdirect
        r,p=self.fixture(2);self.binding(r,p)
        with patch.object(kv_misdirect,'call',lambda *a:None):
            with self.assertRaises(ValueError):check_bound(r)
        self.assertNotEqual(r.contract_store.bindings['C21']['status'],'PASS')
        self.assertTrue(all(r.contract_store.bindings[c]['status']=='PASS' for c in DEPENDENCIES))

    def test_slot_ownership_dependency_is_bound_and_replacement_revokes_only_c21(self):
        from fault_injection.b3 import kv_slot_ownership
        for name in ('regions','overlaps','check'):
            with self.subTest(name=name):
                r,p=self.fixture(2);self.binding(r,p)
                sources=r.kv_backend_contracts.bound_misdirect_sources
                self.assertTrue(any(x['module'].endswith('.kv_slot_ownership') and x['name']==name for x in sources))
                with patch.object(kv_slot_ownership,name,lambda *a:None):
                    with self.assertRaises(ValueError):check_bound(r)
                self.assertNotEqual(r.contract_store.bindings['C21']['status'],'PASS')
                self.assertTrue(all(r.contract_store.bindings[c]['status']=='PASS' for c in DEPENDENCIES))
