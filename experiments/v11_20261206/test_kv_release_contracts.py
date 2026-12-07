import copy
import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from test_contract_topology import fixture
from test_kv_release_contract_protocol import fixture as tickets
from fault_injection.b3.kv_release_contract_monitor import KVReleaseMonitor,envelope
from fault_injection.b3.kv_release_contracts import ReleaseContracts,review,bind,check_bound
from fault_injection.b3.foundation_binding import ZERO


class ReleaseBindingTests(unittest.TestCase):
    def setUp(self):
        for p in (patch.dict(os.environ,{'DCAT_V11_HOST_ATTESTATION_KEY':'ed'*32}),
                patch('fault_injection.b3.kv_release_contracts.current')):
            p.start();self.addCleanup(p.stop)
        store=fixture(2);store.observe_failure('C20','NOT_OBSERVED')
        self.r=NS(owner=None,in_step=False,rank=0,boot_id=store.boot_id,group=NS(members=(0,1)),
            contract_store=store,audit=lambda:dict(recovery_required=False,**{k:0 for k in ZERO}))
        self.m=KVReleaseMonitor(0,(0,1),store.boot_id,lambda sources:None)
        self.r.kv_release_monitor=self.m;self.p=ReleaseContracts(self.r);self.r.kv_release_contracts=self.p
        self.r.exchange=lambda row:[row,dict(copy.deepcopy(row),rank=1)]

    def capture(self):
        self.p.begin('baseline');payload,rows=tickets((0,1));sources={'test':'sources'}
        self.m.receive('before_execute',envelope('e'*32,1,'before_execute',payload,sources,(0,1)))
        self.m.acknowledged('before_execute',payload,rows[0])
        self.m.receive('before_free',envelope('e'*32,2,'before_free',payload,sources,(0,1)))
        ack=self.m.acknowledged('before_free',payload,rows[0]);rows=[ack,dict(rows[1],boot_id='peer-boot')]
        after=dict(request_id=payload['request_id'],request_generation=payload['request_generation'],
            allocator_returned=True,free_payload=payload,acks=rows)
        self.m.receive('after_free',envelope('e'*32,3,'after_free',after,sources,(0,1)))
        return self.p.stop()

    def test_complete_release_binds_only_c20_and_engine_change_revokes(self):
        report=self.capture();self.assertEqual(len(review(report)['calls']),1)
        before=copy.deepcopy(self.r.contract_store.bindings);bind(self.r)
        self.assertEqual(self.r.contract_store.bindings['C20']['status'],'PASS')
        self.assertTrue(all(v==self.r.contract_store.bindings[k] for k,v in before.items() if k!='C20'))
        self.m.engine_id='f'*32
        with self.assertRaisesRegex(ValueError,'IDENTITY_CHANGED'):check_bound(self.r)
        self.assertNotEqual(self.r.contract_store.bindings['C20']['status'],'PASS')

    def test_missing_rank_and_different_release_proof_refuse(self):
        for mismatch in (False,True):
            self.setUp();self.capture()
            self.r.exchange=(lambda row:[row,dict(copy.deepcopy(row),rank=1,proof='other')]) if mismatch else (lambda row:[row])
            with self.assertRaisesRegex(ValueError,'ALL_RANK'):bind(self.r)
            self.assertNotEqual(self.r.contract_store.bindings['C20']['status'],'PASS')

    def test_inflight_capture_cannot_be_stopped(self):
        self.p.begin('baseline');payload,_=tickets((0,1))
        self.m.receive('before_execute',envelope('e'*32,1,'before_execute',payload,{},(0,1)))
        with self.assertRaisesRegex(ValueError,'INFLIGHT'):self.p.stop()


if __name__=='__main__':unittest.main()
