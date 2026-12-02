"""Same-owner renewal preserves the Worker client's one-prepare safety guard."""
import unittest
from copy import deepcopy
from unittest.mock import Mock
from demoncat.runtime.vllm_ascend.worker_extension.product_host import ProductClient
from demoncat.runtime.vllm_ascend.worker_extension.host import WorkerFaultClient, HostAdapter
from demoncat.runtime.vllm_ascend.worker_extension.config import FaultConfig
from test_product_review import receipt


class Reopen(unittest.TestCase):
    def client(self):
        c=ProductClient(Mock(),FaultConfig(18,'api_half'),profile='norm',operator='trusted',run_canary=Mock(),drain=Mock())
        c.members=[dict(rank=r) for r in (0,1)]
        c.clients=[WorkerFaultClient(HostAdapter(c.executor),c.config,_group_identity=c.identity) for _ in c.members]
        for child in c.clients:child._prepare_started=True
        c.recovery=dict(bytes_restored=True,resources_zero=True,canary_exact=True,restored=True)
        c.cleanup_evidence=deepcopy(receipt()['scopes'][0]['disable']['cleanup'])
        c.requests=[dict(request_id='previous')];c.cursor=99;c.baseline=['old'];c.canary_evidence={'before':'old'};c.registration='old'
        c.host.discover_workers=Mock(return_value=[dict(worker=m) for m in c.members])
        c._enable=Mock(return_value={'enabled':True})
        return c

    def test_successful_close_renews_children_not_owner_or_guard(self):
        c=self.client();old=list(c.clients);identity=c.identity;prior=c.status()
        self.assertIn('NEW_CLIENT_REQUIRED_AFTER_PREPARE_ATTEMPT',str(old[0].prepare()))
        self.assertEqual(c.enable(),{'enabled':True})
        self.assertIs(c.identity,identity)
        self.assertTrue(all(new is not previous and new.owner==identity.owner and not new._prepare_started
                            for new,previous in zip(c.clients,old)))
        self.assertTrue(all(child._prepare_started for child in old))
        self.assertEqual((c.cursor,c.requests),(0,[]))
        self.assertIsNone(c.registration);self.assertIsNone(c.canary_evidence);self.assertIsNone(c.recovery)
        self.assertEqual(prior['requests'],[dict(request_id='previous')]);self.assertTrue(prior['recovery']['restored'])

    def test_incomplete_restore_or_retained_owner_never_renews(self):
        for kind in ('bytes','resources','canary','cleanup','owned','pending'):
            c=self.client();old=c.clients
            if kind=='bytes':c.recovery['bytes_restored']=False
            elif kind=='resources':c.recovery['resources_zero']=False
            elif kind=='canary':c.recovery['canary_exact']=False
            elif kind=='cleanup':c.cleanup_evidence['unregister'][0]['response']['provider_state']['leases']=1
            elif kind=='owned':c.clients[0]._uncertain=True
            else:c._enable_failure_pending=True
            with self.subTest(kind=kind),self.assertRaisesRegex(ValueError,'PREVIOUS_CYCLE'):c.enable()
            self.assertIs(c.clients,old);self.assertEqual(c.cursor,99);c._enable.assert_not_called()

    def test_worker_drift_refuses_before_mutating_previous_evidence(self):
        c=self.client();old=c.clients
        c.host.discover_workers.return_value=[dict(worker=dict(rank=0)),dict(worker=dict(rank=1,pid=123))]
        with self.assertRaisesRegex(ValueError,'WORKER_IDENTITY_CHANGED'):c.enable()
        self.assertIs(c.clients,old);self.assertTrue(c.recovery['restored']);c._enable.assert_not_called()

    def test_missing_detach_or_active_cycle_is_not_renewed(self):
        for field in ('bound','enabled'):
            c=self.client();setattr(c,field,True);old=c.clients
            with self.subTest(field=field),self.assertRaisesRegex(ValueError,'NEW_ATTACHMENT_REQUIRED'):c.enable()
            self.assertIs(c.clients,old);c._enable.assert_not_called()
