"""Same-object reopening must also work through the persistent host facade."""
import unittest
from unittest.mock import patch, Mock
import test_persistent_product_host as fixture
from demoncat.runtime.vllm_ascend.worker_extension import external_persistent_runtime as v2


class PersistentReopen(unittest.TestCase):
    def test_unsafe_reopen_preserves_evidence_and_never_resumes_ingress(self):
        for kind in ('bytes','resources','canary','owned','worker'):
            f=fixture.PersistentHostTests();f.setUp()
            try:
                c=f.client(2)
                with patch.object(v2,'create_persistent_provider',side_effect=f.resolve):
                    c.enable();c.disable();c.detach()
                old=c.clients;owner=c.identity;recovery=c.recovery
                if kind in ('bytes','resources','canary'):
                    c.recovery[dict(bytes='bytes_restored',resources='resources_zero',canary='canary_exact')[kind]]=False
                elif kind=='owned':c.clients[0]._uncertain=True
                else:
                    members=[dict(worker=dict(m)) for m in c.members]
                    members[1]['worker']['pid']='changed'
                    c.host.discover_workers=Mock(return_value=members)
                c._pause=Mock();c._canary=Mock();c.ingress.resume=Mock()
                with self.subTest(kind=kind),self.assertRaisesRegex(ValueError,'PREVIOUS_CYCLE|WORKER_IDENTITY_CHANGED'):
                    c.enable()
                self.assertIs(c.clients,old);self.assertIs(c.identity,owner);self.assertIs(c.recovery,recovery)
                self.assertFalse(c.bound);c._pause.assert_not_called();c._canary.assert_not_called();c.ingress.resume.assert_not_called()
            finally:f.doCleanups()

    def test_restored_same_owner_reopens_one_and_two_rank_groups(self):
        for size in (1,2):
            f=fixture.PersistentHostTests();f.setUp()
            try:
                c=f.client(size);owner=c.identity.owner;members=list(c.members)
                with patch.object(v2,'create_persistent_provider',side_effect=f.resolve):
                    for cycle in range(2):
                        with self.subTest(size=size,cycle=cycle):
                            c.enable()
                            with f.gate.request({'tokens':4}):pass
                            self.assertEqual(c.identity.owner,owner);self.assertEqual(c.members,members)
                            self.assertTrue(c.disable()['recovery']['restored'])
                            c.detach();self.assertTrue(f.gate.snapshot()['accepting'])
                            self.assertTrue(all(not w._demoncat_worker_fault_runtime._leases for w in f.workers))
                        f.providers={}
            finally:f.doCleanups()
