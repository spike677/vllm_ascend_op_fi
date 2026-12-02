"""Same-object reopening must also work through the persistent host facade."""
import unittest
from unittest.mock import patch
import test_persistent_product_host as fixture
from demoncat.runtime.vllm_ascend.worker_extension import external_persistent_runtime as v2


class PersistentReopen(unittest.TestCase):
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
