import unittest
import torch
from fault_injection.b3.parameter_storage_probe import private_roundtrip


class ParameterStorageProbeTests(unittest.TestCase):
    def test_private_physical_and_dense_roundtrip_never_writes_original(self):
        for dtype,dense in ((torch.int8,False),(torch.bfloat16,True),(torch.float32,True)):
            source=torch.arange(32,dtype=torch.float32).to(dtype).reshape(8,4)
            before=source.view(torch.uint8).clone();version=source._version
            result=private_roundtrip(source,dense=dense,budget=1024)
            self.assertTrue(torch.equal(before,source.view(torch.uint8)))
            self.assertEqual(version,source._version)
            self.assertNotEqual(result['private_changed_sha256'],result['private_recovery']['before_sha256'])
            self.assertFalse(result['live_parameter_mutation_recovery_tested'])

    def test_zero_original_and_dense_subregion(self):
        source=torch.zeros(8,4);region=source[2:4];before=source.clone()
        result=private_roundtrip(region,dense=True,budget=64)
        self.assertTrue(torch.equal(source,before))
        self.assertEqual(result['private_recovery']['bytes'],32)
        self.assertFalse(result['includes_padding'])

    def test_budget_rejection_precedes_any_original_write(self):
        source=torch.arange(100,dtype=torch.int8);before=source.clone()
        with self.assertRaisesRegex(ValueError,'BUDGET'):private_roundtrip(source,dense=False,budget=1)
        self.assertTrue(torch.equal(source,before))


if __name__=='__main__':unittest.main()
