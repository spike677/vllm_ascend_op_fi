import types
import unittest
from pathlib import Path

import torch
from fault_injection.b3.capability_inventory import build_inventory, prerequisite_checks
from fault_injection.b3.environment import fingerprint
from fault_injection.b3.stack import StackAdapter

OLD = 'vllm_ascend.quantization.methods.w8a8_dynamic'
NEW = 'vllm_ascend.quantization.methods.w8a8.w8a8_dynamic'
NAME = 'AscendW8A8DynamicLinearMethod'


def unused_apply(self, *args, **kwargs):
    raise AssertionError('inventory must not execute the scheme')


def model(module=NEW, name=NAME, dtype=torch.int8):
    scheme = type(name, (), {'__module__': module, 'apply': unused_apply})()
    result = torch.nn.Module()
    result.config = types.SimpleNamespace(hidden_size=8)
    linear = torch.nn.Module()
    linear.register_parameter('weight', torch.nn.Parameter(
        torch.arange(16).reshape(4, 4).to(dtype), requires_grad=False))
    linear.quant_method = types.SimpleNamespace(quant_method=scheme)
    result.add_module('arbitrary_projection', linear)
    return result, linear, scheme


class W8A8InventoryVersionsTests(unittest.TestCase):
    def observe(self, module=NEW, **kwargs):
        root, linear, scheme = model(module, **kwargs)
        before = linear.weight.detach().clone()
        inventory = build_inventory(root, environment={'launch': {'enforce_eager': True}})
        self.assertTrue(torch.equal(before, linear.weight))
        self.assertFalse(root._forward_hooks)
        self.assertFalse(linear._forward_hooks)
        self.assertFalse(inventory['actual_forward_observed'])
        self.assertEqual(inventory['sha256'], fingerprint(
            {k: v for k, v in inventory.items() if k != 'sha256'}))
        return inventory

    def test_026_full_name_still_satisfies_model_prerequisite(self):
        inventory = self.observe(OLD)
        self.assertTrue(inventory['features']['w8a8']['value'])
        self.assertEqual(prerequisite_checks({'kind': 'quant'}, inventory)[0]['status'], 'PASS')

    def test_030_full_name_satisfies_same_model_prerequisite(self):
        inventory = self.observe()
        self.assertTrue(inventory['features']['w8a8']['value'])
        self.assertEqual(inventory['features']['w8a8']['evidence']['modules'], ['arbitrary_projection'])
        self.assertEqual(prerequisite_checks({'kind': 'weight', 'handler': 'weight_random'}, inventory)[0]['status'], 'PASS')

    def test_short_name_in_unknown_module_is_not_a_match(self):
        inventory = self.observe('unreviewed_plugin.quantization')
        self.assertEqual(prerequisite_checks({'kind': 'quant'}, inventory)[0]['reason'],
                         'MODEL_PREREQUISITE_UNKNOWN:w8a8')

    def test_related_class_in_known_module_is_not_a_match(self):
        inventory = self.observe(name=NAME + 'Proxy')
        self.assertEqual(inventory['features']['w8a8']['status'], 'unknown')

    def test_non_int8_weight_does_not_satisfy_prerequisite(self):
        for module in (OLD, NEW):
            with self.subTest(module=module):
                self.assertEqual(self.observe(module, dtype=torch.float32)['features']['w8a8']['status'], 'unknown')

    def test_missing_weight_does_not_satisfy_prerequisite(self):
        root, linear, _ = model()
        del linear.weight
        self.assertEqual(build_inventory(root)['features']['w8a8']['status'], 'unknown')

    def test_instance_wrapper_still_rejected(self):
        root, _, scheme = model()
        scheme.apply = lambda *args, **kwargs: None
        inventory = build_inventory(root)
        self.assertEqual(inventory['features']['w8a8']['status'], 'unknown')
        self.assertFalse(inventory['modules'][1]['quantization']['apply']['admissible'])

    def test_foreign_bound_apply_still_rejected(self):
        root, _, scheme = model()
        other = type(scheme)()
        scheme.apply = other.apply
        self.assertEqual(build_inventory(root)['features']['w8a8']['status'], 'unknown')

    def test_changed_inventory_fingerprint_still_rejected(self):
        inventory = self.observe()
        inventory['features']['w8a8']['evidence']['modules'].append('unobserved')
        with self.assertRaisesRegex(ValueError, 'MODEL_CAPABILITY_INVENTORY_SHA_MISMATCH'):
            prerequisite_checks({'kind': 'quant'}, inventory)

    def test_known_full_name_does_not_qualify_an_unreviewed_apply_source(self):
        inventory = self.observe()
        self.assertTrue(inventory['features']['w8a8']['value'])
        source = Path(inventory['modules'][1]['quantization']['apply']['source_path'])
        observation = StackAdapter().check_source('quant.dynamic', source)
        self.assertFalse(observation['admissible'])


if __name__ == '__main__':
    unittest.main()
