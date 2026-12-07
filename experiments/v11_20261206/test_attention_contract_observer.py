import sys
from types import SimpleNamespace as NS
import unittest

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from fault_injection.b3.attention_contract_observer import AttentionObserver


class Backend:
    key_cache = value_cache = None

    def __init__(self):
        self.calls = 0
        self.fail = False

    def forward_impl(self, query, key, value, output, attn_metadata):
        self.calls += 1
        if self.fail:
            raise RuntimeError('real attention failed')
        output.copy_(query + key + value)
        return output

    def forward(self, query, key, value, output, attn_metadata):
        return self.forward_impl(query, key, value, output, attn_metadata)


class ProductMode(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.writes = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func._schema.name == 'aten::copy_':
            self.writes += 1
        return func(*args, **(kwargs or {}))


class AttentionObserverTests(unittest.TestCase):
    def setup(self):
        obj = Backend()
        runner = NS(input_batch=NS(_req_ids=['r'], req_id_to_index={'r':0}))
        observer = AttentionObserver(torch.nn.Module(), runner, rank=0)
        observer.configure([('layer', obj, 'writer', obj.forward),
                            ('layer', obj, 'compute', obj.forward_impl)],
                           [str(torch.ops.aten.copy_.default._schema)])
        return obj, observer

    def run_case(self, opaque):
        obj, observer = self.setup()
        metadata = NS(num_actual_tokens=2, num_prefills=1, num_decodes=0,
                      seq_lens_list=[2], actual_seq_lengths_q=[2], causal=True)
        value = torch.arange(8, dtype=torch.bfloat16).reshape(2, 4)
        product = ProductMode()
        lib = torch.library.Library('dcat_attention_observer_test', 'FRAGMENT')
        try:
            lib.define('outer(Tensor x) -> Tensor')
            def implementation(x):
                # Like Runtime's real backend wrapper, install Consumption
                # inside the opaque operator before entering the original.
                with product:
                    return obj.forward(x, x, x, torch.empty_like(x), metadata)
            lib.impl('outer', implementation, 'CPU')
            with observer.scope('execute_model', (NS(num_scheduled_tokens={'r':2}),), {}):
                result = torch.ops.dcat_attention_observer_test.outer(value) if opaque else implementation(value)
                result.mul(2)  # real downstream consumer outside backend
        finally:
            lib._destroy()
        self.assertEqual(obj.calls, 1)
        self.assertEqual(product.writes, 1)
        self.assertEqual(observer.errors, [])
        self.assertTrue(torch.equal(result, value * 3))
        copies = [e for e in observer.events if e['kind']=='operator' and e['name']=='aten::copy_']
        self.assertEqual(len(copies), 1)
        self.assertTrue(copies[0]['actual_options_complete'])
        self.assertIsNotNone(copies[0]['attention_boundary'])
        consumers = [e for e in observer.events if e['kind']=='operator' and e['name']=='aten::mul']
        self.assertEqual(len(consumers), 1)
        self.assertIsNone(consumers[0]['attention_boundary'])
        self.assertEqual([e['boundary'] for e in observer.events if e['kind']=='attention_begin'], ['writer','compute'])
        self.assertIsNone(sys.getprofile())

    def test_visible_and_opaque_calls_preserve_product_modes_and_do_not_duplicate(self):
        self.run_case(False)
        self.run_case(True)

    def test_real_error_propagates_and_scopes_are_removed(self):
        obj, observer = self.setup()
        obj.fail = True
        value = torch.ones((2,4))
        with self.assertRaisesRegex(RuntimeError, 'real attention failed'):
            with observer.scope('execute_model', (NS(num_scheduled_tokens={'r':2}),), {}):
                obj.forward(value,value,value,value.clone(),None)
        self.assertEqual(obj.calls, 1)
        self.assertEqual(observer.calls.pending, {})
        self.assertEqual(observer.boundaries, [])
        self.assertIsNone(sys.getprofile())

    def test_existing_profiler_is_preserved(self):
        _, observer = self.setup()
        callback = lambda *args: None
        sys.setprofile(callback)
        try:
            with self.assertRaisesRegex(ValueError, 'FOREIGN_PROFILER'):
                with observer.scope('execute_model', (NS(num_scheduled_tokens={'r':2}),), {}):
                    self.fail('capture must refuse')
            self.assertIs(sys.getprofile(), callback)
        finally:
            sys.setprofile(None)


if __name__ == '__main__':
    unittest.main()
