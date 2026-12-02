"""Installed code, inert registration and recovery equivalence after relocation."""
import ast
import inspect
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as N
from unittest.mock import patch

import torch
from demoncat.runtime.vllm_ascend.worker_extension.qwen38 import bootstrap, catalog, canary
from demoncat.runtime.vllm_ascend.worker_extension.qwen38.extension import configure_qwen38_bootstrap
from demoncat.runtime.vllm_ascend.worker_extension.deployment_authorization import configure_deployment_acceptance
from demoncat.runtime.vllm_ascend.worker_extension.external_persistent_runtime import ATTRIBUTE
from demoncat.runtime.vllm_ascend.worker_extension.persistent_cli_capabilities import NAMES


class PackagedQwen38(unittest.TestCase):
    def worker(self, rank=0):
        w = N(rank=rank, model_runner=N(model=N()))
        auth = configure_deployment_acceptance(w, source='BLUE_COMBINATION',
            authorize_operator=lambda principal, action: principal == 'trusted')
        return w, auth

    def test_all14_factories_and_transitive_local_modules_are_in_product(self):
        factories = catalog.persistent_factories()
        self.assertEqual(set(factories), set(NAMES))
        self.assertEqual(len(factories), 14)
        for name, factory in factories.items():
            self.assertTrue(factory.__module__.startswith(bootstrap.__package__ + '.'), name)
            for cls in factory.__mro__:
                if cls.__module__ == 'builtins': continue
                self.assertNotIn('experiments', Path(inspect.getsourcefile(cls)).parts)
        for p in Path(bootstrap.__file__).parent.glob('*.py'):
            for n in ast.walk(ast.parse(p.read_text())):
                if isinstance(n, ast.ImportFrom) and not n.level:
                    module = n.module or ''
                    self.assertFalse(module.startswith(('tools.', 'experiments.')), (p, module))
                    self.assertFalse(module in ('wave_quant', 'row38_product', 'kv_rows_product',
                        'shared_profile_control', 'external_persistent_product_probe'), (p, module))

    def test_trusted_bootstrap_registers14_without_constructing_or_enabling(self):
        for rank in (0, 1):
            w, auth = self.worker(rank)
            actual = dict(tp=2, eager=True, max_num_seqs=1)
            with patch('demoncat.runtime.vllm_ascend.worker_extension.deployment_acceptance.observe_deployment', return_value=actual):
                result = configure_qwen38_bootstrap(w, authority=auth, operator='trusted', options=dict(
                    mechanisms=list(catalog.persistent_factories()), censuses=[dict(rank=rank)],
                    canary_tokens=[1, 2], native_library=None, native_sha256=None))
            self.assertEqual(len(result['registrations']), 14)
            self.assertTrue(all(r['qualification_granted'] is False for r in result['registrations']))
            self.assertEqual(len(getattr(w, ATTRIBUTE)), 14)
            runtime = w._demoncat_worker_fault_runtime
            self.assertFalse(runtime._leases or runtime._tenants)
            for name in catalog.persistent_factories():
                self.assertEqual(bootstrap.control(w, 'select', dict(mechanism=name), operator='trusted')['mechanism'], name)
            self.assertIs(runtime, w._demoncat_worker_fault_runtime)
            with self.assertRaisesRegex(ValueError, 'ALREADY_BOUND'):
                bootstrap.bind(w, authority=auth, product_operator='trusted', persistent_operator='trusted')

    def test_rpc_cannot_create_trust_or_import_unregistered_code(self):
        w, auth = self.worker()
        with self.assertRaisesRegex(PermissionError, 'TRUSTED_BOOTSTRAP'):
            bootstrap.control(w, 'select', {'mechanism': 'external.any'}, operator='trusted')
        with self.assertRaisesRegex(PermissionError, 'NOT_AUTHORIZED'):
            bootstrap.bind(w, authority=auth, product_operator='untrusted', persistent_operator='trusted')
        self.assertFalse(hasattr(w, '_demoncat_worker_fault_runtime'))
        bootstrap.bind(w, authority=auth, product_operator='trusted', persistent_operator='trusted')
        with self.assertRaisesRegex(PermissionError, 'NOT_AUTHORIZED'):
            bootstrap.control(w, 'audit', {}, operator='untrusted')
        with self.assertRaisesRegex(ValueError, 'NOT_CONFIGURED'):
            bootstrap.control(w, 'select', {'mechanism': '__import__("evil")'}, operator='trusted')
        self.assertFalse(hasattr(w, ATTRIBUTE))

    def test_canary_matches_previous_trace_bytes_and_probabilities(self):
        from row38_product import RowsExtension
        class LogitsProcessor(torch.nn.Module):
            def forward(self, x): return x + 1
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.processor = LogitsProcessor()
            def forward(self, x): return self.processor(x) * 2
        module = N(LogitsProcessor=LogitsProcessor)
        with patch.dict(sys.modules, {'vllm.model_executor.layers.logits_processor': module}):
            outputs = []
            for old in (True, False):
                model = Model(); w = N(rank=0, model_runner=N(model=model))
                fn = (lambda a, p: RowsExtension.rows_control(w, a, p)) if old else (lambda a, p: canary.trace(w, a, p))
                fn('trace_start', dict(phase='normal', extra_token_ids=[10, 11, 12]))
                for i in range(4): model(torch.arange(32, dtype=torch.float32).reshape(1, -1) + i)
                outputs.append(fn('trace_stop', {}))
                self.assertFalse(model._forward_hooks or model.processor._forward_hooks)
            self.assertEqual(outputs[0], outputs[1])


if __name__ == '__main__': unittest.main()
