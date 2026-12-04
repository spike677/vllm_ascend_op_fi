"""Exercise the actual registration trace route on CPU tensors, including NaN."""
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from tools.nonfinite_effect import validate


class RegistrationTraceTests(unittest.TestCase):
    def test_nonfinite_counts_boundary_and_cleanup_through_fixture(self):
        root=Path(__file__).resolve().parents[2]
        paths=[str(root/'experiments/blue_rows14_40_38_20261201'),
               str(root/'experiments/worker_core_v11_20261118')]
        class LogitsProcessor(torch.nn.Identity):pass
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__();self.logits=LogitsProcessor()
            def forward(self,x):return self.logits(x)
        stub=types.ModuleType('b2_fixture');stub.B2FixtureExtension=object
        lp=types.ModuleType('vllm.model_executor.layers.logits_processor');lp.LogitsProcessor=LogitsProcessor
        with patch.dict(sys.modules,{'b2_fixture':stub,'vllm.model_executor.layers.logits_processor':lp}),patch.object(sys,'path',paths+sys.path):
            spec=importlib.util.spec_from_file_location('registration_trace_fixture_test',Path(__file__).with_name('registration_fixture.py'))
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            rows=[]
            for rank in (0,1):
                worker=module.RegistrationFixture();worker.rank=rank
                worker.model_runner=types.SimpleNamespace(model=Model())
                authority=types.SimpleNamespace(authorize_operator=lambda op,a:True)
                worker._dcat_suite_test_authority=authority
                with patch('demoncat.runtime.vllm_ascend.worker_extension.deployment_authorization.authority_for',return_value=authority):
                    worker.rows_control('trace_start',dict(phase='fault',hash_only=True,nonfinite_evidence=True))
                    worker.model_runner.model(torch.tensor([[float('nan'),1.]]))
                    rows.append(worker.rows_control('trace_stop',{}))
                self.assertFalse(hasattr(worker,'_row_boundary_observer'))
                self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in worker.model_runner.model.modules()))
                with patch('demoncat.runtime.vllm_ascend.worker_extension.deployment_authorization.authority_for',return_value=None):
                    with self.assertRaises(PermissionError):worker.rows_control('trace_start',{})
                with self.assertRaisesRegex(ValueError,'ACTION_NOT_ALLOWED'):worker.rows_control('configure',{})
            self.assertEqual(validate(rows,ranks=2,steps=1),2)


if __name__=='__main__':unittest.main()
