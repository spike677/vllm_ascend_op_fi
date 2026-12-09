import hashlib
import json
from pathlib import Path
import tempfile
import types
from collections import namedtuple
import unittest
from unittest.mock import patch
import numpy as np
import torch
from worker_probe import LogitsCapture, V2ReadonlyExtension
import engine_probe


class Model(torch.nn.Module):
    def forward(self, x):
        return x + 1
    def compute_logits(self, x):
        return x.to(torch.bfloat16)


class Runner:
    def __init__(self):
        self.model = Model(); self.req_states = types.SimpleNamespace(req_id_to_index={'r': 7})
    def prepare_inputs(self, x):
        return types.SimpleNamespace(req_ids=['r'],num_reqs=1,idx_mapping_np=np.array([7]),
            num_scheduled_tokens=np.array([1]),query_start_loc_np=np.array([0,1]),num_tokens=1,num_draft_tokens=0)
    def execute_model(self, x):
        batch=self.prepare_inputs(x); self.execute_model_state=types.SimpleNamespace(input_batch=batch)
        return self.model(x)
    def sample_tokens(self, x):
        self.execute_model_state=None
        return self.model.compute_logits(x)


class ProbeTests(unittest.TestCase):
    def test_complete_bytes_no_output_rng_or_binding_change(self):
        r=Runner();x=torch.arange(8).reshape(1,8).float();baseline=r.sample_tokens(r.execute_model(x))
        rng=torch.get_rng_state().clone()
        with tempfile.TemporaryDirectory() as tmp:
            capture=LogitsCapture(r,0,Path(tmp)/'rank0');capture.install()
            actual=r.sample_tokens(r.execute_model(x));report=capture.remove()
            self.assertTrue(torch.equal(baseline,actual));self.assertTrue(torch.equal(rng,torch.get_rng_state()))
            e=report['events'][0];raw=(Path(tmp)/'rank0'/e['file']).read_bytes()
            self.assertEqual(raw,actual.view(torch.uint8).numpy().tobytes())
            self.assertEqual(hashlib.sha256(raw).hexdigest(),e['sha256'])
            self.assertEqual(e['rows']['request_to_state_slot'],{'r':7});self.assertTrue(report['removed'])
            self.assertFalse(any(n in vars(r) for n in ('execute_model','prepare_inputs','sample_tokens')))
            self.assertNotIn('compute_logits',vars(r.model))

    def test_foreign_binding_is_preserved_and_failed_removal_is_reported(self):
        r=Runner()
        with tempfile.TemporaryDirectory() as tmp:
            c=LogitsCapture(r,0,Path(tmp)/'rank0');c.install();foreign=lambda x:x;r.model.compute_logits=foreign
            report=c.remove();self.assertFalse(report['removed']);self.assertIs(r.model.compute_logits,foreign)

    def test_identity_without_legacy_worker_flag(self):
        worker=V2ReadonlyExtension();worker.rank=0;worker.model_runner=Runner()
        worker.model_runner.vllm_config=types.SimpleNamespace(model_config=types.SimpleNamespace(enforce_eager=True),
            cache_config=types.SimpleNamespace(enable_prefix_caching=False),speculative_config=None)
        with patch.dict('os.environ',{'DCAT_V2_READONLY_AUTHORITY':'determinism-and-survey-only'}), patch('importlib.metadata.version',return_value='test'):
            value=worker.v2_readonly('identity')
        self.assertFalse(value['use_v2_model_runner']);self.assertEqual(value['speculative_config'],'None')
        self.assertTrue(value['source_sha256']);self.assertNotIn('use_v2_model_runner',vars(worker))

    def test_native_namedtuple_state_field(self):
        from dcatpfi_contract_survey.readonly_v2_rows import field, request_rows
        r=Runner();batch=r.prepare_inputs(None);state=namedtuple('ExecuteModelState','input_batch hidden_states')(batch,None)
        self.assertIs(field(state,'input_batch'),batch)
        self.assertEqual(request_rows(r,field(state,'input_batch'))['status'],'OBSERVED')
        class Trap:
            @property
            def input_batch(self):raise AssertionError('must not invoke arbitrary property')
        self.assertIsNone(field(Trap(),'input_batch'))

    def test_engine_snapshot_does_not_consume_iterators(self):
        source=iter([1,2,3]); obj=types.SimpleNamespace(deferred_frees=[(1,[2])],processed_step_seq=2)
        result=engine_probe.snapshot(obj,(source,),{})
        self.assertEqual(list(source),[1,2,3]);self.assertEqual(result['deferred_frees'],1)


if __name__=='__main__': unittest.main()
