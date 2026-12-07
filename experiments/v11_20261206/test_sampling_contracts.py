import copy
import types
import unittest
from unittest.mock import patch

import torch

import test_sampling_contract_observer as observed
from test_contract_topology import fixture
from fault_injection.b3.sampling_contracts import SamplingContracts, NAME, ROLE, review, bind, check_bound, stream_protocol
from fault_injection.b3.foundation_binding import ZERO


def global_stream(): return observed.PRODUCER
def npu_stream_switch(stream): return None


class Runner:
    def __init__(self):
        self.sampler = torch.nn.Identity()
        self.input_batch = types.SimpleNamespace(_req_ids=['p'], req_id_to_index={'p': 0})
    def sample_tokens(self): pass


def runtime():
    store = fixture(2); store.observe_failure('C22', 'NOT_OBSERVED'); store.roles.pop(ROLE, None)
    runner = Runner(); r = types.SimpleNamespace(model=torch.nn.Module(), runner=runner, rank=0,
        boot_id=store.boot_id, owner=None, in_step=False, group=types.SimpleNamespace(members=(0, 1)),
        contract_store=store, target_cache={NAME: [('@runner.sampler', runner.sampler)]},
        audit=lambda: dict(recovery_required=False, **{k: 0 for k in ZERO}))
    for name in ('module_contracts', 'quant_contracts', 'parameter_contracts', 'logits_contracts', 'vision_contracts', 'rope_contracts'):
        setattr(r, name, types.SimpleNamespace(observer=None))
    r.sampling_contracts = SamplingContracts(r)
    r.exchange = lambda row: [row, dict(copy.deepcopy(row), rank=1)]
    return r


class SamplingContractTests(unittest.TestCase):
    def setUp(self):
        module = types.SimpleNamespace(random_sample=observed.random_sample, global_stream=global_stream, npu_stream_switch=npu_stream_switch)
        backend = (module, observed.random_sample, observed.Stream, lambda x: x.number, lambda: observed.CURRENT)
        for p in (patch('fault_injection.b3.sampling_contracts.current'), patch('fault_injection.b3.sampling_contracts.actual_backend', return_value=backend)):
            p.start(); self.addCleanup(p.stop)

    def capture(self, r):
        p = r.sampling_contracts; p.begin('baseline')
        with p.scope(types.SimpleNamespace(num_scheduled_tokens={'p': 3})): pass
        with p.sample_scope((), {}):
            observed.random_sample(torch.full((1, 16), 1/16, dtype=torch.float32), {0: torch.Generator().manual_seed(42)})
        return review(p.stop())

    def test_actual_complete_capture_binds_and_sampler_change_revokes(self):
        r = runtime(); self.capture(r); bind(r)
        self.assertEqual(r.contract_store.bindings['C22']['status'], 'PASS')
        r.runner.sampler = torch.nn.Identity()
        with self.assertRaisesRegex(ValueError, 'LIVE_OBJECT_CHANGED'): check_bound(r)
        self.assertNotEqual(r.contract_store.bindings['C22']['status'], 'PASS')
        self.assertNotIn(ROLE, r.contract_store.roles)

    def test_missing_rank_and_different_frame_never_bind(self):
        for mode in ('missing', 'frame'):
            r = runtime(); self.capture(r)
            r.exchange = (lambda row: [row]) if mode == 'missing' else (lambda row: [row, dict(copy.deepcopy(row), rank=1, frames='other')])
            with self.assertRaisesRegex(ValueError, 'ALL_RANK'): bind(r)
            self.assertNotEqual(r.contract_store.bindings['C22']['status'], 'PASS')

    def test_stream_protocol_cannot_omit_actual_wait(self):
        # This fake wait only increments a counter; it must not satisfy the
        # production stream protocol even though the callback sequence matches.
        with self.assertRaisesRegex(ValueError, 'STREAM_PROTOCOL_CHANGED'):
            stream_protocol(observed.Stream)


if __name__ == '__main__': unittest.main()
