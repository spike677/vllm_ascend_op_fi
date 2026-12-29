"""CPU fixtures for expert version evidence and the live AllGather call contract."""
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from fault_injection.b3 import service_expert_binding as grouped, service_moe as moe
import test_combined_session as combo


class Router:
    eplb_state = None
    def _select_experts(self, hidden_states, router_logits, topk_indices_dtype=None, *, input_ids=None):
        raise AssertionError('discovery called selector')

    def _compute_routing(self, hidden_states, router_logits, indices_type, *, input_ids=None):
        raise AssertionError('discovery called routing')


class Scheme:
    def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        raise AssertionError('discovery executed a quantization scheme')

    def apply_gmm1_act_quant(self, mlp_compute_input):
        raise AssertionError('discovery ran W13')

    def apply_gmm1(self, mlp_compute_input):
        raise AssertionError('discovery ran split W13')

    def apply_act_quant(self, mlp_compute_input, hidden_states):
        raise AssertionError('discovery executed activation')

    def apply_gmm2(self, mlp_compute_input, hidden_states, act_out_scale, *, optional=None):
        raise AssertionError('discovery ran W2')


class Quant:
    def apply(self, layer, x, topk_weights, topk_ids, shared_experts=None, shared_experts_input=None):
        raise AssertionError('discovery applied quant')


class Experts:
    activation = 'silu'

    def _select_experts(self, hidden_states, router_logits, enable_force_load_balance, input_ids=None):
        raise AssertionError('discovery chose experts')

    def forward_impl(self, *, hidden_states, router_logits, input_ids=None):
        raise AssertionError('discovery ran experts')


class Runner:
    is_internal_router = True
    def _apply_router_linear(self, router_input):
        raise AssertionError('discovery ran gate')

    def _compute_router_logits(self, hidden_states, router_logits):
        raise AssertionError('discovery computed logits')


class Mlp:
    def forward(self, hidden_states):
        raise AssertionError('discovery ran model')


class Dispatcher:
    def token_dispatch(self, token_dispatch_input):
        raise AssertionError('discovery dispatched')

    def token_combine(self, hidden_states, combine_metadata, bias=None):
        raise AssertionError('discovery combined')


class Comm:
    def fused_experts(self, fused_experts_input, quant_method=None):
        raise AssertionError('discovery dispatched')

    def finalize(self, hidden_states, reduce_results, padded_hidden_states_shape=None):
        raise AssertionError('discovery finalized')


def compute(mlp_compute_input, quant_method):
    raise AssertionError('discovery ran MLP')


class ExpertSource(unittest.TestCase):
    def stack(self):
        mlp, run, expert, quant, comm = Mlp(), Runner(), Experts(), Quant(), Comm()
        mlp.experts, run.routed_experts = run, expert
        run.gate = mlp.gate = object()
        expert.router, expert.quant_method, expert.moe_config = Router(), quant, object()
        quant.quant_method = Scheme()
        comm.token_dispatcher = Dispatcher()
        def get(kind, config):
            self.assertEqual(kind, 'allgather')
            self.assertIs(config, expert.moe_config)
            return comm
        ops = NS(npu_grouped_matmul=compute, npu_dynamic_quant=compute, npu_moe_token_unpermute=compute)
        self.enterContext(patch.dict(sys.modules, {
            'torch_npu':ops, moe.AMD:NS(Qwen4ExpSparseMoeBlock=Mlp),
            moe.UPSTREAM:NS(Qwen3NextSparseMoeBlock=Mlp), moe.BASE:NS(BaseRouter=Router),
            moe.PREFIX+'routed_experts':NS(AscendRoutedExperts=Experts),
            moe.PREFIX+'fused_moe':NS(AscendMoERunner=Runner),
            moe.PREFIX+'token_dispatcher':NS(TokenDispatcherWithAllGather=Dispatcher),
            moe.PREFIX+'moe_mlp':NS(apply_moe_mlp=compute),
            moe.PREFIX+'moe_comm_method':NS(apply_moe_mlp=compute, AllGatherCommImpl=Comm,
                                             get_moe_comm_method=get, MoECommType=NS(ALLGATHER='allgather')),
        }))
        self.enterContext(patch.object(torch.ops._C_ascend, grouped.GMM_GATE, compute, create=True))
        return mlp, comm

    def test_capability_not_path_or_bytes(self):
        mlp, comm = self.stack()
        # An installed class with no prior source registration can satisfy the contract.
        self.assertIs(grouped.inspect_path(mlp, True), comm)
        for owner, name, change, reason in (
                (Scheme, 'apply_gmm2', lambda self, mlp_compute_input, act_out_scale, hidden_states: None, 'MOE_CALL'),
                (Dispatcher, 'token_dispatch', lambda self, **kwargs: None, 'MOE_CALL'),
                (Dispatcher, 'token_combine', lambda self, hidden_states, combine_metadata, required: None, 'MOE_CALL'),
                (Runner, '_apply_router_linear', lambda self, router_input, required: None, 'MOE_CALL'),
                (Scheme, 'apply', lambda self, layer, x, **kw: None, 'MOE_CALL'),
                (Router, '_compute_routing', lambda self, hidden_states, scores, indices_type, *, input_ids: None, 'MOE_CALL'),
                (sys.modules[moe.PREFIX+'moe_mlp'], 'apply_moe_mlp', lambda *a:None, 'GROUP_MLP_OWNER'),
                (sys.modules['torch_npu'], grouped.GMM, None, 'GROUP_OPERATOR'),
                (torch.ops._C_ascend, grouped.GMM_GATE, None, 'GROUP_OPERATOR'),
                (sys.modules['torch_npu'], 'npu_moe_token_unpermute', None, 'MOE_OPERATOR'),
                (comm, 'token_dispatcher', NS(), 'MOE_ALLGATHER_NOT_CONFIGURED'),
                (comm, 'finalize', lambda *a:None, 'TEXT_METHOD_DRIFT'),
                (sys.modules[__name__], 'Scheme', NS(), 'MOE_CLASS_OWNER')):
            with self.subTest(name=name), patch.object(owner, name, change), self.assertRaisesRegex(ValueError, reason):
                grouped.inspect_path(mlp, True)

    def test_unfused_reader_needs_its_activation_not_the_fused_operator(self):
        mlp, comm = self.stack()
        impl = sys.modules[moe.PREFIX+'moe_mlp']
        with patch.object(torch.ops._C_ascend, grouped.GMM_GATE, None):
            with self.assertRaisesRegex(ValueError, 'MOE_CALL'):
                grouped.inspect_path(mlp, False)
            def activate(mlp_compute_input, hidden_states, quant_method):
                raise AssertionError('discovery executed activation')
            with patch.object(impl, '_unified_apply_activation', activate, create=True):
                self.assertIs(grouped.inspect_path(mlp, False), comm)
                with patch.object(Scheme, 'apply_act_quant', lambda self, hidden_states: None):
                    with self.assertRaisesRegex(ValueError, 'MOE_CALL'):
                        grouped.inspect_path(mlp, False)

    def test_ep_all_comment_not_a_new_ticket(self):
        # Reuse the four-member inventory fixture. Restore the real source observer
        # while the fixture supplies the CPU transport and geometry.
        references = grouped.SOURCES
        w = combo.Combined()
        self.addCleanup(w.doCleanups)
        w.build()
        inv = w.e.target.inventory
        self.enterContext(patch.object(grouped, 'sources', moe.sources))
        file = Path(self.enterContext(TemporaryDirectory())) / 'reader.py'
        keys = (moe.PREFIX+'moe_mlp', moe.PREFIX+'token_dispatcher')
        self.enterContext(patch.dict(sys.modules, {key:NS(__file__=str(file)) for key in keys}))
        def bind():
            return grouped.Inventory(inv.runner, inv.identity, inv.cache, inv.ops,
                                     names=grouped.EP_ALL, ep_reader=inv.adapter, ep_layers=True)
        file.write_text('x=1\n', encoding='utf-8')
        expected = sha256(file.read_bytes()).hexdigest()
        self.enterContext(patch.object(grouped, 'SOURCES', {**references, keys[0]:expected}))
        self.enterContext(patch.dict(moe.SOURCES['q4'], {keys[1]:expected}))
        before = bind()
        file.write_text('x=1 # downstream patch\n', encoding='utf-8')
        after = bind()
        file.unlink()
        missing = bind()
        for key in keys:
            self.assertNotIn(key, before.expert_sources.get('unverified', ()))
            self.assertNotEqual(before.expert_sources['measured'][key], after.expert_sources['measured'][key])
            self.assertIn(key, after.expert_sources['unverified'])
            self.assertIn(key, missing.expert_sources['unverified'])
            self.assertIsNone(missing.expert_sources['measured'][key])
        self.assertTrue(references.keys() <= after.expert_sources['measured'].keys())
        for name in grouped.EP_ALL:
            first = before.targets[name].facts
            self.assertNotIn('sources', first['dispatch'])
            for obj in (after, missing):
                facts = obj.targets[name].facts
                self.assertEqual(facts['upstream'], obj.expert_sources)
                for key in ('dispatch', 'ticket', 'witness', 'ownership'):
                    self.assertEqual(first[key], facts[key])
        target = after.targets[combo.NAME]
        with patch.object(moe, 'observe_source', side_effect=AssertionError('re-scanned')):
            after.current(target.scope)
            with patch.object(after.layers[-1].scheme, 'apply_gmm2', lambda *a:None):
                with self.assertRaisesRegex(ValueError, 'GROUP_REBOUND'):
                    after.current(target.scope)
