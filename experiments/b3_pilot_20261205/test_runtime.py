import asyncio
import copy
import json
import types
import unittest
import torch

from experiments.b3_pilot_20261205.control import PilotControl
from experiments.b3_pilot_20261205.runtime import Runtime
from experiments.b3_pilot_20261205.storage import Snapshot
from experiments.b3_pilot_20261205 import primitives
from experiments.b3_pilot_20261205.nonfinite_response_check import review
from experiments.b3_pilot_20261205.recipes import SemanticTargets


class AscendRMSNorm(torch.nn.Module):
    def forward(self, x):
        return x * 1


class Decoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layernorm = AscendRMSNorm()
        self.post_attention_layernorm = AscendRMSNorm()

    def forward(self, x):
        return self.post_attention_layernorm(self.input_layernorm(x))


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16), requires_grad=False)
        self.layers = torch.nn.ModuleList([Decoder()])
        self.norm = AscendRMSNorm()  # final norm is deliberately not a target

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.norm(x) * self.weight

    def compute_logits(self, x):
        return x


class Runner:
    def __init__(self):
        self.model = Model()

    def execute_model(self, scheduler):
        return self.model.compute_logits(self.model(torch.ones((1, 2), dtype=torch.bfloat16)))


def exchange(row):
    return [dict(row, rank=rank) for rank in (0, 1)]


class RuntimeTests(unittest.TestCase):
    def runtime(self):
        worker = types.SimpleNamespace(rank=0, model_runner=Runner())
        return Runtime(worker, exchange=exchange)

    def test_active_actual_consumer_and_exact_clean(self):
        r = self.runtime()
        scheduler = types.SimpleNamespace(num_scheduled_tokens={'cmpl-q-0': 1})
        baseline = r.runner.execute_model(scheduler)
        r.enable('b3.row18.norm_output', 'one', 1)
        fault = r.runner.execute_model(scheduler)
        self.assertTrue(torch.equal(fault, baseline * 256 * 256))
        self.assertEqual(r.status()['targets'][0]['consumed'], 1)
        self.assertIsNone(r.failure)
        proof = r.clean('one', 1)
        self.assertEqual(proof['audit']['active_hooks'], 0)
        self.assertTrue(torch.equal(r.runner.execute_model(scheduler), baseline))

    def test_wrong_owner_does_not_unhook(self):
        r = self.runtime()
        r.enable('b3.row18.norm_output', 'one', 1)
        with self.assertRaisesRegex(ValueError, 'OWNER_MISMATCH'):
            r.clean('two', 1)
        self.assertTrue(r.hooks)
        r.clean('one', 1)

    def test_worker_quarantine_prevents_real_computation(self):
        r = self.runtime()
        r.quarantined = True
        with self.assertRaisesRegex(RuntimeError, 'WORKER_BLOCKED'):
            r.runner.execute_model(types.SimpleNamespace(num_scheduled_tokens={'q': 1}))
        self.assertEqual(r.requests, [])

    def test_peer_quarantine_also_blocks_this_worker(self):
        r = self.runtime()
        r.exchange = lambda row: [dict(row, rank=0), dict(row, rank=1, quarantined=True)]
        with self.assertRaisesRegex(RuntimeError, 'WORKER_BLOCKED'):
            r.runner.execute_model(types.SimpleNamespace(num_scheduled_tokens={'q': 1}))
        self.assertTrue(r.quarantined)

    def test_empty_scheduler_step_has_no_extra_collective(self):
        r = self.runtime()
        def forbidden(row):
            raise AssertionError('empty step entered collective')
        r.exchange = forbidden
        # Fake Runner computes a tensor for test purposes; the production
        # zero-token path is delegated byte-for-byte to the real framework.
        r.runner.execute_model(types.SimpleNamespace(num_scheduled_tokens={}))
        self.assertEqual(r.sequence, 0)

    def test_only_decoder_norm_roles_include_all_layers(self):
        r = self.runtime()
        r.model.layers.append(Decoder())
        r.model.layers[0].q_norm = AscendRMSNorm()
        r.model.layers[0].k_norm = AscendRMSNorm()
        ordinary, fused = r._select(18)
        self.assertEqual([n for n, _ in ordinary], [f'layers.{i}.{slot}' for i in range(2)
                         for slot in ('input_layernorm', 'post_attention_layernorm')])
        self.assertEqual(fused, [])

    def test_attention_roles_exclude_linear_attention_and_do_not_select_tail(self):
        model = Model()
        model.layers.extend([Decoder(), Decoder()])
        for i in (0, 2):
            attention = torch.nn.Module()
            attention.o_proj = torch.nn.Linear(2, 2)
            attention.attn = torch.nn.Identity()
            model.layers[i].self_attn = attention
        model.layers[1].linear_attn = torch.nn.Identity()
        resolver = SemanticTargets(model)
        self.assertEqual([n for n, _ in resolver.resolve('attention.output_projection')],
                         ['layers.0.self_attn.o_proj', 'layers.2.self_attn.o_proj'])
        self.assertEqual(len(resolver.resolve('attention.new_key_all_layers')), 2)

    def test_moe_activation_requires_real_expert_roles(self):
        model = Model()
        mlp = torch.nn.Module()
        mlp.experts = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
        for expert in mlp.experts:
            expert.act_fn = torch.nn.Identity()
        model.layers[0].mlp = mlp
        self.assertEqual(len(SemanticTargets(model).resolve('decoder.swiglu_output')), 2)
        del mlp.experts[0].act_fn
        with self.assertRaisesRegex(ValueError, 'ROLE_UNRESOLVED'):
            SemanticTargets(model).resolve('decoder.swiglu_output')

    def test_kv_full_cache_shortcut_cannot_enable(self):
        r = self.runtime()
        with self.assertRaisesRegex(ValueError, 'NEW_SLOT_LIFECYCLE'):
            r.enable('b3.row14.key_integer_quant.token_post', 'one', 1)
        self.assertIsNone(r.owner)

    def test_snapshot_restores_bytes_and_rejects_rebound_object(self):
        t = torch.arange(16, dtype=torch.int8)
        snap = Snapshot(t, 64)
        t.add_(10)
        proof = snap.restore()
        self.assertEqual(proof['before_sha256'], proof['restored_sha256'])
        snap.tensor = t.clone()
        with self.assertRaisesRegex(RuntimeError, 'IDENTITY_CHANGED'):
            snap.restore()

    def test_special_row_and_bits_exact(self):
        value = torch.arange(12).to(torch.bfloat16).reshape(3, 4)
        fault = primitives.nonfinite_row(value)
        self.assertTrue(torch.equal(fault[:-1], value[:-1]))
        self.assertTrue(torch.isposinf(fault[-1]).all())
        self.assertTrue(torch.isfinite(value).all())
        x = torch.arange(-128, 128).to(torch.int8)
        self.assertTrue(torch.equal(primitives.bit_flip_sign(primitives.bit_flip_sign(x)), x))


class ControlTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.events = []
        self.failure = None
        async def rpc(action, payload):
            self.events.append(action)
            return [dict(rank=n, ok=not (self.failure == action and n == 1),
                         value=dict(recovery_required=False)) for n in (0, 1)]
        async def pause():
            self.events.append('pause')
        async def resume():
            self.events.append('resume')
        self.c = PilotControl(rpc, pause, resume)

    async def test_transient_never_pauses_scheduler(self):
        result = await self.c.command('enable', dict(name='b3.row18.norm_output'))
        self.assertEqual(result['exit_code'], 0)
        self.assertEqual(self.events, ['enable'])
        await self.c.command('clean', {})
        self.assertEqual(self.events, ['enable', 'clean'])

    async def test_persistent_and_duplicate_refusal(self):
        await self.c.command('enable', dict(name='b3.row2.weight_requant'))
        self.assertEqual(self.events, ['pause', 'enable', 'resume'])
        result = await self.c.command('enable', dict(name='b3.row2.weight_requant'))
        self.assertEqual(result['exit_code'], 4)
        self.assertTrue(result['service_healthy'])
        self.assertEqual(self.events, ['pause', 'enable', 'resume'])

    async def test_partial_rank_refusal_rolls_back_and_resumes(self):
        self.failure = 'enable'
        result = await self.c.command('enable', dict(name='b3.row2.weight_requant'))
        self.assertEqual(result['exit_code'], 4)
        self.assertEqual(self.events, ['pause', 'enable', 'rollback_if_owner', 'resume'])
        self.assertIsNone(self.c.active)

    async def test_unknown_clean_isolation_blocks_workers_keeps_pause(self):
        await self.c.command('enable', dict(name='b3.row2.weight_requant'))
        self.failure = 'clean'
        result = await self.c.command('clean', {})
        self.assertEqual(result['exit_code'], 5)
        self.assertTrue(self.c.quarantined)
        self.assertEqual(self.events[-3:], ['pause', 'clean', 'quarantine'])

    async def test_unknown_recipe_no_runtime_dispatch(self):
        result = await self.c.command('enable', dict(name='b3.unreviewed'))
        self.assertEqual(result['exit_code'], 4)
        self.assertEqual(self.events, [])

    async def test_nonfinite_one_rank_returns_strict_json_no_fake_answer(self):
        await self.c.command('enable', dict(name='b3.row23.nonfinite_projection'))
        self.c.baselines.add('baseline')
        evidence = [dict(rank=n, ok=True, value=dict(requests={'cmpl-r-0': [dict(nan=n, posinf=0, neginf=0)]})) for n in (0, 1)]
        status = [dict(rank=n, ok=True, value=dict(targets=[dict(applied=1)])) for n in (0, 1)]
        result = self.c.nonfinite(dict(choices=[dict(text='INVALID')]), evidence, status,
                                  request_id='r', baseline_key='baseline')
        review(json.dumps(result), request_id='r', expected_ranks=[0, 1])
        self.assertEqual(result['choices'], [])
        with self.assertRaisesRegex(RuntimeError, 'ATTRIBUTION'):
            self.c.nonfinite({}, evidence, status, request_id='r', baseline_key='different-prompt')
        with self.assertRaisesRegex(RuntimeError, 'RANK_SET'):
            self.c.nonfinite({}, evidence[:1], status, request_id='r', baseline_key='baseline')


if __name__ == '__main__':
    unittest.main()
