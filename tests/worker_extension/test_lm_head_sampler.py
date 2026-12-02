import unittest
from types import SimpleNamespace as N
import torch
from fault_injection.sites.norm18_variance import FullNormConsumerMode
from demoncat.runtime.vllm_ascend.worker_extension.qwen38.lm_head_sampler import LMHeadSamplerMode


class AliasTo:
    # CPU decomposes this into _to_copy; NPU exposes this exact alias schema.
    _schema = torch.ops.aten.to.dtype._schema
    def __call__(self, source, dtype): return source.to(dtype)


class SamplerRead(unittest.TestCase):
    def mode(self, region, cls=LMHeadSamplerMode):
        mode = cls(N(region_leases=None))
        event = dict(consumed=False)
        mode.watch(region, event, inject=False)
        return mode, event

    def test_alias_schema_real_conversion_was_missed_but_is_verified_now(self):
        source = torch.tensor([[1, -2, 3]], dtype=torch.bfloat16)
        old, event = self.mode(source, FullNormConsumerMode)
        old.__torch_dispatch__(AliasTo(), (), (source, torch.float32))
        self.assertFalse(event['consumed']); self.assertEqual(len(old.pending), 1)
        mode, event = self.mode(source)
        result = mode.__torch_dispatch__(AliasTo(), (), (source, torch.float32))
        self.assertTrue(event['consumed']); self.assertFalse(mode.pending)
        self.assertTrue(torch.equal(result, source.float()))
        self.assertTrue(event['sampler_cast']['exact_conversion'])

    def test_noop_partial_and_unrelated_copies_cannot_claim_a_reader(self):
        source = torch.arange(8, dtype=torch.bfloat16).reshape(2, 4)
        for value, dtype in ((source, torch.bfloat16), (source[:1], torch.float32),
                             (source.clone(), torch.float32), (source, torch.float16)):
            mode, event = self.mode(source)
            mode.__torch_dispatch__(AliasTo(), (), (value, dtype))
            self.assertFalse(event['consumed']); self.assertTrue(mode.pending)

    def test_bad_conversion_is_rejected_and_does_not_discard_pending_proof(self):
        class Bad(AliasTo):
            def __call__(self, source, dtype): return source.to(dtype) + 1
        source = torch.ones((1, 8), dtype=torch.bfloat16)
        mode, event = self.mode(source)
        with self.assertRaisesRegex(RuntimeError, 'CAST_VALUES_DIFFER'):
            mode.__torch_dispatch__(Bad(), (), (source, torch.float32))
        self.assertFalse(event['consumed']); self.assertTrue(mode.pending)


if __name__ == '__main__': unittest.main()
