import unittest

import torch

from fault_injection.b3.quant_squeeze import Span
from fault_injection.b3.service_replay_ops import evidence, replay_row, row_in_span


class KeyReplay(unittest.TestCase):
    def test_leading_keys_in_same_request(self):
        # A page number or an absolute position isn't a local batch offset.
        pos = [999, 1000, 0, 1, 2, 3, 4, 5, 6]
        self.assertEqual(row_in_span(Span('x', 0, 2), pos, group_size=4), 0)
        self.assertEqual(row_in_span(Span('y', 2, 9), pos, group_size=4), 6)
        self.assertIsNone(row_in_span(Span('y', 2, 6), pos, group_size=4))
        self.assertIsNone(row_in_span(Span('x', 0, 2), pos, group_size=4, window=4))
        with self.assertRaisesRegex(ValueError, 'MASS_POSITION'):
            row_in_span(Span('x', 0, 7), pos, group_size=4)

    def test_native_error_separate_from_replay(self):
        data = torch.tensor([[1., 0.]], dtype=torch.bfloat16)
        kv = torch.tensor([[1., -1.], [1., 2.], [0., 1.]], dtype=data.dtype).unsqueeze(1)
        intact = kv.clone()
        pair = replay_row(data, kv, kv, data, scale=1., group_size=2, sink=torch.tensor([0.]))
        m = evidence(pair, data)
        self.assertGreater(m['normal_to_native']['count'], 0)
        self.assertGreater(m['replay_to_normal']['count'], 0)
        self.assertEqual(m['denominator_heads'], 1)
        self.assertTrue(torch.equal(intact, kv))
        self.assertTrue(torch.equal(pair.fault, pair.numerator.div(pair.fault_denominator[:, None]).to(data)))

    def test_identical_visible_value_is_no_output_hit(self):
        data = torch.ones(2, 4, dtype=torch.bfloat16)
        keys = torch.ones(6, 1, 4, dtype=data.dtype)
        v = torch.zeros_like(keys)
        pair = replay_row(data, keys, v, torch.zeros_like(data), scale=1., group_size=4)
        m = evidence(pair, torch.zeros_like(data))
        self.assertEqual(m['denominator_heads'], 2)
        self.assertEqual(m['replay_to_native']['count'], 0)
        self.assertEqual(m['replay_to_normal']['count'], 0)

    def test_reject_unusable_group(self):
        q = torch.ones(2, 4, dtype=torch.bfloat16)
        kv = torch.ones(4, 1, 4, dtype=q.dtype)
        with self.assertRaisesRegex(ValueError, 'MASS_INPUT'):
            replay_row(q, kv, kv, q, group_size=4, scale=.5)
        with self.assertRaisesRegex(ValueError, 'MASS_SINK'):
            replay_row(q, kv, kv, q, group_size=2, scale=.5, sink=torch.ones(1))
        with self.assertRaisesRegex(ValueError, 'MASS_FINITE'):
            replay_row(q, kv, kv, q * float('nan'), group_size=2, scale=.5)
