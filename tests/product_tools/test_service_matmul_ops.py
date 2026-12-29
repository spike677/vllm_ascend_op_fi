"""Independent arithmetic controls. These tests do not assert kernel selection."""
from dataclasses import replace
from itertools import accumulate
import unittest

import torch

from fault_injection.b3.service_matmul_ops import (
    cancellation, cancellation_vectors, cast_boundary, directions,
)


class CastTests(unittest.TestCase):
    def test_exact_small_integer_product(self):
        for dtype, base in ((torch.bfloat16, 256), (torch.float16, 2048)):
            x = torch.tensor([[base, 1], [-base, -1]], dtype=dtype)
            b = torch.tensor([-base, base], dtype=dtype)
            w = torch.tensor([[1, -1], [1, -1]], dtype=dtype)
            product = x.float() @ w.float()
            late, early = cast_boundary(product, b, dtype=dtype)
            self.assertEqual(late[0].tolist(), [1, -1])
            self.assertEqual(early[0].tolist(), [0, 0])
            self.assertTrue(torch.equal(early[1], late[1]))
            self.assertEqual(product[0, 0], base+1)

    def test_no_unwidening_or_nonfinite(self):
        x = torch.ones((2, 4))
        b = torch.ones(4)
        for p, bias, error in ((x.half(), b, 'OPERANDS'), (x, b[None], 'OPERANDS'),
                               (x, b*float('inf'), 'NONFINITE'), (x*1e6, b, 'RANGE'),
                               (x*65504, b*400, 'RANGE')):
            with self.assertRaisesRegex(ValueError, error):
                cast_boundary(p, bias, dtype=torch.float16)


class CancellationTests(unittest.TestCase):
    def test_prefix_extrema_with_integer_oracle(self):
        max32 = int(torch.finfo(torch.float32).max)
        for k in (8, 510, 514, 1024, 2048, 5120):
            for pattern in ('half', 'alternating', 'block256', 'block512', 'block1024'):
                p = cancellation(k, pattern=pattern)
                x, w = cancellation_vectors(p, device='cpu')
                self.assertEqual((x.dtype, w.dtype), (torch.bfloat16,)*2)
                terms = [int(l)*int(r) for l, r in zip(x.tolist(), w.tolist())]
                self.assertEqual(len(terms), k)
                self.assertLessEqual(max(map(abs, terms)), max32)
                self.assertEqual(sum(terms), 0)
                peak = max(map(abs, accumulate(terms)))
                self.assertEqual(peak, p.peak_terms * 4**p.exponent)
                self.assertEqual(peak > max32, p.reference_overflow)
                if k in (2048, 5120):
                    self.assertEqual(p.exponent, 59)
                if pattern == 'half':
                    self.assertTrue(p.reference_overflow)
                    self.assertFalse(cancellation(k, pattern=pattern,
                                                  exponent=p.exponent-1).reference_overflow)
                if pattern == 'alternating':
                    self.assertEqual(p.peak_terms, 1)

    def test_rank_local_shorter_contraction(self):
        control = cancellation(1024, pattern='half', exponent=59)
        stress = cancellation(1024, pattern='half')
        self.assertFalse(control.reference_overflow)
        self.assertEqual(stress.exponent,60)
        self.assertTrue(stress.reference_overflow)
        for order in ('block512','block1024'):
            self.assertEqual(directions(stress),directions(cancellation(1024, pattern=order)))
        self.assertNotEqual(directions(stress),directions(cancellation(1024, pattern='block256')))

    def test_do_not_count_duplicate_order(self):
        for k in (2048, 5120):
            half = directions(cancellation(k, pattern='half'))
            block = directions(cancellation(k, pattern='block1024'))
            self.assertEqual(half == block, k == 2048)

    def test_invalid_geometry_or_pressure(self):
        for k in (-1, 0, 3, 2048.0, True):
            with self.assertRaisesRegex(ValueError, 'GEOMETRY'):
                cancellation(k, pattern='half')
        for e in (-1, 64, 59.0, False, None):
            with self.assertRaisesRegex(ValueError, 'EXPONENT'):
                cancellation(2, pattern='half', exponent=e)
        with self.assertRaisesRegex(ValueError, 'PLAN'):
            directions(replace(cancellation(2048, pattern='half'), peak_terms=1))
