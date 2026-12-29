import unittest

import torch

from fault_injection.b3.service_nonfinite_ops import confirm, substitute


class ProjectionFeatures(unittest.TestCase):
    def setUp(self):
        self.x = torch.arange(20, dtype=torch.bfloat16).reshape(5, 4)
        self.x[0, 2] = -0.0

    def test_valid_only_and_real_operand(self):
        before = self.x.clone()
        selected = (3, 0, 1)
        y = substitute(self.x, selected)
        self.assertNotEqual(y.data_ptr(), self.x.data_ptr())
        self.assertTrue(torch.equal(before.view(torch.int16), self.x.view(torch.int16)))
        expected = before.clone()
        for i in selected:
            expected[i, 0] = float('inf')
        self.assertTrue(torch.equal(y.view(torch.int16), expected.view(torch.int16)))
        joined = torch.cat((before, y), dim=1)
        s = confirm(self.x, joined[:, 4:], selected, sample=True)
        self.assertEqual(s['changed'], 3)
        self.assertEqual(s['valid'], list(selected))
        self.assertNotEqual(s['original'], s['received'])
        with self.assertRaisesRegex(ValueError, 'RECEIVER_DELTA'):
            confirm(self.x, joined[:, :4], selected)

    def test_no_target(self):
        self.assertIs(self.x, substitute(self.x, ()))
        self.assertIsNone(confirm(self.x, self.x.clone(), ()))
        with self.assertRaisesRegex(ValueError, 'EMPTY_WRITE'):
            confirm(self.x, substitute(self.x, (2,)), ())

    def test_non_target_signed_zero_and_wrong_sign(self):
        for pos, value in [((0, 2), 0.0), ((2, 0), -float('inf')), ((2, 0), float('nan'))]:
            y = substitute(self.x, (2,))
            y[pos] = value
            with self.assertRaisesRegex(ValueError, 'RECEIVER_DELTA'):
                confirm(self.x, y, (2,))

    def test_existing_error_is_not_a_new_write(self):
        for val in (float('nan'), float('inf'), -float('inf')):
            self.x[2, 0] = val
            with self.assertRaisesRegex(ValueError, 'PREEXISTING'):
                substitute(self.x, (2,))

    def test_invalid_rows_and_formats(self):
        for rows in ((0, 0), (True,), (5,), (-1,), [0]):
            with self.assertRaisesRegex(ValueError, 'ROW_MAPPING'):
                substitute(self.x, rows)
        for x in (self.x.float(), self.x.view(-1), self.x[:, :0]):
            with self.assertRaisesRegex(ValueError, 'LAYOUT'):
                substitute(x, (0,))

class ShardedProjection(unittest.TestCase):
    def run_read(self, *, rank=1, failing=False, wrong=False, valid=(0,)):
        from types import SimpleNamespace
        from fault_injection.b3.service_nonfinite_head import NonfiniteRead
        x = torch.ones((2, 4), dtype=torch.bfloat16)
        if failing:
            x[0, 0] = -float('inf')
        weight = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
        head = SimpleNamespace(weight=weight, org_vocab_size=6, num_embeddings=6)
        read = NonfiniteRead(x, weight, valid=valid, member=rank)
        with read:
            local = torch.nn.functional.linear(x, weight)
        self.gathers = []
        def gather(tensor):
            self.gathers.append(tensor)
            pieces = [torch.zeros_like(tensor), torch.zeros_like(tensor)]
            pieces[1 - rank if wrong else rank] = tensor
            return torch.cat(pieces, 1)
        joined = read.gather(gather, local)
        return read.review(joined, head, sample=True)

    def test_both_shards(self):
        for i in range(2):
            facts = self.run_read(rank=i)
            self.assertEqual((facts['global_column'], facts['valid']), (i * 3, [0]))
            self.assertEqual(facts['absolute_product_sums'], [6.0])
            self.assertEqual(facts['sent'], facts['received'])
            self.assertEqual(len(self.gathers), 1)

    def test_gather_order(self):
        with self.assertRaisesRegex(ValueError, 'GATHER_MISMATCH'):
            self.run_read(wrong=True)
        self.assertEqual(len(self.gathers), 1)

    def test_refusal_still_joins(self):
        with self.assertRaisesRegex(ValueError, 'LINEAR_INPUT'):
            self.run_read(failing=True)
        self.assertEqual(len(self.gathers), 1)
        self.assertFalse(torch.isposinf(self.gathers[0]).any())

    def test_no_outputs_still_joins(self):
        self.assertIsNone(self.run_read(valid=()))
        self.assertEqual(len(self.gathers), 1)
        self.assertTrue(torch.isfinite(self.gathers[0]).all())

class ArithmeticStages(unittest.TestCase):
    """Exact small controls. Each cast below models one particular rounding boundary."""

    def test_intermediate_conversion_precedes_scale_and_bias(self):
        ab = torch.tensor(256., dtype=torch.float64).square()
        # alpha=1/2 and beta*C=-32768. Both inputs and the exact result are finite.
        self.assertEqual((ab * 0.5 - 32768).half().item(), 0)
        self.assertTrue(torch.isposinf(ab.half().double() * 0.5 - 32768))
        self.assertTrue(torch.isfinite((ab * 0.5).half()))

    def test_fixed_finite_products_overflow_only_in_one_order(self):
        def accumulate(products):
            total = torch.tensor(0., dtype=torch.float16)
            for term in products:
                total = (total.double() + term).half()
            return total
        x = torch.tensor([40000., 40000., -40000.], dtype=torch.float64)
        other = x[[0, 2, 1]]
        self.assertTrue(torch.isfinite(x.half()).all())
        self.assertEqual(x.sum(), other.sum())
        self.assertTrue(torch.isposinf(accumulate(x)))
        self.assertEqual(accumulate(other).item(), 40000.)

    def test_fusion_conversion_loss_can_be_finite(self):
        ab = torch.tensor(2049., dtype=torch.float64)
        self.assertEqual((ab - 2048).half().item(), 1)
        self.assertEqual((ab.half().double() - 2048).half().item(), 0)
