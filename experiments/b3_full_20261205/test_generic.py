import unittest
from unittest import mock
import torch

from fault_injection.b3.generic import RECIPES, Recipe, transform, logits_transform,selection_parameters,BIT_LAYOUT


class GenericTests(unittest.TestCase):
    def test_sparse_inverse_matches_prior_dense_mask_without_full_index_allocation(self):
        for dtype in (torch.int8,torch.float16,torch.bfloat16,torch.float32):
            for count in (1,13,501):
                for elements in (1,4,16):
                    for mode in (('bitflip_sign',) if dtype==torch.int8 else ('bitflip_sign','bitflip_exponent','nan','inf')):
                        target='weight' if dtype==torch.int8 else 'activation'
                        r=Recipe(target,mode,element_count=elements);call=0 if target=='weight' else 3
                        x=torch.linspace(-10,10,count).to(dtype)
                        step,offset,selected=selection_parameters(count,'site',r,call)
                        mask=(torch.arange(count)*step+offset).remainder(count)<selected
                        integer,sign,exponent=BIT_LAYOUT[dtype]
                        changed=(torch.full_like(x,float(mode)) if mode in ('nan','inf') else
                            torch.bitwise_xor(x.view(integer),sign if mode=='bitflip_sign' else exponent).view(dtype))
                        expected=torch.where(mask,changed,x)
                        with mock.patch.object(torch,'arange',side_effect=AssertionError('full indices forbidden')):
                            actual=transform(x,r,site='site',call_index=call)
                        self.assertTrue(torch.equal(expected.view(integer),actual.view(integer)))
    def test_exact_approved_matrix_and_dtype_boundaries(self):
        self.assertEqual(len(RECIPES), 20)
        for name, recipe in RECIPES.items():
            for dtype in ([torch.int8] if recipe.target == 'weight' else
                          [torch.float16, torch.bfloat16, torch.float32]):
                with self.subTest(name=name, dtype=dtype):
                    x = torch.linspace(-63, 63, 501).to(dtype)
                    before = x.clone()
                    y = transform(x, recipe, site='layer.3.role')
                    self.assertEqual(y.dtype, dtype)
                    self.assertEqual(y.shape, x.shape)
                    self.assertTrue(torch.equal(x, before))
                    self.assertNotEqual(y.data_ptr(), x.data_ptr())
        for target, mode in [('weight', 'bitflip_exponent'), ('weight', 'nan'),
                             ('kv', 'inf'), ('logits', 'zero')]:
            with self.assertRaisesRegex(ValueError, 'COMBINATION_UNSUPPORTED'):
                Recipe(target, mode)

    def test_actual_bit_layout_exact_count_and_chunk_invariance(self):
        for dtype, integer, sign, exponent in [
            (torch.int8, torch.int8, -128, None),
            (torch.float16, torch.int16, -32768, 16384),
            (torch.bfloat16, torch.int16, -32768, 16384),
            (torch.float32, torch.int32, -(1 << 31), 1 << 30),
        ]:
            for mode, bit in [('bitflip_sign', sign), ('bitflip_exponent', exponent)]:
                if bit is None:
                    continue
                r = Recipe('weight' if dtype == torch.int8 else 'activation', mode, element_count=None)
                x = torch.ones(1000, dtype=dtype)
                a = transform(x, r, site='layer.0', chunk_elements=67)
                b = transform(x, r, site='layer.0', chunk_elements=1000)
                self.assertTrue(torch.equal(a.view(integer), b.view(integer)))
                delta = torch.bitwise_xor(x.view(integer), a.view(integer))
                self.assertEqual(int((delta != 0).sum()), 10)
                self.assertTrue(torch.all((delta == 0) | (delta == bit)))

    def test_random_does_not_touch_rng_and_is_chunk_stable(self):
        for target, dtype in [('weight', torch.int8), ('activation', torch.bfloat16)]:
            x = torch.zeros(3000, dtype=dtype)
            rng = torch.random.get_rng_state().clone()
            r = Recipe(target, 'random')
            a = transform(x, r, site='layer.0', chunk_elements=123)
            b = transform(x, r, site='layer.0', chunk_elements=4096)
            c = transform(x, r, site='layer.1')
            self.assertTrue(torch.equal(a, b))
            self.assertFalse(torch.equal(a, c))
            self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
            self.assertTrue(torch.all((a >= (-128 if target == 'weight' else -64)) &
                                      (a <= (127 if target == 'weight' else 64))))

    def test_precision_matches_independent_reference_and_zero(self):
        for target, dtype in [('weight', torch.int8), ('activation', torch.float32)]:
            x = torch.tensor([-127, -64, -18, -1, 0, 5, 32, 127], dtype=dtype)
            scale = x.float().abs().max() / 7
            expected = (x.float() / scale).round().clamp(-7, 7) * scale
            if dtype == torch.int8:
                expected = expected.round().clamp(-128, 127)
            actual = transform(x, Recipe(target, 'precision'), site='test', chunk_elements=3)
            self.assertTrue(torch.equal(actual, expected.to(dtype)))
            zero = torch.zeros_like(x)
            self.assertTrue(torch.equal(transform(zero, Recipe(target, 'precision'), site='test'), zero))

    def test_nonfinite_fraction_and_logits_padding(self):
        for mode in ('nan', 'inf'):
            r = Recipe('logits', mode)
            x = torch.ones((3, 1024), dtype=torch.bfloat16)
            y = logits_transform(x, r, site='logits', valid_columns=1000)
            self.assertTrue(torch.equal(y[:, 1000:], x[:, 1000:]))
            self.assertEqual((~torch.isfinite(y)).sum(1).tolist(), [1, 1, 1])
        r = Recipe('activation', 'nan')
        self.assertEqual(int(torch.isnan(transform(torch.ones(3), r, site='small')).sum()), 1)

    def test_revision_and_fraction_change_identity(self):
        a = Recipe('activation', 'nan')
        b = Recipe('activation', 'nan', basis_points=50, revision=2)
        self.assertNotEqual(a.sha256, b.sha256)
        with self.assertRaisesRegex(ValueError, 'FIXED_RECIPE'):
            Recipe('activation', 'nan', seed=43)

    def test_sparse_call_sequence_changes_selection_without_business_rng(self):
        x = torch.ones(10000)
        r = Recipe('activation', 'nan')
        a = torch.isnan(transform(x, r, site='attention', call_index=0))
        b = torch.isnan(transform(x, r, site='attention', call_index=1))
        self.assertEqual(int(a.sum()), 1)
        self.assertEqual(int(b.sum()), 1)
        self.assertFalse(torch.equal(a, b))
        self.assertTrue(torch.equal(b, torch.isnan(transform(x, r, site='attention', call_index=1))))
        r = RECIPES['generic.weight.bitflip_sign']
        weights = torch.ones(1000, dtype=torch.int8)
        changed = transform(weights, r, site='o_proj')
        self.assertEqual(int((changed != weights).sum()), 4)
        with self.assertRaisesRegex(ValueError, 'CALL_SEQUENCE'):
            transform(weights, r, site='o_proj', call_index=1)


if __name__ == '__main__':
    unittest.main()
