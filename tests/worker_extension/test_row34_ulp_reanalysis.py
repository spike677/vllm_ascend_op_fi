"""Reference-value ULP mathematics for the offline, non-qualifying inventory."""
import importlib.util
import math
from pathlib import Path
import unittest

path = Path(__file__).resolve().parents[2] / 'experiments/worker_core_v11_20261118/reanalyze_row34_ulp.py'
spec = importlib.util.spec_from_file_location('row34_reanalysis', path)
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)


class ReferenceULP(unittest.TestCase):
    def test_one_and_two_ulp_are_distinguished(self):
        unit = 2 ** -7
        out = r.sample_distribution([dict(before=1., after=1.+unit),
                                     dict(before=1., after=1.+2*unit)], 'torch.bfloat16')
        self.assertEqual(out['histogram'], {'0': 0, '(0,1]': 1, '>1': 1, 'nonfinite': 0})
        self.assertEqual(out['max_ulp'], 2)

    def test_unchanged_does_not_count_as_effect(self):
        out = r.sample_distribution([dict(before=1., after=1.)], 'torch.bfloat16')
        self.assertEqual(out['histogram']['0'], 1)
        self.assertEqual(out['max_ulp'], 0)

    def test_dtype_and_negative_binade(self):
        self.assertEqual(r.reference_ulp(-2., 'torch.bfloat16'), 2 ** -6)
        self.assertEqual(r.reference_ulp(-2., 'torch.float16'), 2 ** -9)
        # At a binade boundary the spacing towards zero is half the reference ULP.
        out = r.sample_distribution([dict(before=1., after=1.-2**-8)], 'torch.bfloat16')
        self.assertEqual(out['samples'][0]['ulp_error'], .5)

    def test_zero_and_subnormal_spacing(self):
        unit = 2 ** -133
        self.assertEqual(r.reference_ulp(0., 'torch.bfloat16'), unit)
        self.assertEqual(r.reference_ulp(unit, 'torch.bfloat16'), unit)
        self.assertEqual(r.reference_ulp(2**-126, 'torch.bfloat16'), unit)
        out = r.sample_distribution([dict(before=0., after=2*unit)], 'torch.bfloat16')
        self.assertEqual(out['histogram']['>1'], 1)

    def test_nonfinite_and_unknown_dtype_not_accepted(self):
        out = r.sample_distribution([dict(before=math.inf, after=0.)], 'torch.bfloat16')
        self.assertEqual(out['histogram']['nonfinite'], 1)
        self.assertIsNone(out['max_ulp'])
        with self.assertRaises(ValueError):
            r.reference_ulp(1., 'unknown')


if __name__ == '__main__':
    unittest.main()
