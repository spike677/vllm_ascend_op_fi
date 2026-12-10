import unittest
import numpy as np
from review_first_step_variation import decode


class FirstStepVariationTests(unittest.TestCase):
    def test_bfloat16_bits_preserve_specials_and_sign(self):
        raw = np.array([0x3f80, 0xc000, 0x8000, 0x7f80, 0x7fc0], dtype='<u2').tobytes()
        values = decode(raw, 'torch.bfloat16', [1, 5])[0]
        self.assertEqual(list(values[:2]), [1.0, -2.0])
        self.assertTrue(np.signbit(values[2]))
        self.assertTrue(np.isposinf(values[3]))
        self.assertTrue(np.isnan(values[4]))

    def test_invalid_shape_and_dtype_rejected(self):
        with self.assertRaisesRegex(ValueError, 'SHAPE_BYTES_MISMATCH'):
            decode(b'\x00\x00', 'torch.bfloat16', [1, 2])
        with self.assertRaisesRegex(ValueError, 'UNSUPPORTED_DTYPE'):
            decode(b'\x00\x00', 'torch.int16', [1])

    def test_float_decoding(self):
        for dtype, storage in [('torch.float16', '<f2'), ('torch.float32', '<f4')]:
            self.assertEqual(decode(np.array([1.5, -2.25], dtype=storage).tobytes(), dtype, [2]).tolist(), [1.5, -2.25])


if __name__ == '__main__':
    unittest.main()
