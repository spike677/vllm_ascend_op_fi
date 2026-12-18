"""Reference inputs for local /127 rounding and historical record matching."""
from copy import deepcopy
import struct
import unittest

import torch

from fault_injection.b3.service_tp_operand import prepare
from fault_injection.b3.service_tp_trace import sample
from tools.service_validation.tp_reference import (
    as_float, as_word, f32, insert, scalar, step_value, verify_sample,
)


class Reference(unittest.TestCase):
    def test_scalar(self):
        for x, y in [(0.5, 0.), (-0.5, -0.), (1.5, 2.), (-2.5, -2.), (127., 127.)]:
            self.assertEqual(scalar(as_word(x), 1.), as_word(y))
        self.assertEqual(scalar(-32768, 0), -32768)
        for x in [0.0001, 1, 127, 128, 256, 4096, as_float(0x7f7f)]:
            step = f32(as_float(as_word(x))/127)
            self.assertEqual(step_value(struct.pack('>f', step).hex()), step)
        for bad in ['nan', '80000000', '7f800000', '7fc00000', '3f800001', 'ff800000']:
            with self.assertRaises(ValueError):
                step_value(bad)
        for word, scale in [(1,0), (32704,1), (as_word(-128),1)]:
            with self.assertRaises(ValueError):
                scalar(word, scale)

    def test_exact_source_only(self):
        for scale in [0., 0.125, 127., 19.75]:
            x=(torch.linspace(-1,1,2048)*scale).bfloat16().view(1,-1)
            item=prepare(x,1,2048)
            orig, send=sample(x), sample(item.tensor)
            bank={}
            insert(bank, 1, 'head', orig)
            event=dict(step=17, source=item.original_sha256, send=send, scale_bits=item.step_fp32)
            good=verify_sample(bank, 1, 'head', event)
            self.assertEqual(good['samples'],64)
            self.assertIsNone(verify_sample(bank, 0, 'head', event))
            self.assertIsNone(verify_sample(bank, 1, 'other', event))
            for wrong in (dict(event,source='1'*64),
                          dict(event,send=dict(send,stride=[1,2048])),
                          dict(event,send=dict(send,shape=[2,1024]))):
                self.assertIsNone(verify_sample(bank, 1, 'head', wrong))
            drift=deepcopy(event)
            drift['send']['words'][1] ^= 1
            with self.assertRaisesRegex(ValueError,'REFERENCE_WORD'):
                verify_sample(bank, 1, 'head', drift)
            with self.assertRaisesRegex(ValueError,'REFERENCE_CONFLICT'):
                insert(bank, 1, 'head', dict(orig, words=[1]*64))

    def test_reference_grid_including_subnormals(self):
        # Each finite BF16 magnitude is a possible maximum.
        for bits in range(0x7f80):
            m = as_float(bits)
            step = f32(m / 127)
            self.assertEqual(step_value(struct.pack('>f',step).hex()),step)
            self.assertEqual(as_word(f32(step*127)), bits)
