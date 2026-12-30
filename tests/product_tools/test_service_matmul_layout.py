import unittest
from unittest.mock import patch

import torch

from fault_injection.b3.service_matmul_layout import (
    backing, check_wo_a, operands, source_rows,
)


def nd(t):
    return 2


class LayoutTests(unittest.TestCase):
    def test_same_k_distinct_physical_axes(self):
        x = torch.zeros((2, 3, 8), dtype=torch.bfloat16)
        w = torch.zeros((3, 8, 4), dtype=x.dtype)
        p = operands(x, w, grouped=True, storage_format=nd)
        self.assertEqual((p.k, p.output_elements, p.weight_backing), (8, 24, 192))
        l = operands(x[0], w[0].T.contiguous(), grouped=False, storage_format=nd)
        self.assertEqual((l.k, l.output_elements, l.input_backing), (8, 12, 96))
        with self.assertRaisesRegex(ValueError, 'GROUPED_K'):
            operands(x, w.transpose(1,2).contiguous(), grouped=True, storage_format=nd)
        with self.assertRaisesRegex(ValueError, 'STORAGE_ALIAS'):
            operands(x[0], x[1], grouped=False, storage_format=nd)
        with self.assertRaisesRegex(ValueError, 'RANGE_ND'):
            operands(x, w, grouped=True, storage_format=lambda t: 29 if t is w else 2)
        with self.assertRaisesRegex(ValueError, 'DENSE_BF16'):
            operands(x, w.float(), grouped=True, storage_format=nd)

    def test_small_view_large_storage(self):
        x = torch.zeros((3, 4), dtype=torch.bfloat16)
        with patch.object(type(x.untyped_storage()), 'nbytes', return_value=64640*5120*2):
            self.assertEqual(backing(x[0]),64640*5120*2)
        with patch.object(type(x.untyped_storage()), 'nbytes', return_value=2):
            with self.assertRaisesRegex(ValueError, 'RANGE_BACKING'):
                backing(x[0])

    def test_bf16_output_alone_does_not_identify_input_path(self):
        options = dict(bias=None, scale=None, perm_x1=(1,0,2), perm_x2=(0,1,2),
                       perm_y=(1,0,2), batch_split_factor=1)
        check_wo_a(options)
        for override in (dict(perm_y=(0,1,2)), dict(group_sizes=(0,0,32)),
                         dict(x2_scale=1), dict(scale=0.5), dict(bias=1)):
            with self.assertRaisesRegex(ValueError, 'RANGE_WO_A_ARGS'):
                check_wo_a(dict(options, **override))

    def test_ordered_exchange_two_padding_layers(self):
        kwargs = dict(rows=12, members=(7,2,5), stride=4, counts={2:0,5:2,7:4},
                      active={7:(0,2),2:(),5:(1,)})
        self.assertEqual(source_rows(**kwargs), {0:(7,0),2:(7,2),9:(5,1)})
        for bad in (dict(active={7:(0,),2:()}), dict(rows=11),
                    dict(active={7:(2,),2:(),5:(2,)}), dict(members=(2,2,7))):
            with self.assertRaises(ValueError):
                source_rows(**dict(kwargs, **bad))
