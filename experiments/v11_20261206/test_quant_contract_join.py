import copy
import unittest
from fault_injection.b3.quant_contract_join import DQ, QMM, join_float_apply


def tensor(storage, shape, dtype):
    return dict(storage_id=storage, shape=shape, stride=[shape[1], 1] if len(shape) == 2 else [1],
                offset=0, dtype=dtype, device='cpu', version=0)


def sample():
    x = tensor('x', [3, 8], 'torch.bfloat16')
    q = tensor('q', [3, 8], 'torch.int8')
    s = tensor('s', [3], 'torch.float32')
    w = tensor('w', [8, 12], 'torch.int8')
    ws = tensor('ws', [12], 'torch.bfloat16')
    y = tensor('y', [3, 12], 'torch.bfloat16')
    start = dict(kind='quant_apply_begin', frame=1, site='layer.proj', apply_call_id=10,
                 layer_is_target=True, input_kind='float', sequence=1,
                 inputs=dict(x=[x], weight=[w], weight_scale=[ws], bias=[]))
    end = dict(kind='quant_apply_end', frame=1, site='layer.proj', apply_call_id=10, sequence=4, outputs=[y])
    dq = dict(kind='operator', schema=DQ, frame=1, sequence=2, module_stack=['layer.proj'],
              inputs={'input': [x]}, outputs=[q, s], actual_options_complete=True,
              actual_options=dict(dst_type='torch.int8', quant_mode='pertoken', dst_type_max=0.0))
    qmm = dict(kind='operator', schema=QMM, frame=1, sequence=3, module_stack=['layer.proj'],
               inputs=dict(x1=[q], x2=[w], scale=[ws], pertoken_scale=[s], bias=[]), outputs=[y],
               actual_options_complete=True, actual_options=dict(output_dtype='torch.bfloat16', x1_dtype=None,
                   x2_dtype=None, pertoken_scale_dtype=None, scale_dtype=None, group_sizes=None))
    return start, end, [dq, qmm]


class QuantJoinTests(unittest.TestCase):
    def test_real_pair_layout_and_scalar_roles_required(self):
        start, end, events = sample()
        value = join_float_apply(start, end, events, scheduled_tokens=3)
        self.assertEqual(value['branch'], 'float')
        self.assertFalse(value['C06_observed'])
        self.assertFalse(value['qualification_granted'])
        events[1]['actual_options']['output_dtype'] = 'torch.float16'
        with self.assertRaisesRegex(ValueError, 'OUTPUT_DTYPE'):
            join_float_apply(start, end, events, scheduled_tokens=3)

    def test_wrong_scale_other_frame_and_duplicate_qmm_refuse(self):
        for change in ('scale', 'frame', 'duplicate'):
            start, end, events = sample()
            if change == 'scale':
                events[1]['inputs']['pertoken_scale'] = [tensor('other', [3], 'torch.float32')]
            elif change == 'frame':
                events[1]['frame'] = 2
            else:
                events.append(copy.deepcopy(events[1]))
            with self.assertRaises(ValueError):
                join_float_apply(start, end, events, scheduled_tokens=3)

    def test_missing_actual_options_prepared_and_padding_never_pass(self):
        for change in ('options', 'prepared', 'padding', 'foreign_layer', 'mode'):
            start, end, events = sample(); count = 3
            if change == 'options':
                events[0].pop('actual_options')
            elif change == 'prepared':
                start['input_kind'] = 'prepared'
            elif change == 'padding':
                count = 2
            elif change == 'mode':
                events[0]['actual_options']['quant_mode'] = 'pertensor'
            else:
                start['layer_is_target'] = False
            with self.assertRaises(ValueError):
                join_float_apply(start, end, events, scheduled_tokens=count)


if __name__ == '__main__':
    unittest.main()
