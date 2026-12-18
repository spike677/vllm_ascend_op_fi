"""Bounded V1 arithmetic diagnostics never turn a replay into business consumption."""
from unittest import TestCase
import torch

from dcatpfi_tools import service_projection_measurement as obs
from fault_injection.b3.quant_squeeze import Span, Squeeze
from fault_injection.b3.service_catalogue import CONTRACTS
from tools.service_validation.projection_numeric import check_rounding


class RoundingReplay(TestCase):
    def test_only_one_task_and_variant(self):
        task = 'v41-batched-queries'
        p = dict(model='v41', protocol=task, operation='dedicated-visual', measurement=obs.ROUNDING)
        key, = obs.select(p, task, CONTRACTS)
        self.assertEqual(CONTRACTS[key].mode, 'shared_int8')
        q = dict(p, model='q4', protocol='q4-dp-queries', api_count=1)
        with self.assertRaisesRegex(ValueError, 'MEASURE_PROTOCOL'):
            obs.select(q, q['protocol'], CONTRACTS)
        with self.assertRaisesRegex(ValueError, 'ROUNDING_MODE'):
            obs.ProducerSamples(Squeeze('requant_scale',64), 1, detail=True)

    def test_partition_by_first_distinct_code_and_unreproduced(self):
        ref = torch.tensor([2.50000024, 2.5, -3.5, 1., 2.50000024, 0.])
        dev = torch.tensor([2.5, 2.5, -3.5, 1., 2.5, 0.])
        rounded = torch.tensor([2., 3., -4., 1., 4., 0.])
        used = torch.tensor([2,3,-3,1,4,0], dtype=torch.int8)
        actual = torch.tensor([2,3,-3,2,4,0], dtype=torch.int8)
        report = obs.analyse(ref, dev, rounded, used, ref.round().to(torch.int8), actual)
        for key in ('reproduced_division', 'reproduced_round', 'reproduced_cast',
                    'mixed_stage', 'unresolved', 'replay_code_delta'):
            self.assertEqual(report[key], 1, key)
        self.assertEqual(report['differing_at_reference_tie'], 2)
        self.assertEqual(report['differing_at_device_tie'], 4)

    def test_packed_rows_ignore_gaps_and_protect_inputs(self):
        rows = [Span('a',0,1),Span('b',4,5)]
        x = torch.full((6,1280),float('nan'),dtype=torch.bfloat16)
        x[0,:],x[4,:] = 3.5,-2.5
        scale = torch.ones(6)
        scale[2] = float('nan')
        codes = torch.zeros((6,1280),dtype=torch.int8)
        codes[0,:],codes[4,:] = 4,-2
        original = codes.clone()
        data = obs.replay_division(x, codes, scale, rows)
        self.assertTrue(torch.equal(codes, original))
        self.assertEqual(data['device_ties'], 2560)
        self.assertIsNone(data['max_half_distance'])
        item = dict(rounding=data, members=2, consumers=['a'], rows=[6], sampled=[0,4],
                    cpu_code_difference=0,elements=2560)
        check_rounding(item)
        with self.assertRaisesRegex(ValueError, 'DIVISION_COUNTS'):
            check_rounding(dict(item,cpu_code_difference=1))
        with self.assertRaisesRegex(ValueError, 'ROUNDING_NOT_SHARED'):
            obs.replay_division(x, codes, torch.arange(6).float()+1, rows)
        with self.assertRaisesRegex(ValueError, 'ROUNDING_DOMAIN'):
            obs.replay_division(x, codes, scale, rows[:1])
