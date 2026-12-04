import copy
import math
import unittest
from dcatpfi_effect.cli import render
from dcatpfi_effect._vendor.effect_offline_summary import summarize


class ReportDisplay(unittest.TestCase):
    def fixture(self):
        rows=[dict(position=p,statistics=dict(same_prefix=True,base_nll=b,fault_nll=f))
              for p,b,f in ((0,99.,100.),(1,1.,3.),(2,2.,4.))]
        return dict(mechanism='18.api_half',owner='test',answers=[],workers=[dict(rank=0,
            phases=[dict(phase='fault_tf',teacher_forcing=True,logits=rows)])])

    def test_same_positions_and_no_mutation(self):
        record=self.fixture();result=dict(record=record,summary=summarize(record));before=copy.deepcopy(result)
        text=render(result)
        for line in ('基线 NLL : 1.5','故障 NLL : 3.5','ΔNLL : 2.0',
                     'PPL 比值 : '+repr(math.exp(2)), '非有限值数量 : 0'):
            self.assertIn(line,text)
        self.assertEqual(result,before)
        self.assertEqual(len(text.splitlines()),7)

    def test_nonfinite_does_not_print_finite_pair_subset_as_valid(self):
        record=self.fixture()
        record['workers'][0]['phases'].append(dict(phase='fault',logits=[dict(logical_request='q1',
            position=1,statistics=dict(fault_nonfinite={'nan':1}))]))
        text=render(dict(record=record,summary=summarize(record)))
        self.assertIn('基线 NLL : N/A',text)
        self.assertIn('NONFINITE_FAULT_LOGITS',text)
        self.assertIn('非有限值数量 : 1',text)

    def test_missing_pair_is_not_silently_dropped(self):
        record=self.fixture();record['workers'][0]['phases'][0]['logits'][1]['statistics'].pop('fault_nll')
        self.assertIn('FORCED_DECODE_NLL_INCOMPLETE',render(dict(record=record,summary=summarize(record))))
