import copy
import math
import unittest
import torch
from fault_injection.b3.measurement import score_record


class MeasurementTests(unittest.TestCase):
    def records(self):
        return {'cmpl-one-0':[dict(full=torch.tensor([[0.,math.log(2),math.log(3),float('-inf')]]),request_row_join=True)]}

    def test_fixed_token_probability_padding_excluded_and_no_mutation(self):
        records=self.records();before=records['cmpl-one-0'][0]['full'].clone()
        value=score_record(records,'cmpl-one',0,1,3)
        self.assertAlmostEqual(value['logprob'],math.log(2/6),places=6)
        self.assertEqual(value['status'],'FINITE');self.assertEqual(value['flags'],dict(nan=0,posinf=0,neginf=0))
        self.assertTrue(torch.equal(before,records['cmpl-one-0'][0]['full']))

    def test_nonfinite_is_explicit_not_fabricated_numeric_nll(self):
        for value,key in ((float('nan'),'nan'),(float('inf'),'posinf'),(float('-inf'),'neginf')):
            records=self.records();records['cmpl-one-0'][0]['full'][0,0]=value
            result=score_record(records,'cmpl-one',0,1,3)
            self.assertEqual(result['status'],'UNDEFINED_NONFINITE_LOGITS')
            self.assertIsNone(result['nll']);self.assertEqual(result['flags'][key],1)

    def test_wrong_request_position_token_uncaptured_and_ambiguous_reject(self):
        for rid,position,token in (('cmpl-on',0,1),('cmpl-one',1,1),('cmpl-one',0,3),('cmpl-one',True,1)):
            with self.assertRaises(ValueError):score_record(self.records(),rid,position,token,3)
        for change in ({'full':None},{'request_row_join':False}):
            records=self.records();records['cmpl-one-0'][0].update(change)
            with self.assertRaises(ValueError):score_record(records,'cmpl-one',0,1,3)
        records=self.records();records['cmpl-one-1']=copy.deepcopy(records['cmpl-one-0'])
        with self.assertRaisesRegex(ValueError,'SINGLE_REQUEST'):score_record(records,'cmpl-one',0,1,3)


if __name__=='__main__':unittest.main()
