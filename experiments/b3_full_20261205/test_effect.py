import copy
import math
import unittest
from dcatpfi_tools.b3_effect import metric,compare


class EffectTests(unittest.TestCase):
    def rows(self,p):
        return [dict(question=i,position=0,token_id=4,prefix_sha256=str(i),
            score=dict(status='FINITE',logprob=math.log(p)),
            rank_scores=[dict(rank=r,logits_sha256='sha'+str(i),status='FINITE',logprob=math.log(p)) for r in (0,1)])
            for i in range(1,5)]

    def test_probability_ratio_and_restoration_use_fixed_reference(self):
        base=self.rows(.5);fault=self.rows(.25)
        result=compare(base,fault,copy.deepcopy(base))
        self.assertAlmostEqual(result['baseline']['ppl'],2)
        self.assertAlmostEqual(result['delta_nll'],math.log(2))
        self.assertAlmostEqual(result['ppl_ratio'],2)
        fault[0]['prefix_sha256']='other'
        with self.assertRaisesRegex(ValueError,'PREFIX_CHANGED'):compare(base,fault,base)

    def test_nonfinite_effect_retains_restoration_requirement(self):
        base=self.rows(.5);fault=self.rows(.25)
        fault[0]['score']=dict(status='UNDEFINED_NONFINITE_LOGITS',logprob=None)
        result=compare(base,fault,copy.deepcopy(base));self.assertIsNone(result['delta_nll'])
        self.assertIsNone(result['fault']['ppl'])
        restored=copy.deepcopy(base);restored[1]['rank_scores'][1]['logits_sha256']='different'
        with self.assertRaisesRegex(ValueError,'NOT_RESTORED'):compare(base,fault,restored)
        with self.assertRaisesRegex(ValueError,'COUNT_CHANGED'):compare(base,fault[:-1],base)


if __name__=='__main__':unittest.main()
