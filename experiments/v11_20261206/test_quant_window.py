import copy
import unittest
from contract_b_quant_cases import flatten_output


def body():
    return dict(nonfinite=False,choices=[dict(index=i,text=str(i),finish_reason='length') for i in reversed(range(8))],
        logits=[dict(rank=rank,requests=[dict(index=[i],steps=[dict(logits_sha256=str(i)*64)])
                                        for i in reversed(range(8))]) for rank in (0,1)])


class QuantWindowTests(unittest.TestCase):
    def test_b8_alignment_preserves_each_choice_and_rank_hashes(self):
        value=flatten_output(body())
        self.assertEqual([r['choices'][0]['index'] for r in value],list(range(8)))
        self.assertEqual(value[5]['hashes'],[dict(rank=r,steps=['5'*64]) for r in (0,1)])

    def test_nonfinite_retains_all_requests_without_fabricated_answers(self):
        b=body();b['choices']=[];b['nonfinite']=True
        value=flatten_output(b)
        self.assertEqual(len(value),8)
        self.assertTrue(all(r['choices']==[] and r['nonfinite'] for r in value))

    def test_missing_rank_or_mismatched_index_is_rejected(self):
        for change in ('rank','index','sha'):
            b=body()
            if change=='rank':b['logits'].pop()
            elif change=='index':b['logits'][1]['requests'][0]['index']=[99]
            else:b['logits'][1]['requests'][0]['steps'][0]['logits_sha256']='f'*64
            with self.assertRaises(AssertionError):flatten_output(b)


if __name__=='__main__':unittest.main()
