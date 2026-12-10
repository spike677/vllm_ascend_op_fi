import copy
import unittest
from tools.review_daily_window import flatten,audit


class DailyReviewTests(unittest.TestCase):
    def output(self):
        return dict(nonfinite=False,choices=[dict(index=i,text=str(i),message=None,finish_reason='length') for i in range(8)],
            logits=[dict(rank=r,requests=[dict(index=[i],steps=[dict(logits_sha256='a'*64,request_row_join=True)]) for i in reversed(range(8))]) for r in (0,1)])

    def test_reconstructs_all_batch_choices_without_saved_pass_flag(self):
        rows=flatten(self.output())
        self.assertEqual([r['choices'][0]['index'] for r in rows],list(range(8)))
        self.assertEqual(len(rows),8)

    def test_missing_rank_wrong_join_and_changed_logits_are_rejected(self):
        for mutate,reason in (
            (lambda o:o['logits'].pop(),'RANK_SET'),
            (lambda o:o['logits'][1]['requests'].pop(),'CHOICE_JOIN'),
            (lambda o:o['logits'][1]['requests'][0]['steps'][0].update(logits_sha256='b'*64),'RANK_LOGITS_DIFF'),
            (lambda o:o['logits'][1]['requests'][0]['steps'][0].update(request_row_join=False),'FRAME_JOIN')):
            output=self.output();mutate(output)
            with self.assertRaisesRegex(AssertionError,reason):flatten(output)

    def test_nonfinite_result_still_requires_both_rank_logits(self):
        output=self.output();output.update(nonfinite=True,choices=[])
        self.assertTrue(all(r['nonfinite'] for r in flatten(output)))
        output['logits'][0]['requests'][0]['steps']=[]
        with self.assertRaisesRegex(AssertionError,'FRAME_JOIN'):flatten(output)

    def test_audit_nonzero_never_passes(self):
        from tools.review_daily_window import ZERO
        rows=[dict(rank=r,ok=True,value=dict(owner=None,recovery_required=False,**{k:0 for k in ZERO})) for r in (0,1)]
        audit(rows)
        rows[1]['value']['snapshots']=1
        with self.assertRaisesRegex(AssertionError,'NOT_ZERO'):audit(rows)


if __name__=='__main__':unittest.main()
