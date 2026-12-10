import copy
import unittest
from tools.review_daily_window import flatten,audit,review_measurements,historical_identity,HISTORICAL_SHA


class DailyReviewTests(unittest.TestCase):
    def test_subset_allows_only_fixed_hash_checked_extra_references(self):
        references={k:dict(sha256=v) for k,v in HISTORICAL_SHA.items()}
        historical_identity({'a19'},references)
        for changed,reason in (({'a06':references['a06']},'REFERENCE_SET'),
                (dict(references,a20=dict(sha256='0'*64)),'REFERENCE_SET'),
                (dict(references,a06=dict(sha256='0'*64)),'REFERENCE_IDENTITY')):
            with self.assertRaisesRegex(AssertionError,reason):historical_identity({'a19'},changed)

    def test_measurement_replay_checks_batch_replica_and_nonfinite(self):
        rows=[dict(question=0,replica=i,position=0,token_id=7,prefix_sha256='a'*64,
                   rank_scores=[{'rank':0,'sha256':'b'*64},{'rank':1,'sha256':'b'*64}],
                   score=dict(status='FINITE',logprob=-1.0)) for i in range(2)]
        fault=copy.deepcopy(rows)
        for r in fault:r['score']['logprob']=-2.0
        self.assertEqual(review_measurements(rows,fault,rows)['delta_nll'],1.0)
        fault[1]['replica']=0
        with self.assertRaisesRegex(AssertionError,'REFERENCE_CHANGED'):review_measurements(rows,fault,rows)
        fault=copy.deepcopy(rows);fault[0]['score'].update(status='NONFINITE',logprob=None)
        self.assertIsNone(review_measurements(rows,fault,rows)['ppl_ratio'])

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
