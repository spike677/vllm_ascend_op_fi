import copy,unittest
from rc1_acceptance_review import suite_review,audit_zero,shown_targets


class AcceptanceReviewTests(unittest.TestCase):
    def test_show_unsupported_keeps_product_reason_and_missing_rank_fails(self):
        rows=[dict(rank=r,ok=True,value=dict(supported=False,reason='B3_ACCEPTANCE_EVIDENCE_IMPLEMENTATION_PENDING')) for r in (0,1)]
        with self.assertRaisesRegex(ValueError,'SHOW_UNSUPPORTED:B3_ACCEPTANCE_EVIDENCE_IMPLEMENTATION_PENDING'):
            shown_targets(dict(ranks=rows),[0,1])
        with self.assertRaisesRegex(ValueError,'SHOW_RANK_SET'):shown_targets(dict(ranks=rows[:1]),[0,1])
        for row in rows:row['value']=dict(targets=[dict(name='layer0')])
        self.assertEqual(shown_targets(dict(ranks=rows),[0,1]),{0:{'layer0'},1:{'layer0'}})
        rows[1]['value']['targets']=[]
        with self.assertRaisesRegex(ValueError,'SHOW_TARGETS_MISSING'):shown_targets(dict(ranks=rows),[0,1])

    def unit(self,i,changed=False):
        return dict(owner='owner'+str(i),checks=[dict(restored=True,answer_changed=changed,nonfinite=False)],
                    trace_status='GROUP_TRACES_VERIFIED',counts=[dict(rank=r,passed=True) for r in (0,1)],
                    audit_zero=True,duplicate_inject_refused=True)

    def test_effect_is_aggregate_but_no_recovery_or_rank_can_be_skipped(self):
        units=[self.unit(i,i==5) for i in range(8)]
        self.assertEqual(suite_review(units,8,[0,1])['status'],'EVIDENCE_COLLECTED')
        for field,value in [('audit_zero',False),('counts',[dict(rank=0,passed=True)]),('duplicate_inject_refused',False)]:
            bad=copy.deepcopy(units);bad[1][field]=value
            self.assertEqual(suite_review(bad,8,[0,1])['status'],'FAILED')
        self.assertEqual(suite_review(units[:7],8,[0,1])['status'],'INCOMPLETE')
        units[0]['checks'][0]['restored']=False
        self.assertEqual(suite_review(units,8,[0,1])['status'],'FAILED')

    def test_no_effect_single_owner_or_pending_trace_cannot_register(self):
        units=[self.unit(i) for i in range(8)]
        self.assertEqual(suite_review(units,8,[0,1])['status'],'FAILED')
        units[3]['checks'][0]['nonfinite']=True
        for u in units:u['owner']='same'
        self.assertEqual(suite_review(units,8,[0,1])['status'],'FAILED')
        for i,u in enumerate(units):u['owner']=str(i)
        result=suite_review(units,8,[0,1])
        self.assertEqual(result['status'],'EVIDENCE_COLLECTED');self.assertFalse(result['qualification_granted'])


if __name__=='__main__':unittest.main()
