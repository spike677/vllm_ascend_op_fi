import copy,unittest
from score_v3_history import summarize
import test_score_v3_prospective as fixtures

class Tests(unittest.TestCase):
    def fixture(self):
        p,rows=fixtures.Tests().fixture()
        for row in rows:row.update(window='w80',window_started_at='2026-12-12T04:00:00+08:00')
        retry=dict(rows[2],window='w81',window_started_at='2026-12-12T05:00:00+08:00',status='PASSED',injection_proven=True,recovery_proven=True)
        return p,rows+[retry]

    def test_first_failure_stays_visible_after_repair(self):
        p,rows=self.fixture();r=summarize(p,list(reversed(rows)))
        self.assertEqual(r['first_attempt']['counts']['PREDICTED_OPEN_BUT_VALIDATION_FAILED'],1)
        self.assertEqual(r['latest_reviewed_attempt']['counts'].get('PREDICTED_OPEN_BUT_VALIDATION_FAILED',0),0)
        self.assertEqual(len(r['history']['2']),2)

    def test_later_unresolved_does_not_select_earlier_success(self):
        p,rows=self.fixture();rows[-1].update(internal_name='0',status='UNRESOLVED')
        r=summarize(p,rows);self.assertEqual(r['latest_reviewed_attempt']['rows'][0]['outcome'],'UNRESOLVED')

    def test_duplicates_bad_time_or_identity_refuse(self):
        for mode in ('duplicate','time','identity','ambiguous'):
            p,rows=self.fixture()
            if mode=='duplicate':rows.append(copy.deepcopy(rows[0]))
            elif mode=='time':rows[-1]['window_started_at']='2026-12-12T04:00:00'
            elif mode=='identity':rows[-1]['model_config_sha256']='wrong'
            else:rows[-1]['window_started_at']=rows[2]['window_started_at']
            with self.subTest(mode=mode),self.assertRaises(AssertionError):summarize(p,rows)

if __name__=='__main__':unittest.main()
