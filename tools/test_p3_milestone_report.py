import unittest
from p3_milestone_report import latest_by_role

class MilestoneTests(unittest.TestCase):
    def test_latest_role_retains_candidate_and_does_not_remove_history(self):
        rows=[dict(role='a',candidate='old',result='REFUSED'),dict(role='b',candidate='old',result='PASSED'),
              dict(role='a',candidate='new',result='PASSED')]
        result=latest_by_role(rows)
        self.assertEqual(len(result),2)
        self.assertEqual(next(x for x in result if x['role']=='a')['candidate'],'new')
        self.assertEqual(rows[0]['result'],'REFUSED')
        self.assertEqual(next(x for x in result if x['role']=='b')['candidate'],'old')

if __name__=='__main__':unittest.main()
