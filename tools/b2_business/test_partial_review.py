import unittest
from tools.b2_business.review_registration import selected_jobs


class PartialReviewTests(unittest.TestCase):
    def setUp(self):
        self.job={'demos':[{'row':0,'mechanism':'completed'},{'row':1,'mechanism':'failed'}]}
        self.window={'status':'FAILED','isolation_removed':True}

    def test_failure_cannot_silently_become_whole_window_pass(self):
        with self.assertRaisesRegex(ValueError,'EXPLICIT_COMPLETE_ITEMS'):
            selected_jobs(self.window,self.job)

    def test_explicit_selection_preserves_original_row(self):
        self.assertEqual(selected_jobs(self.window,self.job,['completed']),[self.job['demos'][0]])

    def test_active_unknown_or_duplicate_selection_refuses(self):
        with self.assertRaisesRegex(ValueError,'CLOSED_WINDOW'):
            selected_jobs(dict(self.window,isolation_removed=False),self.job,['completed'])
        for names in ([],['unknown'],['completed','completed']):
            with self.assertRaisesRegex(ValueError,'EXPLICIT_WINDOW_MECHANISMS'):
                selected_jobs(dict(self.window,status='PASSED_AWAIT_INDEPENDENT_REVIEW'),self.job,names)


if __name__=='__main__':unittest.main()
