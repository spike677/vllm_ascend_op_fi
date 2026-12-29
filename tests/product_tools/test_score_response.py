import unittest
from tools.service_validation.score_response import selected_scores


class WireTests(unittest.TestCase):
    def setUp(self):
        self.doc = dict(score_request=dict(logprobs=1,returned=[1],token_ids=True),
                        prompts=[[55,66]],tokens=[[10]])
        self.raw = dict(index=0,prompt_token_ids=[55,66],token_ids=[10],
                        logprobs=dict(tokens=['token_id:10'],token_logprobs=[-1.9],
                                      top_logprobs=[{'token_id:10':-1.9,'token_id:11':-.2}]))

    def test_nonmaximum(self):
        self.assertEqual(selected_scores(self.doc,[self.raw])[0]['finite'],1)

    def test_mismatched_id_and_score(self):
        for change,why in [(dict(tokens=['token_id:11']),'TOKEN_IDS'),
                           (dict(token_logprobs=[-.2]),'SELECTED_SCORE'),
                           (dict(top_logprobs=[{'token_id:11':-.2}]),'SELECTED_SCORE')]:
            row=dict(self.raw,logprobs=dict(self.raw['logprobs'],**change))
            with self.assertRaisesRegex(ValueError,why):
                selected_scores(self.doc,[row])

    def test_missing_never_becomes_finite(self):
        self.doc['score_request']['returned']=[0]
        self.assertEqual(selected_scores(self.doc,[dict(self.raw,logprobs=None)])[0]['finite'],0)
        with self.assertRaisesRegex(ValueError,'WIRE_COUNT'):
            selected_scores(self.doc,[self.raw])

    def test_wrong_prompt_and_choices(self):
        for change in (dict(index=2),dict(prompt_token_ids=[66,55]),dict(token_ids=[11])):
            with self.assertRaisesRegex(ValueError,'WIRE_CHOICE'):
                selected_scores(self.doc,[dict(self.raw,**change)])
