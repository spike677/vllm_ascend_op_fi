import unittest
from answer_review import classify


class AnswerRules(unittest.TestCase):
    def test_length_limit_garbage(self):
        self.assertEqual(classify('!' * 512), 'GARBLED_NO_ANSWER')

    def test_product_four_token_garbage(self):
        self.assertEqual(classify('!!!!'), 'GARBLED_NO_ANSWER')

    def test_correct_truncated(self):
        self.assertEqual(classify('Paris is a city on the', correct_prefix=True), 'CORRECT_BUT_TRUNCATED')

    def test_correct_repetitive_suffix(self):
        self.assertEqual(classify('13' + '!' * 30, complete_correct=True), 'CORRECT_WITH_REPETITIVE_SUFFIX')

    def test_fluent_offtopic(self):
        self.assertEqual(classify('Bicycles use wheels.', fluent_offtopic=True), 'FLUENT_OFF_TOPIC')

    def test_partial_answer_is_not_just_truncation(self):
        self.assertEqual(classify('21, 22, 23' + '!' * 30, correct_prefix=True), 'PARTIAL_ANSWER_THEN_GARBAGE')

    def test_no_automatic_judgement_of_fluent_text(self):
        self.assertEqual(classify('The answer is thirteen.'), 'SEMANTIC_REVIEW_REQUIRED')


if __name__ == '__main__':
    unittest.main()
