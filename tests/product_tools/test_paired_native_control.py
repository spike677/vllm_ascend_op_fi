import unittest

from tools.service_validation import paired_native_control as nc


class NativeControl(unittest.TestCase):
    def setUp(self):
        self.row = dict(index=2, input_sha256='request', prompt_sha256='prompt',
                        tokens=[[8, 2, 9, 0], [0, 1, 2, 3], [8, 2, 5, 6]],
                        off_first=2, cached=[0, 0, 0])
        self.observations = [dict(image=2, request='request', prompt='prompt', cached=0, tokens=t)
                             for t in ([8, 2, 9, 0], [8, 3, 5, 6], [8, 2, 5, 7])]

    def test_prefix_and_complete_response_are_distinct(self):
        record = nc.alignment(self.row, self.observations)
        self.assertEqual(record['prefix_aligned'], [0, 2])
        self.assertEqual(record['earlier_divergence'], [1])
        self.assertEqual(record['restored_id_passes'], [2])
        self.assertEqual(record['matching_passes'][2], [])

    def test_skip_cache_before_prefix(self):
        self.observations[2]['cached'] = 128
        record = nc.alignment(self.row, self.observations)
        self.assertEqual(record['prefix_aligned'], [0])
        self.assertEqual(record['restored_id_passes'], [])

    def test_guessed_first_position_rejected(self):
        for step in (1, 3, True, -1, 4):
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, 'PLAIN_FIRST'):
                nc.alignment(dict(self.row, off_first=step), self.observations)

    def test_token_id_not_rendered_label(self):
        ids = [7, 8, 9, 10]
        top = [dict(token='', logprob=x) for x in [-1.5, -0.5, -2, -3, -4]]
        sample = dict(top_logprobs=top, logprob=-0.5)
        item = dict(tokens=ids, response=dict(prompt_token_ids=[42, 85],
                    choices=[dict(token_ids=ids, logprobs=dict(content=[sample]*4))]))
        point = nc._point(item, 1)
        self.assertEqual((point['token'], point['position'], point['top_gap']), (8, 3, 1.0))
        sample['logprob'] = -2
        with self.assertRaisesRegex(ValueError, 'PLAIN_GREEDY'):
            nc._point(item, 1)
        sample['logprob'] = float('nan')
        self.assertNotIn('top_gap', nc._point(item, 1))

    def test_no_control_archive_substitution(self):
        with self.assertRaisesRegex(ValueError, 'PLAIN_ARCHIVE_SHA'):
            nc._Native(b'other', '0'*64)
