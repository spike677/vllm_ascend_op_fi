"""The number of front-end requests and the EP group width are not batch sizes."""
from unittest import TestCase

from ep_schedule import cohorts


def row(*requests):
    fields = requests or (('f', 1),)
    total = sum(n for _, n in fields)
    return dict(profile=False, local=total, returned=total,
                scheduler=dict(dummy=not requests, total=total, profile=False,
                               requests=[key * 64 for key, _ in fields],
                               counts=[n for _, n in fields]))


def usage(n):
    return [dict(prompt_tokens=4, completion_tokens=2, total_tokens=6,
                 prompt_tokens_details=dict(cached_tokens=0)) for _ in range(n)]


class Schedule(TestCase):
    def test_pair_independent(self):
        frames = [(row(('1',4)),row(('2',4))), (row(('1',1)),row(('2',1)))]
        result = cohorts(frames,usage(2))
        self.assertEqual(result['peak_members'], [1,1])
        self.assertEqual(result['histogram'], {'both_single':2})

    def test_mixed(self):
        def compare(*middle):
            frames = [(row(('1',4)),row()), (row(*middle),row()), (row(('2',1)),row())]
            return cohorts(frames,usage(2))
        a = compare(('1',1),('2',4))
        self.assertEqual(a,compare(('2',4),('1',1)))
        self.assertEqual(a['mixed_steps'], [2])
        self.assertEqual(a['peak_members'], [2,0])

    def test_request_on_both_engines(self):
        with self.assertRaisesRegex(ValueError,'EP_REQUEST_SOURCE'):
            cohorts([(row(('1',4)),row(('1',1)))],usage(1))

    def test_repeated_prompt(self):
        with self.assertRaisesRegex(ValueError,'EP_REQUEST_SEQUENCE'):
            cohorts([(row(('1',4)),row()),(row(('1',4)),row())],usage(1))

    def test_same_total_wrong_steps(self):
        with self.assertRaisesRegex(ValueError,'EP_REQUEST_SEQUENCE'):
            cohorts([(row(('1',1)),row()),(row(('1',4)),row())],usage(1))

    def test_missing_last(self):
        with self.assertRaisesRegex(ValueError,'EP_REQUEST_SEQUENCE'):
            cohorts([(row(('1',4)),row())],usage(1))

    def test_prefix_hits_not_a_cold_baseline(self):
        u = usage(1)
        u[0]['prompt_tokens_details']['cached_tokens'] = 2
        with self.assertRaisesRegex(ValueError,'EP_COLD_PROTOCOL'):
            cohorts([],u)
