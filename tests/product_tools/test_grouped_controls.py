from unittest import TestCase

from tools.service_validation.grouped_controls import difference, summarize


def row(tokens,cache=0):
    return dict(image=0,request='req',prompt='hash',cached=cache,tokens=tokens,
                response_sha='record',logprob=[-1.0]*4,top5_finite=False)


class ShortControls(TestCase):
    def test_first_difference_and_cache(self):
        a,b=row([0,1,2,3]),row([0,1,8,9],3)
        change=difference(a,b)
        self.assertEqual(change['common_generated_prefix'],[0,1])
        self.assertIsNone(change['before_top'])
        self.assertFalse(change['matched_cache'])
        for key in ('image','request','prompt'):
            with self.assertRaisesRegex(ValueError,'SHORT_ALIGNMENT'):
                difference(a,dict(b,**{key:'drift'}))
        self.assertFalse(difference(dict(a,cached=None),dict(b,cached=None))['matched_cache'])

    def test_exclude_wrong_cache_or_deployment(self):
        a,b=row([0,1,2,3]),row([0,1,8,9])
        triplet=dict(label='control',base=a,repeat=a,after=b)
        def group(protocol,n,case):
            return dict(protocol=protocol,loops=[case]*n,archive='archive',image='q',model='q',
                        requests=['subject'],argv=['serve'])
        test=group('q4-grouped-plain',14,dict(triplet,after=dict(b,cached=8)))
        x=group('q4-grouped-scale',2,triplet)
        y=group('q4-grouped-activation',12,triplet)
        summary=summarize(test,x,y)
        self.assertEqual(summary['grouped'][0]['plain_same_cache'],[28,0])
        self.assertEqual(summary['grouped'][0]['prefix_score']['scored_tokens'],2)
        self.assertFalse(summary['causal_attribution'] or summary['qualification_granted'])
        for field in ('model','image','requests','argv'):
            with self.assertRaisesRegex(ValueError,'SHORT_SCOPE'):
                summarize(test,x,dict(y,**{field:'other'}))
