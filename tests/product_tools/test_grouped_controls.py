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

    def test_persistent_direction_uses_both_cached_prefixes(self):
        from tools.service_validation.grouped_controls import resident_controls
        a,b=row([0,1,2,3]),row([0,1,8,3])
        event=dict(base=a,repeat=a,after=b)
        x=dict(protocol='q4-grouped-plain',archive='ref',image='q',model='q',
               requests=list(range(7)),argv=['serve'])
        ref=dict(x,loops=[event]*10+[dict(event,base=b,after=a),
                      dict(event,base=row([9,1,2,3])),dict(event,after=dict(b,cached=1)),
                      dict(event,after=dict(b,cached=None))])
        study=dict(x,protocol='q4-w13-snapshots',archive='obs',
                   loops=[dict(event,label=k+'-scale_corruption') for k in ('dcat','cfe')])
        old=resident_controls(ref,study)
        entry=old['entries'][0]
        self.assertEqual((entry['aligned'],entry['same_transition'],entry['opposite_transition']),(11,10,1))
        self.assertFalse(old['causal_attribution'] or old['qualification_granted'])
        for prop,change in (('loops',study['loops'][::-1]),('requests',list(reversed(range(7))))):
            with self.assertRaisesRegex(ValueError,'RESIDENT'):
                resident_controls(ref,dict(study,**{prop:change}))
        study['loops'][0]['after']=dict(b,cached=1)
        self.assertNotIn('aligned',resident_controls(ref,study)['entries'][0])
