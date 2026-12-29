from types import SimpleNamespace as N
from unittest import TestCase
from unittest.mock import Mock

from tools.service_validation.sampling_plain import exercise, WAVES, REPEATS
from tools.service_validation.seeded_review import validate_row


class PlainProtocol(TestCase):
    def test_repeated_or_unseen_clean_drift_is_not_supported(self):
        from tools.service_validation.seeded_review import corroborate
        def record(window,entry,diffs):
            return dict(window=window,entry=entry,diffs=diffs,paired_denom=REPEATS,
                        triplet_denom=5*REPEATS,same_slot=[0,1,2],any_triplet=[2,3,4])
        cfe=record('f','cfe',[0])
        measured=record('m','dcat',[])
        bundle=dict(formal='f',measured='m',matched=[record('f','dcat',[]),cfe,measured])
        self.assertEqual(corroborate(bundle)['pooled'],2)
        cfe['any_triplet'][0]=0
        with self.assertRaisesRegex(ValueError,'UNSEEN_RESPONSE'):
            corroborate(bundle)
        measured['diffs']=[0]
        with self.assertRaisesRegex(ValueError,'REPEAT_DRIFT'):
            corroborate(bundle)


    def test_selected_is_not_necessarily_best(self):
        from tools.service_validation.seeded_review import first_score_gap
        p=dict(top_logprobs=[{' To':-2.5,' ':-.875}],token_logprobs=[-2.5])
        self.assertEqual(first_score_gap(dict(logprobs=p)),1.625)
        p['token_logprobs'][0]=-.5
        self.assertEqual(first_score_gap(dict(logprobs=p)),0)
        p['top_logprobs'][0][' ']=float('nan')
        with self.assertRaisesRegex(ValueError,'SEEDED_FIRST_DISTRIBUTION'):
            first_score_gap(dict(logprobs=p))

    def test_first_draw_and_entire_response_are_independent(self):
        from tools.service_validation.seeded_review import control_support
        r=dict(prompts=[[8,9],[6,7]],tokens=[[1946,3],[7,6]],first_lps=[-1.4,-.8])
        controls=[dict(r,tokens=[[1946,4],[8,1]],first_lps=[-.2,-.1]),
                  dict(r,tokens=[[220,3],[6,6]],first_lps=[-4.,-.6])]
        s=control_support(r,controls)
        self.assertEqual(s['whole_matches'],0)
        self.assertEqual(s['by_choice'][0]['same_id_lp_range'],[-.2,-.2])
        self.assertIsNone(s['by_choice'][1]['same_id_lp_range'])
        with self.assertRaisesRegex(ValueError,'SEEDED_SUPPORT_PROMPTS'):
            control_support(r,[dict(r,prompts=r['prompts'][::-1])])

    def test_exact_replay(self):
        trial=N(PLAIN=True,RANDOM_TRIAL=True,infer=Mock(),SAMPLE={'prompt':list(range(8))})
        exercise(trial,lambda no_plugin: no_plugin)
        calls=trial.infer.call_args_list
        self.assertEqual(len(calls),REPEATS*len(WAVES))
        for i,(label,n) in enumerate(WAVES):
            self.assertEqual(calls[i].args,('seeded-00-'+label,list(range(n))))
            self.assertEqual(calls[i].kwargs['sampling'],i!=0)
        trial.PLAIN=False
        with self.assertRaisesRegex(ValueError,'CONTROL_SERVICE'):
            exercise(trial,lambda n:True)

    def test_reject_unmatched_protocol(self):
        doc=dict(cached=0,prompts=['x'],tokens=[[1]*4],text=['a'],
                 sampling=dict(temperature=0.8,seed=42,ignore_eos=True))
        raw=dict(usage=dict(prompt_tokens_details=dict(cached_tokens=0),prompt_tokens=2,
                            completion_tokens=4),
                 choices=[dict(index=0,token_ids=[1]*4,text='a',finish_reason='length',
                               prompt_token_ids=[8,9],logprobs=dict(token_logprobs=[-0.1]*4))])
        validate_row(doc,raw,count=1,greedy=False)
        for change in (dict(cached=1),dict(tokens=[[2]*4]),dict(sampling=dict(doc['sampling'],seed=0))):
            with self.assertRaisesRegex(ValueError,'SEEDED_BODY'):
                validate_row(dict(doc,**change),raw,count=1,greedy=False)
        raw['choices'][0]['logprobs']['token_logprobs'][2]=-9999
        with self.assertRaisesRegex(ValueError,'SEEDED_SCORE'):
            validate_row(doc,raw,count=1,greedy=False)
