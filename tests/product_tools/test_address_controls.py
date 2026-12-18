from unittest import TestCase
from tools.service_validation.grouped_controls import address_controls
from tools.service_validation.build_dedicated import stage


def response(tokens,cache=0):
    return dict(image=0,request='req',prompt='prompt',tokens=tokens,cached=cache,
                response_sha='sha',logprob=[-1.0]*8,top5_finite=True)


def trial(protocol,loops):
    return dict(protocol=protocol,loops=loops,archive='archive',image='image',
                model='model',requests=['request'],argv=['serve'])


class AddressControls(TestCase):
    def setUp(self):
        a=response([1]*8)
        b=response([1]*6+[2,3])
        self.case=dict(label='entry',base=a,repeat=response([1]*4+[3]*4),after=b)
        self.study=trial('kv-address',[self.case]*2)
        self.control=trial('q4-address-plain',[self.case]*14)

    def test_preserve_matched_positions_and_exclude_cold_or_diverged(self):
        def change(**kw):
            return dict(self.case,after=dict(self.case['after'],**kw))
        self.control['loops'][:4]=[change(cached=None),change(cached=3),
            change(tokens=[0]+[1]*5+[2,3]),change(tokens=[1]*6+[2,4])]
        summary=address_controls(self.control,self.study)
        first=summary['entries'][0]
        self.assertEqual(first['position_one_based'],7)
        self.assertEqual(first['by_phase']['after'],
                         dict(same_prefix=11,same_first=11,same_sequence=10))
        self.assertEqual(first['matched_prefix_score']['scored_tokens'],4)
        self.assertEqual(first['same_transition'],11)
        self.assertFalse(summary['causal_attribution'])
        self.assertFalse(summary['qualification_granted'])

    def test_reject_other_protocol_model_and_request(self):
        for delta in (dict(protocol='q4-grouped-plain'),dict(model='other'),
                      dict(loops=self.control['loops'][:-1]),dict(argv=['other'])):
            with self.assertRaisesRegex(ValueError,'ADDRESS_SCOPE'):
                address_controls(dict(self.control,**delta),self.study)
        for delta in (dict(prompt='wrong'),dict(tokens=[1]*4),dict(request='wrong')):
            self.control['loops'][0]=dict(self.case,after=dict(self.case['after'],**delta))
            with self.assertRaisesRegex(ValueError,'ADDRESS_ALIGNMENT'):
                address_controls(self.control,self.study)

    def test_control_never_stages_an_exercise(self):
        for delta in (dict(api_count=2),dict(kv_address=True),dict(qsa_plain=True),
                      dict(tp_sum=True),dict(model='v41',tokenizer_root='x')):
            with self.assertRaises(ValueError):
                stage(None,None,kv_plain=True,**dict({'api_count':1},**delta))
