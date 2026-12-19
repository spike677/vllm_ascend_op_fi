import unittest
from tools.service_validation.ep_route_contrast import contrast,prefill


def case(key='control'):
    scores=['D']*4+['a','b','c','D']
    sample=dict(index=0,input_sha256='digest',response=dict(usage=dict(prompt_tokens=3,prompt_tokens_details=dict(cached_tokens=0))))
    def member(i):
        source=[[key,0,j,s] for j,s in enumerate('abc')] if i else [None]
        return dict(source=source,valid_by_engine=[0,3],extent=4,valid_rows=3,
                    score_rows=scores,ids=[[-1,-1]]*4+[[0,1],[0,2],[1,2],[-1,-1]],
                    before_scores='abc',selector_input='abc',selected_weights='wt',
                    layer=0,branch='AllGather',run='run',boot=str(i),rank=i,
                    tp=[i],column=[0,1],ep=[0,1],step=3)
    return sample,[member(0),member(1)]


class ContrastTest(unittest.TestCase):
    def setUp(self):
        self.a=prefill(*case())
        self.b=dict(prefill(*case('trial')),operand='rounded')

    def test_meanings(self):
        self.b['selected']=[[0,2],[2,0],[1,2]]
        result=contrast(self.a,self.b)
        self.assertEqual([result[k] for k in ('membership','order_only','unchanged')],[1,1,1])
        self.assertEqual(result['examples'],[dict(position=0,lost=[1],gained=[2])])

    def test_weights_are_not_ids(self):
        result=contrast(self.a,dict(self.b,weights='other'))
        self.assertTrue(result['weights_differ'])
        self.assertFalse(result['membership_observed'])

    def test_prefix_unknown_or_warm(self):
        for details in (None,{},dict(cached_tokens=1)):
            sample,members=case()
            sample['response']['usage']['prompt_tokens_details']=details
            with self.assertRaisesRegex(ValueError,'PROMPT_CACHE'):
                prefill(sample,members)

    def test_context(self):
        for k in ('engine','extent','prompt','index','before','rows','n'):
            with self.subTest(k=k):
                self.assertFalse(contrast(self.a,dict(self.b,**{k:None}))['comparable'])
        self.assertEqual(contrast(self.a,dict(self.b,operand='abc'))['reason'],'UNCHANGED_SCORES')

    def test_same_instance_control(self):
        for k in ('request','members'):
            with self.assertRaisesRegex(ValueError,'INSTANCE_OR_REQUEST'):
                contrast(self.a,dict(self.b,**{k:'control'}))
        with self.assertRaisesRegex(ValueError,'CONTROL_CHANGED'):
            contrast(dict(self.a,operand='bad'),self.b)
        with self.assertRaisesRegex(ValueError,'LOGICAL_IDS'):
            contrast(self.a,dict(self.b,selected=[[0,0],[1,2],[2,1]]))

    def test_do_not_guess_positions(self):
        for i,value in enumerate(('second',1,0,'unrelated')):
            sample,members=case()
            members[1]['source'][1][i]=value
            with self.assertRaisesRegex(ValueError,'PROMPT_POSITIONS'):
                prefill(sample,members)
        sample,members=case()
        sample['response']['usage']['prompt_tokens']+=1
        with self.assertRaisesRegex(ValueError,'PROMPT_SPAN'):
            prefill(sample,members)
