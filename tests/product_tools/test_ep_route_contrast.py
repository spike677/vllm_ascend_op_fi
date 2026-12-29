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


class DeclaredPairTest(unittest.TestCase):
    def setUp(self):
        from fault_injection.b3.service_catalogue import OVERFLOW_NAME, ROUTING_NAME
        self.docs = {}
        self.cycles = []
        for i, (name, suffix) in enumerate(((OVERFLOW_NAME, 'expert_overflow'),
                                            (ROUTING_NAME, 'router_round'))):
            label = 'dcat-' + suffix
            self.cycles.append(dict(variant=name, public='moe.' + suffix, program='dcat',
                                    paths=['layer0', 'layer1'], generation=1 + i * 2))
            sample, records = case(label)
            self.docs[label + '-wave-0'] = [sample]
            for rec in records:
                rec['name'] = name
                if i:
                    rec['selector_input'] = 'rounded'
                    rec['ids'][4] = [1,2]
            self.docs[label + '-query-0'] = dict(ranks=[
                dict(rank=r['rank'], value=dict(report=dict(records=[r]))) for r in records])

    def compare(self):
        from unittest.mock import patch
        from tools.service_validation.ep_route_contrast import first_layer_pair
        # This fixture uses decoded layers. The packet decoder has its own tests.
        def decoded(reports, paths):
            yield paths[0], reports
            raise AssertionError('later layers already have a different upstream context')
        with patch('tools.service_validation.ep_route_review.layer_records', decoded):
            return first_layer_pair(self.docs.__getitem__, self.cycles, (0,1))

    def test_first_layer_only(self):
        result = self.compare()
        self.assertEqual((result['membership'], result['unchanged']), (1,2))
        self.assertFalse(result['off_control'] or result['output_attribution'])
        self.docs['dcat-router_round-wave-0'][0]['response']['usage']['prompt_tokens_details']['cached_tokens']=1
        self.assertEqual(self.compare()['reason'], 'PROMPT_CACHE')

    def test_cross_entry_and_drift(self):
        self.cycles[1]['program']='dcatpfi-registry'
        with self.assertRaisesRegex(ValueError,'SELECTOR_PAIR'):
            self.compare()
        self.cycles[1]['program']='dcat'
        replies=self.docs['dcat-router_round-query-0']['ranks']
        replies[1]['value']['report']['records'][0]['ids'][4]=[2,1]
        with self.assertRaisesRegex(ValueError,'SELECTOR_PEERS'):
            self.compare()
        replies.reverse()
        with self.assertRaisesRegex(ValueError,'SELECTOR_MEMBERS'):
            self.compare()
