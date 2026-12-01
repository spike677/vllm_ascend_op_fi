import copy,unittest
from gates import deterministic_repeats,eligible_alias,continuous_counts,blocksize_attribution

class NewGates(unittest.TestCase):
    def test_four_repeats_and_alignment(self):
        rank={'schedule':[{'ids':['a'],'counts':[1],'computed':[8],'lengths':[8],'decode':True,'prompts':['hash']}],
              'logits':[{'sha256':'x','hidden_sha256':'y','finite':True,'hidden_finite':True}]}
        row={'ranks':[dict(rank,rank=i) for i in (0,1)],'outputs':[{'text':'ok','token_ids':[1]}]}
        runs=[copy.deepcopy(row) for _ in range(4)]
        runs[1]['ranks'][0]['schedule'][0]['ids']=['new-id']
        self.assertTrue(deterministic_repeats(runs)['passed'])
        runs[2]['ranks'][0]['schedule'][0]['computed']=[9]
        self.assertIn('SCHEDULING_DIFFERS',deterministic_repeats(runs)['issues'])
        self.assertFalse(deterministic_repeats(runs[:3])['passed'])

    def test_nonfinite_never_stable(self):
        r={'ranks':[{'rank':i,'schedule':[{}],'logits':[{'finite':False,'hidden_finite':True}]} for i in (0,1)]}
        self.assertFalse(deterministic_repeats([r]*4)['passed'])

    def test_alias_requires_every_link(self):
        fields=eligible_alias({})['missing'];good=dict.fromkeys(fields,True)
        self.assertTrue(eligible_alias(good)['passed'])
        for f in fields:self.assertFalse(eligible_alias(dict(good,**{f:False}))['passed'])

    def test_all_eligible_calls_need_consumers(self):
        ranks=[dict(rank=i,eligible=88,native_hits=88,qmm_consumed=88,failed=0) for i in (0,1)]
        self.assertTrue(continuous_counts(ranks));ranks[1]['qmm_consumed']=87
        self.assertFalse(continuous_counts(ranks))

    def test_configuration_is_not_operator_size(self):
        a=dict(repeat_exact=True,fia_block_size=128)
        b=dict(a,first_difference='first_full_attention.fia.output',fia_inputs_equal=True,earlier_layers_equal=True)
        self.assertFalse(blocksize_attribution(a,b))
        b['fia_block_size']=256;self.assertTrue(blocksize_attribution(a,b))
        b['earlier_layers_equal']=False;self.assertFalse(blocksize_attribution(a,b))

if __name__=='__main__':unittest.main()
