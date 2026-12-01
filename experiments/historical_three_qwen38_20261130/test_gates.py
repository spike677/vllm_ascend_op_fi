import copy,unittest
from gates import deterministic_repeats,eligible_alias,continuous_counts,blocksize_attribution,capture_reference_valid,numeric_answer_correct,eligible_quant_step,batch_fallback_coverage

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

    def test_format_is_not_an_answer_anomaly(self):
        self.assertTrue(numeric_answer_correct('Result: [1; 2; 3].','1,2,3'))
        self.assertFalse(numeric_answer_correct('1,2','1,2,3'))
        self.assertFalse(numeric_answer_correct('1,3,2','1,2,3'))
        self.assertTrue(numeric_answer_correct('7093158264 4098217365 0048291736','709315826440982173650048291736'))

    def test_capture_cannot_use_failed_or_incomplete_reference(self):
        good=dict(status='ANSWER_ANOMALY_PROVEN',answer_anomaly_indices=[0],repeat_exact=True,recovery_exact=True,counts_complete=True)
        self.assertTrue(capture_reference_valid(good))
        self.assertFalse(capture_reference_valid(dict(good,status='FAILED')))
        self.assertFalse(capture_reference_valid(dict(good,recovery_exact=False)))
        self.assertFalse(capture_reference_valid(dict(good,answer_anomaly_indices=[])))
        fallback=dict(good,status='LOGITS_CHANGE_ONLY',answer_anomaly_indices=[],logits_changed=True)
        self.assertTrue(capture_reference_valid(fallback))
        self.assertFalse(capture_reference_valid(dict(fallback,logits_changed=False)))
        self.assertFalse(capture_reference_valid(dict(fallback,level='L3')))

    def test_mixed_quant_call_contains_decode(self):
        rows=dict(counts=[1,63],computed=[50,0],lengths=[50,1000])
        self.assertTrue(eligible_quant_step('L1',rows))
        self.assertTrue(eligible_quant_step('L2',rows))
        rows['computed']=[0,0]
        self.assertFalse(eligible_quant_step('L1',rows))
        self.assertTrue(eligible_quant_step('L3',rows))

    def test_batch_fallback_requires_all_levels_and_batch_compositions(self):
        base=dict(status='NO_FINAL_ANSWER_ANOMALY_IN_TESTED_CORPUS',answer_anomaly_indices=[],repeat_exact=True,recovery_exact=True,counts_complete=True)
        rows=[dict(base,level=l,mixed=m,corpus='long' if m else 'extended') for l in ('L1','L2','L3') for m in (False,True)]
        self.assertTrue(batch_fallback_coverage(rows))
        self.assertFalse(batch_fallback_coverage(rows[:-1]))
        rows[-1]['recovery_exact']=False
        self.assertFalse(batch_fallback_coverage(rows))

    def test_configuration_is_not_operator_size(self):
        a=dict(repeat_exact=True,fia_block_size=128)
        b=dict(a,first_difference='first_full_attention.fia.output',fia_inputs_equal=True,earlier_layers_equal=True)
        self.assertFalse(blocksize_attribution(a,b))
        b['fia_block_size']=256;self.assertTrue(blocksize_attribution(a,b))
        b['earlier_layers_equal']=False;self.assertFalse(blocksize_attribution(a,b))

if __name__=='__main__':unittest.main()
