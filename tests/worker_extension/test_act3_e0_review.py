import copy,json,unittest
import test_quant_wave_review as fixture
from review_act3_e0 import examine


class E0Review(unittest.TestCase):
    def setUp(self):
        fixture.Review.setUp(self)
        item=self.data['mechanisms'][0];self.data['mechanisms']=[item]
        item['mechanism']='3.act_fn_output_fp16_round';item['status']='TWO_OWNERS_EFFECT_NOT_OBSERVED'
        for scope in item['scopes']:
            scope['warmup']=[copy.deepcopy(scope['normal']),copy.deepcopy(scope['normal'])]
            for rank in scope['probability_changes']:
                for p in rank['positions']:p['probability_values_changed']=False
        self.paths=[]
        for rank in (0,1):
            values=[json.loads(x) for x in (self.root/('quant-saturation-rank'+str(rank)+'.jsonl')).read_text().splitlines()]
            for value in values:
                for e in value['events']:
                    e.update(reference_cpu_exact=True,original_operands_unchanged=True,
                        modified_input_sha256='d'*64,original_input_sha256='c'*64,
                        dynamic_quant_changed_elements=0,dynamic_scale_changed_elements=0,paired_output=dict(changed_elements=0),
                        roundtrip_diagnostic=dict(cpu_roundtrip_exact=True,changed_in_fp16_normal_range=0,
                            original_above_fp16_max=0,produced_nonfinite=0,changed_below_fp16_normal=e['changed'],
                            changed_finite=e['changed'],samples=[]))
            path=self.root/('approved-act_fn_output_fp16_round-rank'+str(rank)+'.jsonl')
            path.write_text(''.join(json.dumps(v)+'\n' for v in values));self.paths.append(path)
        (self.root/'report.json').write_text(json.dumps(self.data))

    def test_e0_is_proven_without_granting_formal_pass(self):
        out=examine(self.root);self.assertEqual(out['status'],'E0_CAUSE_PROVEN',out['issues'])
        self.assertFalse(out['formal_pass']);self.assertEqual(out['effect_status'],'E0')

    def test_wrong_recovery_or_nonzero_qmm_is_not_e0_cause_proof(self):
        p=self.paths[0];rows=[json.loads(x) for x in p.read_text().splitlines()]
        rows[0]['events'][0]['paired_output']['changed_elements']=1
        p.write_text(''.join(json.dumps(v)+'\n' for v in rows))
        self.assertIn('QUANT_QMM_ABSORPTION_NOT_EXACT',examine(self.root)['issues'])
        self.data['mechanisms'][0]['scopes'][0]['fault']['trace'][0]['hidden'][0][0]['sha256']='f'*64
        (self.root/'report.json').write_text(json.dumps(self.data))
        self.assertIn('REPEATED_FULL_HIDDEN_LOGITS_NOT_EXACT',examine(self.root)['issues'])
