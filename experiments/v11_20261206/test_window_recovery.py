import copy
import unittest
from dcatpfi_tools.b3_window_recovery import calibrate, assess


def result(nll=1., output='a', sha='a'):
    return dict(nonfinite=False, output_sha256=output*64, nll_scores=[dict(
        choice_index=i, position=0, token_id=42+i, prefix_sha256=str(i)*64,
        rank_scores=[dict(rank=r, status='FINITE', logprob=-nll-i, logits_sha256=sha*64) for r in (0,1)]) for i in (0,1)])


class WindowRecoveryTests(unittest.TestCase):
    def test_exact_policy_and_no_tolerance_for_deterministic_baseline(self):
        x=result();e=calibrate(x,[x,x,x],'boot-plan',(0,1))
        self.assertEqual(e['method'],'bitwise')
        self.assertTrue(assess(x,e,'boot-plan',(0,1),phase='restored')['passed'])
        self.assertFalse(assess(result(output='b'),e,'boot-plan',(0,1),phase='restored')['passed'])

    def test_tolerance_is_per_request_and_not_an_effect_gate(self):
        e=calibrate(result(),[result(),result(1.2,'b','b'),result(.9,'c','c')],'id',(0,1))
        r=assess(result(1.1,'d','d'),e,'id',(0,1),phase='restored')
        self.assertTrue(r['passed']);self.assertTrue(r['tolerance_recovery']);self.assertFalse(r['bitwise_proven'])
        f=assess(result(1.1,'d','d'),e,'id',(0,1),phase='fault')
        self.assertTrue(f['effect_below_noise'])
        self.assertFalse(assess(result(1.3),e,'id',(0,1),phase='restored')['passed'])
        out=result();out['nll_scores'][1]['rank_scores'][0]['logprob']=-3
        out['nll_scores'][1]['rank_scores'][1]['logprob']=-3
        self.assertFalse(assess(out,e,'id',(0,1),phase='restored')['passed'])

    def test_fixed_round_count_and_nonfinite_fail_closed(self):
        for n in (0,2,4):
            with self.assertRaisesRegex(ValueError,'THREE'):calibrate(result(),[result()]*n,'id',(0,1))
        x=result();x['nonfinite']=True
        with self.assertRaisesRegex(ValueError,'NONFINITE'):calibrate(x,[result()]*3,'id',(0,1))
        for bad in (None,float('nan'),float('inf')):
            x=result()
            for r in x['nll_scores'][0]['rank_scores']:r['logprob']=bad
            with self.assertRaises(ValueError):calibrate(result(),[x]*3,'id',(0,1))

    def test_identity_order_and_rank_negative_controls(self):
        x=result();e=calibrate(x,[x]*3,'id',(0,1))
        for identity,members in [('different',(0,1)),('id',(1,0))]:
            with self.assertRaisesRegex(ValueError,'IDENTITY'):assess(x,e,identity,members,phase='restored')
        for mutation in ('prefix','rank','duplicate','divergence'):
            y=copy.deepcopy(x)
            if mutation=='prefix':y['nll_scores'][0]['prefix_sha256']='b'*64
            if mutation=='rank':y['nll_scores'][0]['rank_scores'].pop()
            if mutation=='duplicate':y['nll_scores'].append(y['nll_scores'][0])
            if mutation=='divergence':y['nll_scores'][0]['rank_scores'][0]['logprob']=-2
            with self.assertRaises(ValueError):assess(y,e,'id',(0,1),phase='restored')
        e['method']='observed_per_request_nll_range'
        with self.assertRaisesRegex(ValueError,'SHA'):assess(x,e,'id',(0,1),phase='restored')

if __name__=='__main__':unittest.main()
