"""Negative controls at the live full-K operand and consumer boundaries."""
import unittest
from copy import deepcopy

from fault_injection.b3.service_catalogue import describe
from tools.service_validation import range_evidence as ev
from tools.service_validation import service_trial21 as trial


def part(i):
    width=ev.WIDTH
    n=2*width
    s={p+'_'+edge+'_index': n if p in ('added_vocab','padded_added_vocab') else (i+offset)*width
       for p in ('org_vocab','padded_org_vocab','added_vocab','padded_added_vocab')
       for offset,edge in enumerate(('start','end'))}
    return dict(rank=i,members=[0,1],local_rank=i,tp_size=2,org_vocab_size=n,vocab_size=n,
                org_vocab_size_padded=n,vocab_size_padded=n,weight_rows=width,shard=s)


def group(n=1, skipped=0):
    return {i:dict(role=ev.ROLE,reader=ev.READER,mode=ev.MODE,gain=1,first_failure=None,
                   rejected=0,missing=0,persistent_writes=0,persistent_sha256=None,
                   membership_sha256='b'*64,readers=n,steps=n+skipped,
                   batches={'1-single':n,'0-single':skipped},skipped={'NO_OUTPUT':skipped},
                   attempts=dict(consumed=n+skipped,attempts=n+skipped,hits=n,skips=skipped,failed=0),
                   cancellation=dict(member=i,partition=part(i),joined=n+skipped,partial_skips=skipped,
                       accumulator_proven=False,output_replaced=False,operand_reads=n,received_rows=n,
                       nonfinite=0,nan=0,positive_inf=0,negative_inf=0,finite_nonzero=0,zeros=ev.WIDTH*n))
            for i in (0,1)}


class Recovery(unittest.TestCase):
    def test_no_implicit_recovery_from_exact_idle(self):
        from tools.service_validation.replay.decisions import range_recovery
        for formal,measurement in ((True,False),(False,True),(True,True),(False,False)):
            record=dict(verified=True,exact=dict(idle=True,warm=True))
            refs=[]
            def case(drift):
                return {'validated':[dict(off_token_difference=False),
                                     dict(off_token_difference=drift)]}
            range_recovery(record,case(formal),case(measurement),dict(formal='unreviewed'),None,refs)
            self.assertEqual(record['verified'],not (formal or measurement))
            self.assertEqual(record.get('post_clean'),'pending_review' if formal or measurement else None)
            self.assertNotIn('state_review',record)
            self.assertEqual(refs,[])

    def test_greedy_candidates_do_not_prove_mask_or_row_binding(self):
        from tools.service_validation.range_off import candidates
        tokens=[[4*i+j for j in range(4)] for i in range(3)]
        waves=[[dict(step=t,max_ids=[r[t-i]]) for i,r in reversed(list(enumerate(tokens)))
                if i<=t<i+4] for t in range(6)]
        a=candidates(waves,tokens)
        self.assertEqual(a['assignments'],1)
        self.assertEqual(a['second_first'],[dict(step=1,max_ids=[4])])
        self.assertFalse(a['observed_sampling_mask'] or a['verified_row_binding'])
        waves[1][0]['max_ids']=[9]
        self.assertEqual(candidates(waves,tokens)['assignments'],0)
        # Two placements for a tied maximum stay ambiguous.
        for r in waves[1]:
            r['max_ids']=[1,4]
        a=candidates(waves,tokens)
        self.assertEqual((a['assignments'],len(a['second_first'])),(2,2))
        self.assertFalse(a['verified_row_binding'])
        with self.assertRaises(ValueError):
            candidates(waves[:-1],tokens)


class Evidence(unittest.TestCase):
    def test_pinned_artifact(self):
        build={'sha256':trial.RANGE_WHEEL}
        self.assertIn(ev.NAME,trial.catalogue(build))
        for op in ('roles','roles-load','roles-measure'):
            self.assertEqual(trial.reviewed_scope(build,dict(model='q4',operation=op)),{ev.NAME})
            with self.assertRaises(Exception):
                trial.reviewed_scope(build,dict(model='v41',operation=op))
        self.assertEqual(trial.load_targets(trial.RANGE_WHEEL,'q4'),(ev.NAME,))
        trial.range_checks().recipe_check(describe(ev.NAME,'q4',ev.SITE))

    def test_finite_output_still_proves_operand_read(self):
        p=ev.wave(group(3,1),group(2),micro=False)
        self.assertTrue(p['verified'])
        self.assertFalse(p['accumulator_proven'])
        self.assertEqual(p['by_rank'][1]['operand_reads'],1)
        self.assertEqual(p['by_rank'][1]['consumed'],2)
        self.assertEqual(p['by_rank'][1]['nonfinite'],0)
        ev.recovery(group()[0],0,False)

    def test_skipped_wave_and_missing_or_conflicting_rank(self):
        for case in (group(2,1),{0:group(3)[0]}, {0:group(3)[0],1:group(4)[1]}):
            with self.assertRaises(ValueError):
                ev.wave(case,group(2),micro=False)
        for key,bad in (('operand_reads',2),('member',0),('accumulator_proven',True),
                        ('output_replaced',True),('zeros',2),('partial_skips',1)):
            both=group()
            both[1]['cancellation'][key]=bad
            with self.assertRaises(ValueError):
                ev.wave(both,{0:{},1:{}},micro=False)
        both=group()
        both[1]['physical_recovery']=['unexpected']
        with self.assertRaises(ValueError):
            ev.recovery(both[1],1,False)

    def test_measured_shard(self):
        recipe=describe(ev.NAME,'q4',ev.SITE)
        s=dict(shape=[1,ev.WIDTH],dtype=ev.BF16,nan=0,positive_inf=ev.WIDTH,negative_inf=0,
               zeros=0,finite_nonzero=0,nonfinite=ev.WIDTH)
        f=dict(local=s,received=deepcopy(s),valid_rows=1,start=ev.WIDTH,columns=ev.WIDTH,k=2048,
               exponent=59,product_exponent=118,pattern='half',operands_verified=True,exact_dot=0,
               reference_prefix_exceeds_fp32=True,dispatch=ev.OP,input_backing=4096,
               weight_backing=ev.WEIGHT_BYTES,accumulator_proven=False,output_replaced=False,
               bits_verified=True,local_sha256='0'*64,received_sha256='0'*64)
        def check(**change):
            return ev.samples(recipe,{'1':dict(step=1,read=dict(f,**change))},[],1)
        self.assertEqual(check()['1']['received']['positive_inf'],ev.WIDTH)
        for patch in (dict(received_sha256='1'*64),dict(k=32),dict(start=0),
                      dict(received=dict(s,nan=1)),dict(bits_verified=False),
                      dict(dispatch='mm'),dict(weight_backing=513<<20)):
            with self.assertRaises(ValueError):
                check(**patch)
