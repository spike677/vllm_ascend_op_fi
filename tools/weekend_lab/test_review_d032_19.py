"""Cross-check the per-request audit against synthetic, known operations."""
import copy
import unittest
from types import SimpleNamespace as Obj

from test_squeeze_v2_19 import Runner
from fault_injection.b3.quant_squeeze import Squeeze
from fault_injection.b3.quant_squeeze_v2 import SqueezeV2
from review_d032_19 import check_example,verify,check_progress,check_repeats,audit_sequence


def sample(mode):
    r=Runner()
    scale=64 if mode in ('outlier','transfer_only','requant_scale') else 1
    h=SqueezeV2(r,r.proj,r.ops,Squeeze(mode,scale),measure=True)
    h.attach()
    for i in (1,2,8,8):
        r.execute_model(Obj(num_scheduled_tokens={str(k):k+2 for k in range(i)}))
    h.detach()
    return h.report()


class Audit(unittest.TestCase):
    def test_control_and_five_variants(self):
        for mode in ('control','shared_int8','shared_7','transfer_only','requant_scale','outlier'):
            with self.subTest(mode=mode):
                report=sample(mode)
                verify(report)
                for k in ('1-multi','2-multi','8-multi'):
                    obs=check_example(report,k)
                    if mode=='transfer_only':
                        self.assertEqual(obs['changed_codes'],0)
                        self.assertEqual(obs['new_collisions'],0)
                    if mode.startswith('shared_') and k=='1-multi':
                        self.assertEqual(obs['changed_requests'],0)

    def test_live_reads_bind_each_batch(self):
        for mode in ('shared_int8','control','requant_scale'):
            r=Runner()
            live=SqueezeV2(r,r.proj,r.ops,Squeeze(mode,64 if mode=='requant_scale' else 1))
            live.attach()
            past=None
            for case,n in zip(('one','two','eight','mix'),(1,2,8,2)):
                r.execute_model(Obj(num_scheduled_tokens={str(k):k+2 for k in range(n)}))
                rows=[dict(live.report(),rank=i) for i in (0,1)]
                check_progress(mode,case,past,rows)
                with self.assertRaises(ValueError):
                    check_progress(mode,case,past,[rows[0]])
                with self.assertRaises(ValueError):
                    check_progress(mode,case,past,list(reversed(rows)))
                if past:
                    with self.assertRaises(ValueError):
                        check_progress(mode,case,past,past)
                if mode=='shared_int8' and n==8:
                    other=copy.deepcopy(rows)
                    for report in other:
                        report['attempts'].update(hits=1,skips=2)
                    with self.assertRaisesRegex(ValueError,'SUBSEQUENT_USE'):
                        check_progress(mode,case,past,other)
                past=rows
            live.detach()

    def test_restore_target_fingerprints(self):
        from dcatpfi_trial19 import assert_same_snapshot,fingerprint,FOCUSED
        import torch
        self.assertEqual([k for k,_ in FOCUSED],
                         ['control','requant_scale','requant_scale','transfer_only'])
        target=Obj(weight=torch.tensor([[1,2],[3,4]],dtype=torch.int8),
                   weight_scale=torch.ones(2,dtype=torch.bfloat16))
        def capture():
            return [dict(idle=True,rank=i,**fingerprint(target)) for i in range(2)]
        ref=capture()
        self.assertEqual(ref[0]['weight']['nbytes'],4)
        self.assertEqual(ref[0]['scale']['nbytes'],4)
        assert_same_snapshot(ref,capture())
        for change in (ref[:1],ref[::-1],[ref[0],dict(ref[1],idle=False)]):
            with self.assertRaisesRegex(ValueError,'TARGET_DRIFT'):assert_same_snapshot(ref,change)
        for param in (target.weight,target.weight_scale):
            param[0]+=1
            with self.assertRaisesRegex(ValueError,'TARGET_DRIFT'):assert_same_snapshot(ref,capture())
            param[0]-=1
            assert_same_snapshot(ref,capture())

    def test_repeats_do_not_hide_a_bad_first_reply(self):
        base=[dict(finish='length',prompt_tokens=i+10,tokens=[1,2,3,4]) for i in range(8)]
        first=copy.deepcopy(base)
        first[1]['tokens'][0]=0
        items={'baseline-eight':base,'check-0':first,'check-1':base,
               'check-diff':dict(different_indices=[[1],[]],total=2,reference='baseline-eight')}
        self.assertEqual(check_repeats(items.get,'check',2)['different_indices'],[[1],[]])
        items['check-diff']['different_indices']=[[],[]]
        with self.assertRaisesRegex(ValueError,'B8_DIFF'):check_repeats(items.get,'check',2)
        items['check-1']=base[:-1]
        with self.assertRaisesRegex(ValueError,'B8_REPEAT'):check_repeats(items.get,'check',2)

    def test_partial_window_never_completes(self):
        import tempfile
        from pathlib import Path
        import json
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            r=dict(state=dict(phase='FAILED'))
            (root/'trial.log').write_text('ValueError: D032_OFF_TOKEN_DRIFT')
            one=dict(name='0-control',mode='control',gain=1,restored={'eight':False})
            (root/'0-control-summary.json').write_text(json.dumps(one))
            self.assertEqual(audit_sequence(root,None,r,True),[one])
            self.assertEqual(len(r['not_executed']),6)
            with self.assertRaisesRegex(ValueError,'FINAL'):audit_sequence(root,None,r,False)
            r['state']['phase']='FINISHED'
            with self.assertRaisesRegex(ValueError,'PARTIAL'):audit_sequence(root,None,r,True)
            with self.assertRaisesRegex(ValueError,'CYCLES'):
                audit_sequence(root,lambda n:dict(status='DONE',cycles=[one]),r,False)

    def test_first_number_only(self):
        from audit_sort19 import first_number, minimum
        self.assertEqual(minimum('Sort these integers in ascending order: 10, 4, 32. Answer:'),4)
        self.assertEqual(first_number(' 17, '),17)
        self.assertEqual(first_number(' 10.'),10)
        for partial in (' 17','', ' To sort these integers',' 1.5,','prefix 3,'):
            self.assertIsNone(first_number(partial))
        with self.assertRaisesRegex(ValueError,'PROMPT_FORMAT'):
            minimum('Sort these integers in descending order: 10, 4. Answer:')

    def test_tamper(self):
        base=sample('shared_int8')
        for change in (dict(idle=False),dict(steps=5),dict(missing=True),dict(first_failure='LOST')):
            with self.assertRaises(ValueError):verify(dict(base,**change))
        for field in ('start','q_used','scale_used','normal_elements'):
            report=copy.deepcopy(base)
            rows=report['examples']['8-multi']['detail']['metrics']['per_request']
            if field=='start':rows[0][field]=1
            elif field=='q_used':rows[0][field]=rows[0]['q_before']
            elif field=='scale_used':rows[1][field]['min']=1e5
            else:rows[0][field]=0
            with self.assertRaises(ValueError):check_example(report,'8-multi')


if __name__=='__main__':unittest.main()
