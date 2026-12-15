"""Test immutable review inputs without requiring a device or workspace archives."""
import copy
import unittest

from role_gates24 import ROOT, read, matched_routes, expected_argv, reviewed_recovery
from role_native24 import worker_pids


class Window(unittest.TestCase):
    def test_log_rank_pairs(self):
        for suffix in ('','_EP{}'):
            lines=['(Worker_TP%d%s pid=%d)'%(i,suffix.format(i),99+i) for i in (1,0)]
            self.assertEqual(worker_pids(' '.join(lines*3)),{0:99,1:100})

    def test_incomplete_ambiguous_and_foreign(self):
        part='(Worker_TP0_EP0 pid=99)'
        for suffix in ('','(Worker_TP1_EP1 pid=99)','(Worker_TP1 pid=100)',
                       '(Worker_TP1_EP2 pid=100)','(Worker_TP1_EP1 pid=100)(Worker_TP0_EP0 pid=102)',
                       '(Worker_TP1_EP1 pid=100)(Worker_TP2_EP2 pid=101)'):
            with self.assertRaisesRegex(RuntimeError,'TP2_LOG'):
                worker_pids(part+suffix)

    def test_actual_user_command(self):
        usage=(ROOT/'native-dev8.md').read_text(encoding='utf8')
        args=expected_argv(usage,'v41',True)
        for opt in ('--max-model-len','--max-num-batched-tokens'):
            self.assertEqual(args[args.index(opt)+1],'8192')
        self.assertEqual(args[args.index('--max-num-seqs')+1],'8')
        with self.assertRaises(ValueError):
            expected_argv(usage,'q4',True)
        with self.assertRaises(ValueError):
            expected_argv(usage.replace('--max-num-seqs 8','--max-num-seqs 1'),'v41',True)


class Evidence(unittest.TestCase):
    def test_missing_and_mixed_routes(self):
        names=read(ROOT/'catalogue-dev8.json')['public']
        doc=read(ROOT/'qt8-review.json')
        proof=read(ROOT/'qt8-join.json')['variants']
        def verify(v):
            return matched_routes('q4',v,names,proof)
        self.assertEqual(verify(doc),11)
        for change in (dict(audit=False),dict(consumer='other'),dict(public='norm.variance_over'),
                       dict(real_elf=True),dict(measured_native=True),dict(mode='dcat')):
            x=copy.deepcopy(doc)
            x['validated'][0].update(change)
            with self.assertRaises(ValueError):
                verify(x)
        x=copy.deepcopy(doc)
        x['validated'][0]['ranks'][1]['waves'][1]['consumed']=0
        with self.assertRaises(ValueError):
            verify(x)

    def test_no_reuse_on_new_drift_or_changed_artifact(self):
        gates=read(ROOT/'qt8-gates.json')
        controls=gates['control']
        stress=gates['load']
        joined=read(ROOT/'qt8-join.json')
        self.assertTrue(reviewed_recovery(controls,stress,joined))
        for changed in (dict(idle_within_control=False),dict(outputs_sha256='0'*64),
                        dict(repeat_after_clean={'mixed':[1]})):
            with self.assertRaises(ValueError):
                reviewed_recovery(dict(controls,**changed),stress,joined)
        with self.assertRaises(ValueError):
            reviewed_recovery(controls,dict(stress,archive='0'*64),joined)
