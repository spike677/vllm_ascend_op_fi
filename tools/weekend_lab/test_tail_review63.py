import unittest
import test_qsa_cache34 as q4
import test_v41_cache35 as v41
from fault_injection.b3.service_catalogue import describe


class TailReview(unittest.TestCase):
    setup_path=q4.MainAdapter.setup_path
    step=q4.MainAdapter.step

    def test_measured_41_replays_same_reader_and_slot(self):
        from service_trial21 import digest
        from cache_review34 import q4_wave, q4_samples
        from fault_injection.b3.service_catalogue import describe
        import copy
        recipe=describe('b3.row41.kv_tail_corruption','q4')
        for packed in (False,True):
            self.setup_path('tail_column',256)
            report=self.step(9,packed=packed,direct=packed)
            self.assertEqual(q4_wave(report,{})['read_tail'],1)
            record=q4_samples(recipe,report['examples'])
            for key,value in [('position',1),('restored',digest(b'bad')),('key_after',None),
                              ('width',1),('zeroed',digest(b'bad')),('original_prefix',None)]:
                broken=copy.deepcopy(record)
                next(iter(broken.values()))['reads'][0][key]=value
                with self.assertRaisesRegex(ValueError,'TAIL_'):
                    q4_samples(recipe,broken)
            self.h.detach()

    def test_joint_scope(self):
        v41.JointAdapter.setup_path(self,'tail_column')
        for n in [7,8,9]:
            report=v41.JointAdapter.step(self,n)
        row,=report['examples']['2-multi']['detail']['metrics']['reads']
        from joint_review36 import samples, wave
        self.assertEqual(wave(report,{})['counts']['restored_tail'],3)
        recipe=describe('b3.row41.kv_tail_corruption','v41')
        self.assertTrue(samples(recipe,report['examples']))
        row['key']='0'*64
        with self.assertRaisesRegex(ValueError,'TAIL_JOINT'):
            samples(recipe,report['examples'])

    def test_candidate_only_authorizes_reviewed_scope(self):
        from service_trial21 import (TAIL_WHEEL, TAIL_NAME, MOE_WHEEL,
                                     catalogue, load_targets, reviewed_scope)
        build=dict(sha256=TAIL_WHEEL)
        self.assertEqual(len(catalogue(build)),21)
        self.assertEqual(catalogue(build)-catalogue(dict(sha256=MOE_WHEEL)),{TAIL_NAME})
        for model in ('q4','v41'):
            self.assertEqual(load_targets(TAIL_WHEEL,model),(TAIL_NAME,))
            for op in ('roles','roles-load','roles-measure'):
                self.assertEqual(reviewed_scope(build,dict(model=model,operation=op)),{TAIL_NAME})
            for op in ('multi','multi-measure','roles-long','admission'):
                with self.assertRaisesRegex(ValueError,'NOT_THIS_EXPERIMENT'):
                    reviewed_scope(build,dict(model=model,operation=op))
        for model in ('v41-tp8-ep8','q4-a3'):
            with self.assertRaisesRegex(ValueError,'NOT_THIS_EXPERIMENT'):
                reviewed_scope(build,dict(model=model,operation='roles'))
