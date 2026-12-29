"""Independent checks for logical key-mass replay and actual reader receipts."""
import copy
import unittest

from tools.service_validation.service_trial21 import MASS_WHEEL, MASS_NAME, mass_checks, reviewed_scope, catalogue

mass = mass_checks()


def recipe(micro):
    return dict(name=MASS_NAME, role=mass.ROLE, row=28, semantic_version='3.0.0',
                mode='first_key_mass', handler='first_key_mass', gain=4,
                scope=mass.layer(micro), consumer=mass.V_READER if micro else mass.Q_READER)


def records(micro):
    def one(seq):
        return dict(request=seq, row=seq*6+4, position=4, group=4, keys=5, first_keys=[0,1,2,3],
                    sink_once=micro, producer='mla_swa' if micro else 'gbsa', scale=0.05,
                    order_sha256='2'*64, pages_sha256='3'*64, heads=32 if micro else 8,
                    denominator_heads=4, query='2'*64, key='e'*64, value=('e' if micro else 'a')*64,
                    native='a'*64, normal='b'*64, fault='c'*64, normalizer='2'*64, replayed='3'*64,
                    numerator='5'*64, fault_normalizer='4'*64, sink_mass='0'*64, maximum='7'*64,
                    normal_to_native=dict(count=1, l1=0.125, maximum=0.125),
                    replay_to_normal=dict(count=2, l1=0.5, maximum=0.25),
                    replay_to_native=dict(count=2, l1=0.375, maximum=0.25))
    metrics = dict(reader='inverse_partial_rotary' if micro else 'aten::mul',
                   projection='_project_output' if micro else 'o_proj',
                   rows=[one(0), one(1)], spans=[[0,6],[6,12]], source='1'*64, used='2'*64,
                   after='5'*64, changed=4, changed_rows=2)
    return {'2-multi':dict(step=4, source='1'*64, output='5'*64,
                           per_request_output=['6'*64,'7'*64], detail=dict(code='CHANGED',metrics=metrics))}


def summary():
    return dict(role=mass.ROLE, mode=mass.MODE, gain=4, reader=mass.Q_READER, persistent_writes=0,
                deliveries={'aten::mul':1}, producers={'gbsa':2}, skipped={}, batches={'2-multi':1},
                padding=0, missing=0, rejected=0, first_failure=None, membership_sha256='1'*64,
                attempts=dict(attempts=1,consumed=1,hits=1,skips=0,failed=0))


class ReplayEvidence(unittest.TestCase):
    def test_scope(self):
        built = dict(sha256=MASS_WHEEL)
        self.assertEqual(len(catalogue(built)),29)
        for model in ('v41','q4'):
            for op in ('roles','roles-load','roles-measure'):
                self.assertEqual(reviewed_scope(built,dict(model=model,operation=op)),{MASS_NAME})
            with self.assertRaises(ValueError):
                reviewed_scope(built,dict(model=model,operation='roles-long'))

    def test_no_cross_request_and_no_sink_replay(self):
        for micro in (False,True):
            sample=mass.samples(recipe(micro),records(micro))
            ranks={'0':sample,'1':copy.deepcopy(sample)}
            mass.cross_samples(ranks)
            ranks['1']['2-multi']['step']+=1
            with self.assertRaises(ValueError):
                mass.cross_samples(ranks)
            for change in (dict(row=4),dict(request=0),dict(keys=4),dict(first_keys=[0,0,2,3]),
                           dict(sink_once=not micro),dict(normalizer='4'*64),
                           dict(fault='b'*64),dict(denominator_heads=0),
                           dict(normal_to_native=dict(count=2,l1=0.5,maximum=0.25))):
                bad=records(micro)
                bad['2-multi']['detail']['metrics']['rows'][1].update(change)
                with self.assertRaises(ValueError):
                    mass.samples(recipe(micro),bad)

    def test_continuity_and_membership(self):
        raw={0:summary(),1:summary()}
        zero={0:{},1:{}}
        self.assertTrue(mass.wave(raw,zero,micro=False)['verified'])
        with self.assertRaises(ValueError):
            mass.wave(raw,raw,micro=False)
        for change in (dict(deliveries={}),dict(membership_sha256='e'*64),
                       dict(producers={'mla_swa':2}),dict(persistent_writes=1),dict(first_failure='reset')):
            with self.assertRaises(ValueError):
                mass.wave({0:summary(),1:{**summary(),**change}},zero,micro=False)
