"""Bind this measured page pool to the independently captured formal window."""
from copy import deepcopy
from pathlib import Path
import unittest

from role_join24 import compare_rotary_capacity, load


@unittest.skipUnless(all((Path('.codex-tmp/dcat-blue-1215-service-'+tag)/'evidence.tar.gz').is_file()
                         for tag in ('vt41','vte41')), 'V4.1 tail archives required')
class TailPair(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        env, actual, archive, _ = load('vt41',False)
        menv, details, source, _ = load('vte41',True)
        assert env==menv
        cls.inputs=(actual['kv.tail_corruption'],details['kv.tail_corruption'],env,archive,source)

    def test_only_these_archives(self):
        proof=compare_rotary_capacity(*self.inputs)
        self.assertFalse(proof['transfer_physical_slots'])
        self.assertFalse(proof['formal_and_measurement_identical'])
        with self.assertRaisesRegex(ValueError,'BINDING_DRIFT'):
            compare_rotary_capacity(*self.inputs[:-1],'another')

    def test_one_member_one_field(self):
        for key,val in [('joint_kv',False),('overlap',False),('replay',True)]:
            data=deepcopy(self.inputs)
            data[1]['dispatch']['1']['dispatch'][key]=val
            with self.assertRaisesRegex(ValueError,'SWA_IDENTITY'):
                compare_rotary_capacity(*data)

    def test_must_use_the_smaller_physical_pool_and_actual_preserved_bytes(self):
        for key,val in [('page',9058),('restored','0'*64),('preserved','0'*64),('key','0'*64)]:
            data=deepcopy(self.inputs)
            sample=next(iter(data[1]['sample_by_rank']['0'].values()))
            sample['reads'][0][key]=val
            with self.assertRaises(ValueError):
                compare_rotary_capacity(*data)
