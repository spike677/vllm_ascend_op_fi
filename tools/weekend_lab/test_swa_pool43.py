"""The reviewed SWA association must not turn into a general capacity exemption."""
import unittest
from copy import deepcopy
from pathlib import Path

from role_join24 import compare_rotary_capacity, load


@unittest.skipUnless(all((Path('.codex-tmp/dcat-blue-1215-service-' + tag) / 'evidence.tar.gz').is_file()
                         for tag in ('vk15','vke15')), 'paired offline archives required')
class Pair(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        env, actual, archive, _ = load('vk15', False)
        measured, details, source, _ = load('vke15', True)
        assert env == measured
        cls.inputs = {name: (row, details[name], env, archive, source) for name, row in actual.items()}

    def test_matched_pair_only(self):
        for data in self.inputs.values():
            association = compare_rotary_capacity(*data)
            self.assertFalse(association['transfer_physical_slots'])
            self.assertFalse(association['formal_and_measurement_identical'])
            with self.assertRaisesRegex(ValueError, 'BINDING_DRIFT'):
                compare_rotary_capacity(*data[:-1], 'another')

    def test_reject_one_rank_drift(self):
        for data in self.inputs.values():
            for field, value in (('consumer', 'other'), ('overlap', False)):
                edited = deepcopy(data)
                edited[1]['dispatch']['1']['dispatch'][field] = value
                with self.assertRaisesRegex(ValueError, 'SWA_IDENTITY'):
                    compare_rotary_capacity(*edited)
            edited = deepcopy(data)
            edited[1]['dispatch']['0']['replica']['geometry'][1] = 64
            with self.assertRaisesRegex(ValueError, 'SWA_IDENTITY'):
                compare_rotary_capacity(*edited)

    def test_reject_formal_page_used_in_smaller_pool(self):
        for data in self.inputs.values():
            edited = deepcopy(data)
            sample = next(iter(edited[1]['sample_by_rank']['1'].values()))
            if 'mapping' in sample:
                sample['mapping'][0][0] = 9058
            else:
                sample['reads'][0]['page'] = 9058
                if 'destination' in sample['reads'][0]:
                    sample['reads'][0]['destination']['page'] = 9058
            with self.assertRaisesRegex(ValueError, 'POOL_RANGE'):
                compare_rotary_capacity(*edited)
