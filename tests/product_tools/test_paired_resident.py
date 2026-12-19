"""CPU-only replay of both real CLI parsers. No restart or qualification."""
from copy import deepcopy
import unittest

import test_ep_resident as scenario
from tools.service_validation import paired_resident as review


class HeldReceipt(unittest.TestCase):
    def test_full_column_evidence(self):
        for registry in (False,True):
            with self.subTest(registry=registry):
                self.check_program(registry)

    def check_program(self,registry):
        case=scenario.ResidentCases()
        try:
            case.setUp()
            data=case.through_cli(registry)
        finally:
            case.doCleanups()
        result=review.replay(**data)
        self.assertTrue(result['stop']['stop_proven'])
        self.assertEqual(result['writes']['logical_projections'],40*256*3)
        self.assertTrue(result['reads']['reader_records_replayed'])
        self.assertEqual((result['reads']['pairs'],result['reads']['remote_to_idle']),(960,480))
        self.assertFalse(result['traffic_released'] or result['qualification_granted']
                         or result['recovery_proven'] or result['counts_as_online_clean'])
        if registry:
            return
        # Both parsers use the same installed control path.
        missing=review.replay(**dict(data,raw_query=None))
        self.assertFalse(missing['reads']['reader_records_replayed'])
        # Change one boundary at a time, retaining all other receipts.
        for section,change in (
            ('opened',lambda r:r['evidence']['prepared'].pop()),
            ('opened',lambda r:r['evidence']['applied'][2].update(boot='foreign')),
            ('opened',lambda r:r['evidence']['attached'][3]['column'].update(installed=False)),
            ('opened',lambda r:r['command'].update(module_glob='*')),
            ('stopped',lambda r:r.update(traffic_released=True)),
            ('stopped',lambda r:r.update(counts_as_online_clean=True)),
            ('stopped',lambda r:r['evidence']['drained_apis']['0'].update(unfinished=1)),
            ('stopped',lambda r:r['evidence']['applied'][0]['column_stop'].update(operation='other')),
            ('stopped',lambda r:r['evidence']['calls'].append(dict(method='resume_scheduler'))),
            ('query',lambda r:r['ranks'][3]['value']['report']['layer_reads'][0].update(calls=99)),
            ('raw_query',lambda rows:rows[0]['report']['columns'][0]['records'][0].update(mlp='0'*64)),
            ('raw_query',lambda rows:rows.reverse())):
            with self.subTest(section=section,change=change):
                part=deepcopy(data[section])
                change(part)
                with self.assertRaises(ValueError):
                    review.replay(**dict(data,**{section:part}))
