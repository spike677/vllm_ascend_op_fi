import copy
import unittest
from contract_c_kv_cases import check_counts


class KVCaseCountsTests(unittest.TestCase):
    def fixture(self):
        fault=[dict(hashes=[dict(rank=r,steps=['a']*n) for r in (0,1)]) for n in (4,8)]
        status=dict(ranks=[dict(rank=r,ok=True,value=dict(failure=None,targets=[dict(applied=12,consumed=10,failed=0)])) for r in (0,1)])
        return status,fault

    def test_prefill_writes_and_actual_decode_cache_reads_count_separately(self):
        check_counts(*self.fixture())

    def test_missing_rank_extra_write_missing_read_or_failure_rejects(self):
        for change in (lambda s:s['ranks'].pop(),
            lambda s:s['ranks'][1]['value']['targets'][0].update(applied=13),
            lambda s:s['ranks'][1]['value']['targets'][0].update(consumed=9),
            lambda s:s['ranks'][1]['value']['targets'][0].update(failed=1)):
            s,f=self.fixture();change(s)
            with self.assertRaises(AssertionError):check_counts(s,f)
