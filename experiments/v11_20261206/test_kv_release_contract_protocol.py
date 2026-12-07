import copy
import unittest

from fault_injection.b3.kv_release_contract_protocol import validate_acks


def fixture(members):
    payload=dict(sequence=7,request_id='request-a',request_generation='generation-a',world_size=len(members),pages=[[2,11],[2,17]])
    rows=[dict(rank=r,sequence=7,request_id='request-a',request_generation='generation-a',acknowledged=True,
        device_readers_complete=True,bytes_restored=True,request_leases=0) for r in members]
    return payload,rows


class KVReleaseProtocolTests(unittest.TestCase):
    def test_tp1_tp4_tp8_actual_noncontiguous_members(self):
        for members in ((4,),(1,3,5,7),tuple(range(8,16))):
            payload,rows=fixture(members)
            self.assertTrue(validate_acks(members,'before_free',payload,list(reversed(rows)))['allocator_may_run'])
            self.assertFalse(validate_acks(members,'before_execute',payload,rows)['allocator_may_run'])

    def test_single_rank_late_missing_duplicate_restarted_or_failed_blocks_free(self):
        members=(1,3,5,7);payload,rows=fixture(members)
        mutations=[lambda x:x.pop(),lambda x:x.append(copy.deepcopy(x[0])),
            lambda x:x[1].update(rank=1),lambda x:x[1].update(sequence=6),
            lambda x:x[1].update(request_generation='restarted'),lambda x:x[1].update(request_id='other'),
            lambda x:x[1].update(acknowledged=False),lambda x:x[1].update(bytes_restored=False),
            lambda x:x[1].update(device_readers_complete=False),lambda x:x[1].update(request_leases=1),
            lambda x:x[1].update(request_leases=False),lambda x:x[1].update(rank=True)]
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                bad=copy.deepcopy(rows);mutate(bad)
                with self.assertRaises(ValueError):validate_acks(members,'before_free',payload,bad)

    def test_page_duplicate_wrong_world_and_invalid_ticket_refused(self):
        members=(0,1);payload,rows=fixture(members)
        for change in ({'pages':[[2,11],[2,11]]},{'pages':[]},{'world_size':4},{'sequence':True},{'request_id':''}):
            with self.assertRaises(ValueError):validate_acks(members,'before_free',dict(payload,**change),rows)


if __name__=='__main__':unittest.main()
