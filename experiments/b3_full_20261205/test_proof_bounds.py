import unittest
import torch
from fault_injection.b3.storage import SlotLedger


class ProofBoundsTests(unittest.TestCase):
    def test_history_bounds_do_not_remove_live_leases_or_weaken_restore(self):
        ledger=SlotLedger(128,proof_limit=2)
        cache=torch.ones((1,2,1,2),dtype=torch.bfloat16)
        for i in range(5):
            notice=dict(request_id=str(i),request_generation=i,allocation_block_size=2,group_id=0,pages=[(0,0)])
            ledger.capture('site',cache,[0],notice,torch.tensor(True))
            cache.view(2,1,2)[0]=9
            self.assertEqual(len(ledger.entries),1)
            ledger.consumed('site',str(i));proof=ledger.release(notice)
            self.assertEqual(proof[0]['before_sha256'],proof[0]['restored_sha256'])
            self.assertTrue(torch.equal(cache,torch.ones_like(cache)))
            self.assertEqual(ledger.bytes,0);self.assertFalse(ledger.entries)
        self.assertEqual(len(ledger.proofs),2)
        self.assertEqual(ledger.proof_records_total,5);self.assertEqual(ledger.proof_records_dropped,3)
        self.assertEqual([p['request_id'] for p in ledger.proofs],['3','4'])


if __name__=='__main__':unittest.main()
