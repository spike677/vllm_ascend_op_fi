import unittest
import torch
from fault_injection.b3.storage import SlotLedger
from fault_injection.b3.kv_slot_access import write


def notice(r):
    return dict(request_id=r,request_generation=1,pages=[[0,0],[0,1]],group_id=0,allocation_block_size=4)


class Tests(unittest.TestCase):
    def cache(self):return torch.arange(32).to(torch.bfloat16).reshape(4,4,1,2)

    def test_requests_restore_independently_after_real_reads(self):
        cache=self.cache();before=cache.clone();ledger=SlotLedger(4096)
        for rid,slots in [('a',[0,1]),('b',[4,5])]:
            ledger.capture('k',cache,slots,notice(rid),torch.tensor(True))
            write(cache,torch.tensor(slots),torch.full((2,1,2),-2,dtype=cache.dtype));ledger.consumed('k',rid)
        ledger.release(notice('a'))
        self.assertTrue(torch.equal(cache[0],before[0]));self.assertEqual(cache[1,0,0,0],-2)
        self.assertEqual(set(ledger.entries),{('k','b')})
        ledger.release(notice('b'));self.assertTrue(torch.equal(cache,before));self.assertEqual(ledger.bytes,0)

    def test_foreign_request_or_site_cannot_lease_same_bytes(self):
        for site,rid in [('k','b'),('different_site','a')]:
            cache=self.cache();ledger=SlotLedger(4096);ledger.capture('k',cache,[1],notice('a'),torch.tensor(True))
            before=cache.clone();size=ledger.bytes
            with self.assertRaisesRegex(ValueError,'OWNERSHIP_CONFLICT'):
                ledger.capture(site,cache,[1],notice(rid),torch.tensor(True))
            self.assertTrue(torch.equal(cache,before));self.assertEqual(ledger.bytes,size)

    def test_distinct_view_with_same_storage_cannot_hide_overlap(self):
        cache=self.cache();ledger=SlotLedger(4096);ledger.capture('k',cache,[4],notice('a'),torch.tensor(True))
        alias=cache[1:]
        with self.assertRaisesRegex(ValueError,'OWNERSHIP_CONFLICT'):
            ledger.capture('other',alias,[0],notice('b'),torch.tensor(True))

    def test_key_value_padding_separation_is_preserved(self):
        raw=torch.arange(4*48).to(torch.bfloat16);key=raw.as_strided((4,4,2,2),(48,4,2,1));value=raw.as_strided(key.shape,key.stride(),16)
        ledger=SlotLedger(4096)
        ledger.capture('k',key,[0],notice('a'),torch.tensor(True))
        ledger.capture('v',value,[0],notice('b'),torch.tensor(True))
        self.assertEqual(len(ledger.entries),2)
