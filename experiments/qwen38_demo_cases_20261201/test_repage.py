import unittest
import torch
from fault33_operator import repage,logical_kv,digest


class RepageTests(unittest.TestCase):
    def test_same_tokens_all_candidates(self):
        k=torch.arange(259*2*16,dtype=torch.float32).reshape(259,2,16).to(torch.bfloat16)
        v=-k
        for bs in (16,64,128,256,384,512):
            pk,pv,bt=repage(k,v,bs)
            lk,lv,_=logical_kv(dict(key=pk,value=pv,block_table=bt,block_size=bs,
                                    num_key_value_heads=2,actual_seq_lengths_kv=[259]))
            self.assertEqual(digest(k),digest(lk));self.assertEqual(digest(v),digest(lv))

    def test_physical_pages_reordered(self):
        k=torch.arange(140*2*16,dtype=torch.float32).reshape(140,2,16).to(torch.bfloat16)
        pk,pv,bt=repage(k,-k,128)
        lk,lv,_=logical_kv(dict(key=pk.flip(0),value=pv.flip(0),block_table=1-bt,block_size=128,
                                num_key_value_heads=2,actual_seq_lengths_kv=[140]))
        self.assertEqual(digest(k),digest(lk));self.assertEqual(digest(-k),digest(lv))

    def test_invalid_slot_rejected(self):
        k=torch.ones(1,128,32,dtype=torch.bfloat16)
        with self.assertRaises(AssertionError):logical_kv(dict(key=k,value=k,block_table=torch.tensor([[8]]),
            block_size=128,num_key_value_heads=2,actual_seq_lengths_kv=[3]))


if __name__=='__main__':unittest.main()
