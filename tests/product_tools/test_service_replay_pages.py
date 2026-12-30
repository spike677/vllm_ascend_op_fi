import unittest
import torch

from fault_injection.b3.service_replay_pages import (
    gbsa_support, locate, read_pages, standard_keys, union_keys,
)


class GBSAKeys(unittest.TestCase):
    def test_standard_explicit_order_and_tail(self):
        self.assertEqual(standard_keys([2,0],14,4),[8,9,10,11,0,1,2,3,12,13])
        self.assertEqual(standard_keys([],3,4),[0,1,2])
        for wrong in ([1,1],[3],[-1]):
            with self.assertRaisesRegex(ValueError,'GROUPS'):
                standard_keys(wrong,14,4)

    def test_padded_lanes_do_not_belong_to_next_request(self):
        self.assertEqual(locate([0,9,15],9,8),(1,2,0))
        self.assertEqual(locate([0,9,15],13,8),(1,2,4))
        self.assertEqual(locate([0,9,15],13,1),(1,13,0))
        self.assertEqual(union_keys([0,1],[128]*4+[129,1,0,0],7,5,4),list(range(5)))
        with self.assertRaisesRegex(ValueError,'UNION_KEYS'):
            union_keys([0,1],[128]*8,7,5,4)

    def test_real_mask_only_and_all_heads_agree(self):
        kw=dict(layout_q='TND',layout_kv='PA_BBND',layout_sparse_pattern=4,mask_mode=3,
                residual_block_mode=0,quant_mode=0,cu_seqlens_q=torch.tensor([0,9,15]),
                seqused_kv=torch.tensor([9,6]),block_table=torch.tensor([[1],[2]]),
                attn_mask=torch.zeros(2,3,8,dtype=torch.int32))
        kw['attn_mask'][:,2,:5]=16
        index=torch.tensor([0,1]).expand(2,3,2)
        counts=torch.full((2,3),2)
        args=(index,counts,[8,4],kw,13,4)
        self.assertEqual(gbsa_support(*args),(1,list(range(5)),'gbsa_union'))
        kw['attn_mask'][1,2,0]=32
        with self.assertRaisesRegex(ValueError,'HEAD_SELECTION'):
            gbsa_support(*args)
        with self.assertRaisesRegex(ValueError,'POSITION'):
            gbsa_support(*args[:-1],5)

    def test_payload_from_this_page_and_request_only(self):
        k=torch.arange(24).reshape(3,4,1,2).bfloat16()
        v=-k
        table=torch.tensor([[1,2],[2,1]])
        x,y,pages=read_pages((k,v),table,1,[3,4,7],expected=[2,1])
        self.assertEqual(x[:,0,0].tolist(),[22,8,14])
        self.assertTrue(torch.equal(x,-y))
        self.assertEqual(pages,[(0,2),(1,1)])
        with self.assertRaisesRegex(ValueError,'PAGE_OWNER'):
            read_pages((k,v),table,1,[0,1,2,3,4],expected=[1,2])
        with self.assertRaisesRegex(ValueError,'PAGE_ALIAS'):
            read_pages((k,v),torch.tensor([[1,1]]),0,[0,4],expected=[1,1])
        for pos in ([-1],[0,0],[9]):
            with self.assertRaises(ValueError):
                read_pages((k,v),table,1,pos,expected=[2,1])
        x,y,_=read_pages((k,k),torch.tensor([[0,2]]),0,[128,133],expected=[0,2],offset=128,allow_zero=True)
        self.assertIs(x,y)
        self.assertEqual(x[:,0,0].tolist(),[0,18])
