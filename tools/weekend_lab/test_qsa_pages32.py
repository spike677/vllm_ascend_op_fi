"""Main QSA pages and post-pack sparse visibility, CPU only."""
from types import SimpleNamespace as Obj
import unittest

import torch

from fault_injection.b3.quant_squeeze import Span
from fault_injection.b3.service_qsa_pages import geometry,main_rows,gbsa_read


class Pages(unittest.TestCase):
    def setUp(self):
        pages=torch.empty(10,2,128,1,8,dtype=torch.bfloat16)
        self.pool=(pages[:,0],pages[:,1])
        self.main=Obj(num_actual_tokens=2,block_table=torch.tensor([[2,6],[2,7]]),
                      slot_mapping=torch.tensor([6*128+7,7*128+4]))
        self.side=Obj(num_actual_tokens=2,logical_positions=torch.tensor([135,132]),
                      token_to_req=torch.tensor([0,1]),seq_lens=torch.tensor([136,133]))
        self.spans=(Span('a',0,1),Span('b',1,2))
        self.ids={'a':7,'b':2}
        self.indices=torch.tensor([[[32,33,-1],[32,0,-1]]],dtype=torch.int32)
        self.sizes=torch.tensor([[2,1]],dtype=torch.int32)
        self.kw=dict(layout_q='TND',layout_kv='PA_BBND',layout_sparse_pattern=4,
                     mask_mode=1,residual_block_mode=1,quant_mode=0,
                     block_table=self.main.block_table.clone(),seqused_kv=self.side.seq_lens.clone(),
                     cu_seqlens_q=torch.tensor([0,1,2]))

    def mapping(self):
        return main_rows(self.main,self.side,self.spans,self.ids,self.pool)

    def visible(self):
        return gbsa_read(self.mapping(),self.indices,self.sizes,[1,4],self.kw)

    def test_shared_prefix_different_suffix(self):
        a,b=self.mapping()
        self.assertEqual(a.owner.request_slot,7)
        self.assertEqual(a.slot(),775)
        self.assertEqual(b.page(),7)
        self.assertEqual(self.visible(),[set(range(128,136)),set(range(128,133))])

    def test_sparse_padding_not_evidence(self):
        self.sizes[0,0]=1
        self.assertNotIn(135,self.visible()[0])
        self.assertIn(132,self.visible()[1])

    def test_one_head_missing(self):
        self.sizes=torch.tensor([[2,1],[1,0]])
        self.indices=self.indices.repeat(2,1,1)
        self.assertEqual(self.visible(),[set(range(128,132)),{132}])

    def test_wrong_reader_table(self):
        self.kw['block_table'][0,1]=8
        with self.assertRaisesRegex(ValueError,'GBSA_PAGE'):
            self.visible()

    def test_empty_or_invalid_group(self):
        self.indices[0,0,1]=34
        with self.assertRaisesRegex(ValueError,'GBSA_GROUPS'):
            self.visible()

    def test_alias_to_other_prefix(self):
        self.main.block_table[1,0]=6
        with self.assertRaisesRegex(ValueError,'SHARED_WRITER'):
            self.mapping()

    def test_shared_live_page_different_offsets(self):
        self.main.block_table[1,1]=6
        self.main.slot_mapping[1]=6*128+4
        with self.assertRaisesRegex(ValueError,'SHARED_WRITER'):
            self.mapping()

    def test_wrong_writer(self):
        self.main.slot_mapping[0]-=1
        with self.assertRaisesRegex(ValueError,'DESTINATION'):
            self.mapping()

    def test_unowned_layer_storage(self):
        with self.assertRaisesRegex(ValueError,'OVERLAP'):
            geometry((self.pool[0],self.pool[0]))

    def test_reorder(self):
        self.side.token_to_req=torch.tensor([1,0])
        with self.assertRaisesRegex(ValueError,'MAIN_POSITION'):
            self.mapping()

    def test_foreign_pcp(self):
        self.side.pcp_context=object()
        with self.assertRaisesRegex(ValueError,'MAIN_MAPPING'):
            self.mapping()

    def test_mixed_two_pages_not_decode(self):
        x=self.main
        x.num_actual_tokens=3
        x.qsa_request_plan=Obj(covered_rows=3,requests=(
            Obj(request_index=0,query_start=0,query_end=1,is_prefill=False),
            Obj(request_index=1,query_start=1,query_end=3,is_prefill=True)))
        x.block_table[1,0]=4
        self.spans=(Span('a',0,1),Span('b',1,3))
        self.side=Obj(num_actual_tokens=3,logical_positions=torch.tensor([135,127,128]),
                      token_to_req=torch.tensor([0,1,1]),seq_lens=torch.tensor([136,129]))
        x.slot_mapping=torch.tensor([775,639,896])
        rows=self.mapping()
        self.assertEqual([(r.page(),r.prefill) for r in rows],[(6,False),(4,True),(7,True)])
        with self.assertRaisesRegex(ValueError,'GBSA_LAYOUT'):
            self.visible()
