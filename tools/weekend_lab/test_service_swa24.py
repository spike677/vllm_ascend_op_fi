from types import SimpleNamespace as Obj
import unittest

import torch

from fault_injection.b3.quant_squeeze import Span
from fault_injection.b3.service_catalogue import TEXT_MODES
from fault_injection.b3.service_swa_map import locations,operands


class PageMap(unittest.TestCase):
    def setUp(self):
        self.spans=[Span('continuation',0,3),Span('decode',3,4)]
        self.cache=torch.zeros(7,128,1,512,dtype=torch.bfloat16)
        table=torch.zeros(2,33,dtype=torch.int32)
        table[0,31:33]=torch.tensor([2,4])
        table[1,0]=6
        self.swa=Obj(num_actual_tokens=4,num_reqs=2,storage_block_size=128,replay_block_table=None,
                     replay_seq_lens=None,ori_mask_mode=4,ori_win_left=127,ori_win_right=0,
                     ori_sparse_indices=None,ori_topk_length=None,
                     query_start_loc=torch.tensor([0,3,4]),positions=torch.tensor([4095,4096,4097,7]),
                     seq_lens=torch.tensor([4098,8]),block_table=table,
                     slot_mapping=torch.tensor([[2,127],[4,0],[4,1],[6,7]]))

    def locations(self):
        self.proof={}
        return locations(self.swa,self.spans,self.cache,window=128,proof=self.proof)

    def test_stale_column_and_live_partial_page(self):
        self.swa.block_table[0,30]=6
        self.locations()
        self.assertEqual(self.proof['stale'],1)
        self.assertEqual(self.proof['witness']['first_read'],3968)
        # Include block 30 when the FIRST query shifts left by one token.
        self.swa.positions[:3]=torch.tensor([4094,4095,4096])
        self.swa.seq_lens[0]=4097
        self.swa.slot_mapping[:3]=torch.tensor([[2,126],[2,127],[4,0]])
        with self.assertRaisesRegex(ValueError,'SHARED_READER'):
            self.locations()
        self.swa.block_table[0,30]=0
        with self.assertRaisesRegex(ValueError,'READER_PAGE'):
            self.locations()

    def test_no_mask_inference(self):
        for key,v in [('ori_win_left',126),('ori_win_right',1),('ori_mask_mode',0),
                      ('ori_sparse_indices',torch.ones(1)),('ori_topk_length',torch.ones(1)),
                      ('replay_seq_lens',self.swa.seq_lens)]:
            with self.subTest(key=key):
                self.setUp()
                setattr(self.swa,key,v)
                with self.assertRaisesRegex(ValueError,'CAUSAL_BAND'):
                    self.locations()

    def test_chunk_decode_cross_block(self):
        self.assertEqual(self.locations(),self.swa.slot_mapping.tolist())
        cos=torch.arange(4120).remainder(17).reshape(-1,1,1,1).expand(-1,1,1,64).bfloat16()
        sin=-cos
        p=self.swa.positions
        live=(cos[p],sin[p])
        for mode,idx in [('position_clip',[4095,4095,4095,7]),
                         ('previous_position',[4094,4095,4096,6]),
                         ('wrong_row_4096',[4095,0,1,7])]:
            c,s,donors=operands((cos,sin),live,p,self.spans,TEXT_MODES[mode])
            self.assertEqual(donors.tolist(),idx)
            self.assertTrue(torch.equal(c,cos[idx]) and torch.equal(s,sin[idx]))
            self.assertTrue(torch.equal(cos[p],live[0]) and torch.equal(sin[p],live[1]))
        live[0][0].zero_()
        with self.assertRaisesRegex(ValueError,'SOURCE'):
            operands((cos,sin),live,p,self.spans,TEXT_MODES['position_clip'])

    def test_unmatched_or_shared_pages_and_replay(self):
        for mismatch in ['slot','order','position','other_reader','replay','duplicate_destination']:
            with self.subTest(mismatch=mismatch):
                self.setUp()
                if mismatch=='slot': self.swa.slot_mapping[1,0]=5
                if mismatch=='position': self.swa.positions[3]=0
                if mismatch=='order': self.swa.query_start_loc[1]=1
                if mismatch=='other_reader': self.swa.block_table[0,31]=6
                if mismatch=='replay': self.swa.replay_block_table=self.swa.block_table
                if mismatch=='duplicate_destination':
                    self.swa.slot_mapping[3,0]=4
                    self.swa.block_table[1,0]=4
                with self.assertRaisesRegex(ValueError,'TEXT_SWA'):
                    self.locations()
