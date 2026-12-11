import copy
import unittest
import torch
from fault_injection.b3.kv_request_rows import plan


def fixture():
    cache=torch.arange(8*4*2).to(torch.bfloat16).reshape(8,4,1,2)
    rows=dict(status='OBSERVED',token_row_status='OBSERVED',request_ids=['later','first'],
        request_to_row={'later':0,'first':1},token_row_ranges={'later':[0,2],'first':[2,3]})
    notices={r:dict(request_id=r,request_generation=f'{i+1:032x}',token_count=c,token_start=start,
        allocation_block_size=8,group_id=0,pages=[[0,p]],full_attention_layers=['a'])
        for i,(r,c,start,p) in enumerate([('later',2,3,2),('first',1,1,0)])}
    return rows,notices,cache,torch.tensor([19,20,1])


class Tests(unittest.TestCase):
    def test_actual_order_and_different_prefill_decode_counts(self):
        rows,notices,cache,slots=fixture();before=cache.clone()
        result=plan(rows,notices,'a',cache,slots)
        self.assertEqual([r['request_id'] for r in result],['later','first'])
        self.assertEqual([r['slots'] for r in result],[[19,20],[1]])
        self.assertTrue(all(r['mapping_valid'] for r in result));self.assertTrue(torch.equal(cache,before))

    def test_device_mapping_disagreement_is_explicit_not_a_write(self):
        rows,notices,cache,slots=fixture();slots[1]=21
        result=plan(rows,notices,'a',cache,slots)
        self.assertFalse(result[0]['mapping_valid']);self.assertTrue(result[1]['mapping_valid'])

    def test_row_gaps_padding_foreign_generation_and_counts_refused(self):
        for case in ('gap','padding','inverse','missing','count','generation','site','negative','allocation','duplicate_pages'):
            rows,notices,cache,slots=fixture()
            if case=='gap':rows['token_row_ranges']['first']=[3,4]
            if case=='padding':slots=torch.cat([slots,torch.tensor([-1])])
            if case=='inverse':rows['request_to_row']={'first':0,'later':1}
            if case=='missing':del notices['first']
            if case=='count':notices['first']['token_count']=2
            if case=='generation':notices['first']['request_generation']=True
            if case=='site':notices['first']['full_attention_layers']=[]
            if case=='negative':notices['first']['token_start']=-1
            if case=='allocation':notices['first']['allocation_block_size']=3
            if case=='duplicate_pages':notices['first']['pages']=[[0,0],[0,0]]
            with self.subTest(case=case),self.assertRaises(ValueError):plan(rows,notices,'a',cache,slots)

    def test_generation_matches_engine_uuid_hex_contract(self):
        for invalid in (1,True,None,'','g'*32,'A'*32,'a'*31,'a'*33):
            rows,notices,cache,slots=fixture()
            notices['first']['request_generation']=invalid
            with self.subTest(invalid=invalid),self.assertRaisesRegex(ValueError,'TICKET_MISMATCH'):
                plan(rows,notices,'a',cache,slots)

    def test_cross_request_new_write_alias_refused(self):
        rows,notices,cache,slots=fixture();notices['first'].update(pages=[[0,2]],token_start=3)
        with self.assertRaisesRegex(ValueError,'SHARED_WRITE_SLOT'):plan(rows,notices,'a',cache,slots)

    def test_unproven_token_rows_and_device_slot_shape_refused(self):
        rows,notices,cache,slots=fixture();rows['token_row_status']='UNKNOWN'
        with self.assertRaisesRegex(ValueError,'ROWS_UNPROVEN'):plan(rows,notices,'a',cache,slots)
        rows['token_row_status']='OBSERVED'
        for bad in (slots.float(),slots.reshape(1,3)):
            with self.assertRaisesRegex(ValueError,'SLOT_TENSOR'):plan(rows,notices,'a',cache,bad)
