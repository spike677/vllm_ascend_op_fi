import copy
import unittest
from fault_injection.b3.kv_slot_contract import slot_map,head_ownership


def notice():
    return dict(request_id='actual',request_generation='generation',full_attention_layers=['layer.3'],
        group_id=2,pages=[[2,9],[2,4]],allocation_block_size=4,token_start=3,token_count=3)


class KVSlotContractTests(unittest.TestCase):
    def test_real_page_order_and_block_crossing(self):
        p=slot_map(notice(),'layer.3',[12,4,2,8],[39,16,17],[9,4],6)
        self.assertEqual(p['slots'],[39,16,17]);self.assertEqual(p['local_heads'],2)
        self.assertFalse(p['qualification_granted'])

    def test_wrong_site_slot_table_length_and_bounds_refused(self):
        for field,value in (('site','layer.4'),('slots',[39,40,41]),('block_table',[4,9]),
                ('sequence_length',5),('cache_shape',[8,4,2,8])):
            args=dict(notice=notice(),site='layer.3',cache_shape=[12,4,2,8],slots=[39,16,17],block_table=[9,4],sequence_length=6)
            args[field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):slot_map(**args)

    def test_physical_pages_split_into_actual_kernel_blocks(self):
        n=notice();n.update(allocation_block_size=8,token_start=7,token_count=3)
        proof=slot_map(n,'layer.3',[24,4,2,8],[79,32,33],[18,19,8,9],10)
        self.assertEqual(proof['blocks_per_allocation'],2)
        self.assertEqual(proof['pages'],[9,4])
        self.assertEqual(proof['logical_pages'],[18,19,8,9])
        for table in ([9,4],[19,18,8,9],[18,19,9,8]):
            with self.assertRaises(ValueError):slot_map(n,'layer.3',[24,4,2,8],[79,32,33],table,10)
        with self.assertRaises(ValueError):slot_map(n,'layer.3',[19,4,2,8],[79,32,33],[18,19,8],10)
        for size in (True,0,2,6):
            n['allocation_block_size']=size
            with self.assertRaises(ValueError):slot_map(n,'layer.3',[24,4,2,8],[79,32,33],[18,19,8],10)

    def test_tp1_tp4_tp8_explicit_partition_and_replication(self):
        for members,total,ids,replicas in (((3,),4,[[0,1,2,3]],1),
                ((1,3,5,7),4,[[0],[1],[2],[3]],1),
                (tuple(range(8,16)),2,[[0]]*4+[[1]]*4,4)):
            rows=[dict(rank=r,head_ids=h,cache_shape=[16,128,len(h),64],source_observed=True,replication=replicas)
                for r,h in zip(members,ids)]
            result=head_ownership(members,total,64,rows)
            self.assertTrue(all(len(v)==replicas for v in result['owners'].values()))

    def test_missing_rank_wrong_replication_and_unobserved_shard_refused(self):
        rows=[dict(rank=r,head_ids=[r],cache_shape=[16,128,1,64],source_observed=True,replication=1) for r in (0,1)]
        variants=[rows[:1]]
        for key,value in (('replication',2),('source_observed',False),('head_ids',[0]),('cache_shape',[16,128,2,64])):
            other=copy.deepcopy(rows);other[1][key]=value;variants.append(other)
        for other in variants:
            with self.assertRaises(ValueError):head_ownership((0,1),2,64,other)


if __name__=='__main__':unittest.main()
