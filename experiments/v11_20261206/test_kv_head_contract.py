import copy
import unittest
from fault_injection.b3.kv_head_contract import CONSTRUCTOR,LOADER,all_rank_heads


def fixture(members=(3,7),total=4):
    local=max(1,total//len(members));replicas=max(1,len(members)//total)
    identity=dict(complete=True,custom_op_absent=True,type='vllm_ascend.ops.linear.AscendQKVParallelLinear',
        parameters={'weight':dict(bound_to_projection=True,loader='weight_loader',dtype='torch.int8',shape=[8,16],
            fields=dict(output_dim=0,packed_dim=None,pack_factor=None,is_sharded_weight=None,use_bitsandbytes_4bit=None))},
        functions=[dict(name=name,module=m,qualname=q,source_sha256=s) for name,(m,q,s) in [('qkv_constructor',CONSTRUCTOR),('parameter:weight',LOADER)]])
    return [dict(rank=r,head=dict(fields=dict(total_num_kv_heads=total,num_kv_heads=local,num_kv_head_replicas=replicas,
        head_size=8,v_head_size=8,tp_size=len(members),tp_rank=i),loader_identity=copy.deepcopy(identity)),
        cache_shape=[12,128,local,8]) for i,r in enumerate(members)]


class KVHeadLoaderTests(unittest.TestCase):
    def test_actual_loader_partition_and_replication_tp1_2_4_8(self):
        for members,total in (((3,),4),((3,7),4),((1,3,5,7),4),(tuple(range(8,16)),2)):
            proof=all_rank_heads(members,fixture(members,total))
            self.assertEqual(len(proof['owners']),total);self.assertFalse(proof['binding_granted'])
            self.assertFalse(proof['qualification_granted'])

    def test_metadata_without_actual_loader_or_members_is_not_head_proof(self):
        for change in (
            lambda rs:rs.pop(),lambda rs:rs[1]['head']['fields'].update(tp_rank=7),
            lambda rs:rs[1]['head']['fields'].update(num_kv_head_replicas=2),
            lambda rs:rs[1]['head']['loader_identity'].update(custom_op_absent=False),
            lambda rs:rs[1]['head']['loader_identity']['parameters']['weight']['fields'].update(is_sharded_weight=True),
            lambda rs:rs[1]['head']['loader_identity']['functions'][1].update(source_sha256='0'*64),
            lambda rs:rs[1]['head']['loader_identity']['parameters']['weight'].update(loader='weight_loader_v2'),
        ):
            rows=fixture();change(rows)
            with self.assertRaises(ValueError):all_rank_heads((3,7),rows)
