"""A replicated head shares K/V bytes, never query columns or DP padding."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from fault_injection.b3.bindings import gathered, paged, projections, topology
from fault_injection.b3.bindings.declarations import kv_partition
from fault_injection.b3.quant_squeeze import Span
from fault_injection.b3.quant_squeeze_v1 import SqueezeV1
from fault_injection.b3.quant_squeeze_v2 import _hash
from fault_injection.b3.service_projection import Projection


class Replicas(unittest.TestCase):
    def test_two_cards_match_one_group_of_four(self):
        groups = [kv_partition(32,2,4,i) for i in range(4)]
        pair = [kv_partition(32,1,2,i) for i in range(2)]
        self.assertEqual([x['heads'] for x in groups],[[0],[0],[1],[1]])
        self.assertEqual([x['replicas'] for x in groups],[[0,1],[0,1],[2,3],[2,3]])
        self.assertTrue(all(x['replicas']==[0,1] and x['heads']==[0] and x['q']==16 for x in pair))
        self.assertTrue(all(x['q']==8 for x in groups))
        paged.head_copies(['a','a','b','b'],groups[1])
        for bad in (['a','b'],['a','a','b','a'],['a','a','b']):
            with self.assertRaisesRegex(ValueError,'REPLICA_BYTES'):
                paged.head_copies(bad,groups[0])

    def test_qkv_digest_excludes_query_only(self):
        part=kv_partition(4,1,2,1)
        x=torch.arange(24,dtype=torch.int8).reshape(3,8)
        d=projections.kv_digest(x,part,2)
        x[:,:4].add_(1)
        self.assertEqual(projections.kv_digest(x,part,2),d)
        for column in (4,7):
            other=x.clone()
            other[0,column]+=1
            self.assertNotEqual(projections.kv_digest(other,part,2),d)
        with self.assertRaisesRegex(ValueError,'REPLICA_SHAPE'):
            projections.kv_digest(x[:,:7],part,2)

    def test_asymmetric_query_peaks_preserve_scale_copies_and_undo(self):
        for spec in (Projection('weight',3),Projection('weight_scale',2)):
            proofs=[]
            for rank in range(2):
                scale=torch.tensor([1.,2.,3.,11.+rank*41,2.,3.,1.,4.],dtype=torch.bfloat16)
                weight=torch.arange(32,dtype=torch.int8).view(4,8).clone()
                weight[:,:4].add_(rank)
                m=NS(weight=weight,weight_scale=scale,weight_scale_fp32=scale.float())
                target=NS(tp=(0,1),member=rank,
                          geometry=dict(num_attention_heads=4,num_key_value_heads=1,head_dim=2))
                p='layer.qkv_proj'
                original={key:(t.data_ptr(),t.clone()) for key,t in vars(m).items()}
                lease=projections.WriteSet(((p,m),),spec,False,target)
                lease.install()
                proof=lease.replica[p]
                self.assertTrue(all(r['before']!=r['installed'] for r in proof.values()))
                self.assertTrue(torch.equal(m.weight_scale.float(),m.weight_scale_fp32))
                lease.restore()
                proofs.append([row['replica'] for row in lease.restored])
                self.assertEqual(len(proofs[-1]),len(proof))
                self.assertTrue(all(v['before']==v['restored'] for v in proofs[-1]))
                for key,t in vars(m).items():
                    addr,old=original[key]
                    self.assertEqual(addr,t.data_ptr())
                    self.assertTrue(paged.same(old,t))
            self.assertEqual(proofs[0],proofs[1])

    def test_page_divergence_rolls_back_even_before_reader(self):
        k=torch.arange(128,dtype=torch.bfloat16).reshape(1,8,1,16)
        v=k.clone()+3
        for mode,gain in [('tail_column',2),('misdirect_kv',1),('key_post_int4',16)]:
            before=paged.digest((k,v))
            with self.assertRaisesRegex(ValueError,'REPLICA_BYTES'):
                with paged.temporary(paged.changes(mode,gain,k,v,0,4)) as changed:
                    self.assertTrue(changed)
                    paged.head_copies([before,paged.digest((k,v))],kv_partition(32,1,2,0))
            self.assertEqual(before,paged.digest((k,v)))


class GatherTests(unittest.TestCase):
    def test_join_uses_rank_order_and_excludes_dummy_or_padding(self):
        a=torch.arange(24,dtype=torch.float32).reshape(6,4)
        def pair(left,right):
            return [(0,2,left,_hash(a[:2]),not left),(1,3,right,_hash(a[3:]),not right)]
        first=(Span('req',0,2),)
        second=(Span('req',0,1),Span('r2',1,3))
        spans=gathered.joined(a,pair(first,second))
        self.assertEqual([(s.start,s.stop) for s in spans],[(0,2),(3,4),(4,6)])
        self.assertEqual(len({s.sequence for s in spans}),3)
        self.assertEqual(gathered.joined(a,pair((),second)),spans[1:])
        self.assertEqual(gathered.joined(a,pair((),())),())
        missing=pair((),second)
        missing[0]=(*missing[0][:-1],False)
        # The local score tensor may already include trailing DP alignment.
        padded=gathered.joined(a,pair(first,first))
        self.assertEqual([(s.start,s.stop) for s in padded],[(0,2),(3,5)])
        gap=(Span('a',0,1),Span('b',2,3))
        for bad in (missing,pair(first,second)[::-1],pair(first,gap),[None,None]):
            with self.assertRaises(ValueError):
                gathered.joined(a,bad)
        good=pair(first,second)
        a[2]+=1
        self.assertEqual(gathered.joined(a,good),spans)
        a[3]+=1
        with self.assertRaisesRegex(ValueError,'MOE_DP_SCORE'):
            gathered.joined(a,good)

    def test_joint_groups_and_algebraic_sharding(self):
        from test_blue_closure import pc, ROOT
        import json
        active=NS(release=NS(native_document=json.loads((ROOT/'v41.model.json').read_bytes())))
        with patch.object(topology,'settings',return_value='cfg'), \
                patch.object(topology,'pcp_declared',return_value=False), \
                patch('fault_injection.b3.service_model_manifest.service',return_value=active):
            for args in ((2,1,False),(2,2,True),(3,1,True),(2,4,True),(1,8,True),(2,8,True),(1,4,False)):
                with self.subTest(args=args),patch.object(topology,'_layout',None):
                    topology.pin(pc(*args))
                    self.assertEqual(topology.joint_routes(),args[0]>1 and args[-1])
                    self.assertFalse(topology.native_ep())
                    with self.assertRaisesRegex(ValueError,'PARALLEL_DRIFT'):
                        topology.pin(pc(1,2,True))
            for args in ((2,3,True),(5,4,True),(0,1,False)):
                with self.assertRaises(ValueError):
                    topology.pin(pc(*args))

    def test_index_previous_only_current_contiguous_rows(self):
        scale=torch.tensor([1.,3.,5.,7.,9.])
        positions=torch.tensor([0,1,2,5,6])
        live=NS(spec=Projection('previous_scale'),runner=NS(_get_positions=lambda n:positions[:n]))
        args=dict(pertoken_scale=scale)
        read=SqueezeV1.scale_read(live,args,(Span('r',0,2),Span('s',2,5)))
        self.assertEqual(read.operand.tolist(),[1.,1.,5.,7.,7.])
        self.assertEqual(scale.tolist(),[1.,3.,5.,7.,9.])
        self.assertEqual(read.counts['changed_scale'],2)
        self.assertEqual(read.counts['cross_changed'],0)
        positions=positions.view(1,-1)
        with self.assertRaisesRegex(ValueError,'INDEX_POSITIONS'):
            SqueezeV1.scale_read(live,args,(Span('r',0,5),))
