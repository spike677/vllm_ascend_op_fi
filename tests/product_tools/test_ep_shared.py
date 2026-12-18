import unittest
from dataclasses import replace
import torch

from fault_injection.b3.quant_squeeze import Span,Squeeze,transform
from fault_injection.b3.service_expert_shared import shared_packet
from fault_injection.b3.service_expert_packets import RoutedBatch


class SharedPackets(unittest.TestCase):
    def setUp(self):
        self.spec=Squeeze('shared_int8')
        self.origins=[(0,0),(0,1),None,(1,0),(1,1),(1,2)]
        self.spans=(Span('0/A',0,1),Span('0/B',1,2),Span('1/A',3,6))
        self.x=torch.tensor([[127.,64.],[1270.,10.],[float('nan'),0.],
                             [12700.,1.],[700.,-3.],[300.,-10.]],dtype=torch.bfloat16)
        self.q=torch.arange(16,dtype=torch.int8).reshape(8,2)
        self.s=torch.tensor([100.,1.,float('nan'),1.,float('inf'),1.,1.,1.])
        self.batch=RoutedBatch((3,1,0),(0,0,3),(2,3,2),(),(),8,6)

    def run_packet(self,**changes):
        args=dict(spec=self.spec,x=self.x,raw=(self.q,self.s),batch=self.batch,
                  spans=self.spans,origins=self.origins)
        return shared_packet(**dict(args,**changes))

    def test_full_source_extremum_not_routed_here(self):
        (q,s),stats=self.run_packet()
        source=self.x[:2].contiguous()
        direct=transform(source,self.q[:2].contiguous(),self.s[:2].contiguous(),self.spans[:2],self.spec)
        self.assertEqual(stats['changed'],2)
        self.assertEqual(stats['domains'][0]['local'],2)
        self.assertEqual(stats['domains'][1]['local'],1)
        self.assertIsNone(stats['domains'][1]['scale_bits'])
        for i in (3,1):
            self.assertTrue(torch.equal(q[i],direct[0][0]))
            self.assertEqual(s[i],direct[1][0])
        untouched=[0,2,4,5,6,7]
        self.assertTrue(torch.equal(q[untouched],self.q[untouched]))
        self.assertTrue(torch.equal(s[untouched].view(torch.int32),self.s[untouched].view(torch.int32)))

    def test_b1_per_engine_not_b2(self):
        (q,s),stats=self.run_packet(spans=[Span('0/x',0,2),self.spans[2]])
        self.assertEqual(stats['reason'],'NOT_CO_SCHEDULED')
        self.assertIs(q,self.q)
        self.assertIs(s,self.s)
        self.assertEqual(stats['changed'],0)

    def test_two_independent_maxima(self):
        spans=self.spans[:2]+(Span('1/A',3,5),Span('1/B',5,6))
        (_,s),stats=self.run_packet(spans=spans)
        self.assertNotEqual(stats['domains'][0]['scale_bits'],stats['domains'][1]['scale_bits'])
        self.assertEqual(s[0],self.x[3:].float().abs().max()/127)
        self.assertEqual(s[1],self.x[:2].float().abs().max()/127)

    def test_missing_request_repeated_slot_and_wrong_order(self):
        for spans in (self.spans[:2],self.spans[:1]+(Span('0/b',1,3),)+self.spans[2:]):
            with self.assertRaises(ValueError):
                self.run_packet(spans=spans)
        with self.assertRaises(ValueError):
            self.run_packet(batch=replace(self.batch,slots=(3,3,0)))
        with self.assertRaises(ValueError):
            self.run_packet(origins=[(0,1),(0,0)]+self.origins[2:])

    def test_empty_and_remote_source(self):
        args=dict(spans=(),origins=[None]*6,batch=replace(self.batch,slots=(),origins=(),experts=()))
        self.assertEqual(self.run_packet(**args)[1]['changed'],0)
        _,r=self.run_packet(batch=args['batch'])
        self.assertEqual(r['reason'],'NO_LOCAL_ROWS')
        self.assertEqual(r['domains'][0]['scale_bits'],(self.x[:2].float().abs().max()/127).view(torch.int32).item())


    def test_domain_proof_rejects_merged_engines_and_wrong_peak(self):
        from fault_injection.b3.service_expert_join import shared_read
        from copy import deepcopy
        _,stats=self.run_packet()
        reads=[dict(frame=dict(dummy=False,total=n,requests=list(range(count))),
                    reads=[deepcopy(stats),{}]) for n,count in ((2,2),(3,1))]
        shared_read(reads)
        for i,key,value in [(0,'scale_bits',123),(1,'scale_bits',123),(1,'changed',1),
                            (1,'members',2),(0,'tokens',1),(0,'codes',3)]:
            broken=deepcopy(reads)
            broken[0]['reads'][0]['domains'][i][key]=value
            with self.assertRaises(ValueError):
                shared_read(broken)

    def test_real_order_scope_denies_cross_engine(self):
        from unittest.mock import patch
        from dcatpfi_tools.service_dedicated_worker import scope
        from fault_injection.b3.service_expert_binding import EP_SHARED
        import os
        with patch.dict(os.environ,DCAT_DEDICATED_TASK='q4-ep-shared',DCAT_DEDICATED_DP='isolated-q4-2x1'):
            self.assertEqual(scope(),EP_SHARED)
            self.assertEqual(EP_SHARED,('b3.row10.batch_scale_crowding',))
            os.environ['DCAT_DEDICATED_DP']='isolated-v41-1x2'
            with self.assertRaises(ValueError):
                scope()

    def test_both_destinations_identical_scale(self):
        from fault_injection.b3.service_expert_join import shared_read
        sources=[dict(dummy=False,total=2,requests=['A','B']),
                 dict(dummy=False,total=3,requests=['C'])]
        remote=replace(self.batch,slots=(0,2),origins=(1,4),experts=(7,7))
        local=self.run_packet()[1]
        self.s[2]=3.
        peer=self.run_packet(batch=remote)[1]
        self.assertNotEqual(local['domains'][0]['local'],peer['domains'][0]['local'])
        shared_read([dict(frame=frame,reads=[result,{}]) for frame,result in zip(sources,(local,peer))])
