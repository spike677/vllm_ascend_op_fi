import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
from fault_injection.b3.matmul_transport import observed
from fault_injection.b3.logits_contract_observer import GATHER
from fault_injection.b3.runtime import Consumption
from fault_injection.b3.effect_changes import EffectChanges
from fault_injection.b3.matmul import HeadMode


def runtime():
    return SimpleNamespace(recipe={'kind':'matmul'},mode='daily',measurement=True,
        pending={},pending_origins={},failure=None,counts=torch.zeros((1,3),dtype=torch.int64),
        consumer_operations=[],targets=['head'],weight_pointers={},daily_warnings=[],
        indices={'head':0},sequence=1,request_ids=['r'],effect_changes=EffectChanges())

class Tests(unittest.TestCase):
    def setUp(self):
        self.r=runtime();self.x=torch.tensor([[1.,2.]])
        self.r.pending[self.x.untyped_storage().data_ptr()]=(0,self.x)
        self.func=SimpleNamespace(_schema=torch._C.parse_schema(GATHER))
        self.args=(self.x,1,2,'tp0');self.out=torch.tensor([[1.,2.,3.,4.]])
        self.group=SimpleNamespace(ranks=[0,1],unique_name='tp0')
    def run_transport(self,args=None,out=None):
        with patch('fault_injection.b3.communication.actual',return_value=self.group):
            observed(self.r,self.func,args or self.args,{},self.out if out is None else out)
    def test_transport_is_not_consumer_then_actual_argmax_consumes_once(self):
        self.run_transport()
        self.assertEqual(self.r.counts.tolist(),[[0,0,0]])
        with Consumption(self.r):torch.argmax(self.out,dim=-1)
        self.assertEqual(self.r.counts.tolist(),[[0,1,0]]);self.assertFalse(self.r.pending)
    def test_no_numeric_reader_keeps_unproven(self):
        self.run_transport();self.assertTrue(self.r.pending)
        self.assertFalse(self.r.consumer_operations[-1]['numeric_consumer'])
    def test_wrong_group_axis_size_or_shape_never_proves(self):
        for args,out in [((self.x,0,2,'tp0'),self.out),((self.x,1,3,'tp0'),self.out),
                         ((self.x,1,2,'other'),self.out),(self.args,self.out[:,:3])]:
            with self.subTest(args=args[1:],shape=out.shape):
                self.r=runtime();self.r.pending[self.x.untyped_storage().data_ptr()]=(0,self.x)
                self.run_transport(args,out)
                self.assertEqual(len(self.r.pending),1);self.assertIn('UNPROVEN',self.r.failure)
                self.assertEqual(self.r.counts.tolist(),[[0,0,0]])
    def test_source_mismatch_does_not_create_lineage(self):
        with patch('fault_injection.b3.communication.actual',side_effect=ValueError('SOURCE_CHANGED')):
            observed(self.r,self.func,self.args,{},self.out)
        self.assertEqual(self.r.failure,'SOURCE_CHANGED');self.assertEqual(len(self.r.pending),1)
    def test_untracked_tensor_does_not_inspect_or_attach(self):
        self.r.pending.clear()
        with patch('fault_injection.b3.communication.actual',side_effect=AssertionError('called')):
            observed(self.r,self.func,self.args,{},self.out)
        self.assertFalse(self.r.pending);self.assertIsNone(self.r.failure)
    def test_consumption_invokes_gather_once_without_claiming_numeric_read(self):
        calls=[]
        class Gather:
            _schema=torch._C.parse_schema(GATHER)
            def __call__(inner,*args,**kwargs):calls.append(1);return self.out
        with patch('fault_injection.b3.communication.actual',return_value=self.group):
            result=Consumption(self.r).__torch_dispatch__(Gather(),(),self.args,{})
        self.assertIs(result,self.out);self.assertEqual(calls,[1])
        self.assertEqual(self.r.counts.tolist(),[[0,0,0]])
        self.assertTrue(all(not e['numeric_consumer'] for e in self.r.consumer_operations))
        with Consumption(self.r):torch.argmax(result,dim=-1)
        self.assertEqual(self.r.counts.tolist(),[[0,1,0]])
    def test_collective_failure_not_replayed_or_marked_consumed(self):
        calls=[]
        class Gather:
            _schema=torch._C.parse_schema(GATHER)
            def __call__(inner,*args,**kwargs):calls.append(1);raise RuntimeError('collective failed')
        with self.assertRaisesRegex(RuntimeError,'collective failed'):
            Consumption(self.r).__torch_dispatch__(Gather(),(),self.args,{})
        self.assertEqual(calls,[1]);self.assertEqual(self.r.counts.tolist(),[[0,0,0]])
    def test_effect_records_actual_changed_head_values(self):
        r=runtime();head=SimpleNamespace(weight=torch.linspace(-1,1,128).reshape(4,32).to(torch.bfloat16))
        x=torch.linspace(.1,2,32).reshape(1,32).to(torch.bfloat16)
        with HeadMode(r,'head',head):result=x @ head.weight.T
        report=r.effect_changes.report('head')
        self.assertEqual(len(report),1);self.assertEqual(report[0]['calls'],1)
        self.assertGreater(report[0]['changed_elements'],0);self.assertEqual(r.counts.tolist(),[[1,0,0]])

if __name__=='__main__':unittest.main()
