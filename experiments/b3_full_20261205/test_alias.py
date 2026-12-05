import types
import unittest
from unittest.mock import patch
import torch
from fault_injection.b3.alias import install
from fault_injection.b3.runtime import Runtime,Consumption
from fault_injection.b3.acceptance_trace import AcceptanceTrace


class AscendAttentionBackendImpl:
    def forward(self,output):
        self.calls=getattr(self,'calls',0)+1
        output.fill_(99)
        return output


class Attention(torch.nn.Module):
    def __init__(self):super().__init__();self.impl=AscendAttentionBackendImpl()
    def forward(self):
        base=torch.empty((2,4),dtype=torch.bfloat16)
        base.fill_(3)  # Deterministic pre-writer contents for an independent oracle.
        view=base.view(2,2,2)
        self.impl.forward(view)
        return base


class AliasTests(unittest.TestCase):
    def make(self):
        attention=Attention()
        r=types.SimpleNamespace(target_cache={'b3.row15.alias_write_loss':[('s',attention)]},
            model_device=torch.device('cpu'),owner=None,recipe={'handler':'alias'},indices={'s':0},
            counts=torch.zeros(1,3,dtype=torch.int64),alias_context=None,pending={},failure=None,
            weight_pointers={},kv_pointers={},method_pins=[],permanent_bindings=[],trace_pending={},
            sequence=1,request_ids=['r'],weight_trace_readers={})
        r.acceptance_trace=AcceptanceTrace(mode='acceptance',rank=0,owner='o',generation=1,recipe_sha256='a'*64)
        for name in ('_pin','_trace_replacement','_trace_consumed'):
            setattr(r,name,types.MethodType(getattr(Runtime,name),r))
        install(r);r.owner='o';return r,attention

    def test_acceptance_actual_writer_once_base_unchanged_real_downstream(self):
        r,attention=self.make()
        with Consumption(r):out=attention()*2
        self.assertTrue(torch.equal(out,torch.full((2,4),6,dtype=torch.bfloat16)))
        self.assertTrue(r.acceptance_trace.summary()['complete'])
        event=r.acceptance_trace.events[0]
        self.assertEqual(event['readers'],['aten::mul']);self.assertEqual(attention.impl.calls,1)
        chain=event['alias_chain']
        self.assertEqual(chain['base_before']['logical_sha256'],chain['base_after']['logical_sha256'])
        self.assertNotEqual(chain['completed_writer']['logical_sha256'],chain['base_after']['logical_sha256'])
        self.assertFalse(chain['base_writeback'])

    def test_acceptance_refusal_returns_completed_result_without_replaying_writer(self):
        r,attention=self.make()
        with patch.object(r.acceptance_trace,'prepare',side_effect=ValueError('REFERENCE_REFUSED')):
            with Consumption(r):out=attention()*2
        self.assertTrue(torch.equal(out,torch.full((2,4),198,dtype=torch.bfloat16)))
        self.assertEqual(attention.impl.calls,1);self.assertEqual(r.counts.tolist(),[[0,0,1]])
        self.assertFalse(r.pending);self.assertFalse(r.trace_pending)
        self.assertFalse(r.acceptance_trace.summary()['complete'])

    def test_real_base_view_writer_chain_losses_all_updates_then_off_restores_behavior(self):
        attention=Attention()
        r=types.SimpleNamespace(target_cache={'b3.row15.alias_write_loss':[('s',attention)]},
            model_device=torch.device('cpu'),owner=None,recipe={'handler':'alias'},indices={'s':0},
            counts=torch.zeros(1,3,dtype=torch.int64),alias_context=None,pending={},failure=None,
            weight_pointers={},kv_pointers={},method_pins=[],permanent_bindings=[])
        r._pin=types.MethodType(Runtime._pin,r)
        install(r)
        self.assertTrue(torch.equal(attention(),torch.full((2,4),99,dtype=torch.bfloat16)))
        r.owner='a'
        with Consumption(r):result=attention()*2
        self.assertTrue(torch.equal(result,torch.full((2,4),6,dtype=torch.bfloat16)))
        self.assertEqual(r.counts.tolist(),[[1,1,0]])
        self.assertIsNone(r.failure);self.assertFalse(r.pending)
        r.owner=None
        self.assertTrue(torch.equal(attention(),torch.full((2,4),99,dtype=torch.bfloat16)))
