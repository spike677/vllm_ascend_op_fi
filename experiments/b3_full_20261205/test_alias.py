import types
import unittest
import torch
from fault_injection.b3.alias import install
from fault_injection.b3.runtime import Runtime,Consumption


class AscendAttentionBackendImpl:
    def forward(self,output):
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
