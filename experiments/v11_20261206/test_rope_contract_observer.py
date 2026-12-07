"""Test metadata capture and single delegation; this is not an NPU RoPE oracle."""
import types
import unittest
from unittest.mock import patch
import torch
from fault_injection.b3 import rope_contract_observer as r
from fault_injection.b3.quant_contract_observer import actual_options

LIB=torch.library.Library('dcat_rope_contract_test','DEF')
LIB.define(r.FUSED.split('::',1)[1])
CALLS=[]
def forward(qkv,q_weight,k_weight,cos_sin,num_q_heads,num_kv_heads,head_size,eps,mrope_section,is_interleaved,rope_dim=None,q_bias=None,k_bias=None,has_gate=False):
    CALLS.append((num_q_heads,num_kv_heads,head_size,eps,list(mrope_section),is_interleaved,rope_dim,has_gate))
    return qkv.clone(),qkv.clone(),qkv.clone(),qkv.clone()
LIB.impl('triton_split_qkv_rmsnorm_mrope',forward,'CPU')
OP=torch.ops.dcat_rope_contract_test.triton_split_qkv_rmsnorm_mrope.default

class RopeObservationTests(unittest.TestCase):
    def test_actual_options_no_replay_no_mutation(self):
        runner=types.SimpleNamespace(input_batch=types.SimpleNamespace(_req_ids=['p'],req_id_to_index={'p':0}))
        tensors=[torch.randn(3,8),torch.randn(2),torch.randn(2),torch.randn(3,3,4)]
        saved=[x.clone() for x in tensors]
        o=r.RopeObserver(torch.nn.Identity(),runner,rank=0,max_events=1000,max_bytes=1024*1024)
        options=dict(num_q_heads=2,num_kv_heads=1,head_size=2,eps=1e-5,mrope_section=[1,1,0],is_interleaved=True,rope_dim=2,has_gate=True)
        CALLS.clear()
        with patch.object(r,'SCHEMAS',(str(OP._schema),)):
            with o.scope('execute_model',(types.SimpleNamespace(num_scheduled_tokens={'p':3}),),{}):
                result=OP(*tensors,**options)
        self.assertEqual(len(CALLS),1)
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(saved,tensors)))
        self.assertTrue(all(torch.equal(x,tensors[0]) for x in result))
        self.assertEqual(o.errors,[])
        events=[e for e in o.events if e['kind']=='operator' and e['schema']==str(OP._schema)]
        self.assertEqual(len(events),1)
        self.assertEqual(events[0]['actual_options'],options)
        self.assertTrue(events[0]['actual_options_complete'])
        self.assertEqual(events[0]['actual_option_sources']['has_gate'],'provided')

    def test_missing_or_malformed_options_rejected(self):
        schema=torch._C.parse_schema(r.FUSED)
        x=torch.ones(2)
        with self.assertRaises(ValueError):actual_options(schema,(x,x,x,x),{})
        values=dict(num_q_heads=2,num_kv_heads=1,head_size=2,eps=1e-5,mrope_section=[1,'bad'],is_interleaved=True)
        with self.assertRaises(ValueError):actual_options(schema,(x,x,x,x),values)
        values['mrope_section']=[1,1,0]
        options=actual_options(schema,(x,x,x,x),values)
        self.assertEqual(options['actual_options']['has_gate'],False)
        self.assertEqual(options['actual_option_sources']['has_gate'],'omitted_schema_default')

if __name__=='__main__':unittest.main()
