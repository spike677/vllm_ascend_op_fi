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
    return qkv[:,:num_q_heads*head_size].clone(),qkv[:,:num_kv_heads*head_size].clone(),qkv[:,:num_kv_heads*head_size].clone(),qkv[:,:num_q_heads*head_size].clone()
LIB.impl('triton_split_qkv_rmsnorm_mrope',forward,'CPU')
OP=torch.ops.dcat_rope_contract_test.triton_split_qkv_rmsnorm_mrope.default

class RopeObservationTests(unittest.TestCase):
    def test_actual_options_no_replay_no_mutation(self):
        runner=types.SimpleNamespace(input_batch=types.SimpleNamespace(_req_ids=['p'],req_id_to_index={'p':0}))
        tensors=[torch.randn(3,12),torch.randn(2),torch.randn(2),torch.randn(3,3,4)]
        saved=[x.clone() for x in tensors]
        o=r.RopeObserver(torch.nn.Identity(),runner,rank=0,max_events=1000,max_bytes=1024*1024)
        options=dict(num_q_heads=2,num_kv_heads=1,head_size=2,eps=1e-5,mrope_section=[1,1,0],is_interleaved=True,rope_dim=2,has_gate=True)
        CALLS.clear()
        with patch.object(r,'SCHEMAS',(str(OP._schema),)):
            with o.scope('execute_model',(types.SimpleNamespace(num_scheduled_tokens={'p':3}),),{}):
                result=OP(*tensors,**options)
        self.assertEqual(len(CALLS),1)
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(saved,tensors)))
        self.assertTrue(all(torch.equal(x,tensors[0][:,:x.shape[1]]) for x in result))
        self.assertEqual(o.errors,[])
        events=[e for e in o.events if e['kind']=='operator' and e['schema']==str(OP._schema)]
        self.assertEqual(len(events),1)
        self.assertEqual(events[0]['actual_options'],options)
        self.assertTrue(events[0]['actual_options_complete'])
        self.assertEqual(events[0]['actual_option_sources']['has_gate'],'provided')

    def test_complete_parent_join_and_negative_proofs(self):
        import copy
        from fault_injection.b3 import rope_contract_join as join
        from fault_injection.b3.environment import fingerprint
        class Parent(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.rotary_emb=types.SimpleNamespace(cos_sin_cache=torch.randn(8192,2),mrope_section=[1,0,0],mrope_interleaved=True,rotary_dim=2)
                self.num_heads=2;self.num_kv_heads=1;self.head_dim=2;self.config=types.SimpleNamespace(rms_norm_eps=1e-5);self.attn_output_gate=True
            def forward(self,positions,hidden):
                return OP(hidden,torch.ones(2),torch.ones(2),self.rotary_emb.cos_sin_cache[positions],2,1,2,1e-5,[1,0,0],True,2,has_gate=True)[0]
        module=Parent();positions=torch.tensor([3,4,5]).expand(3,-1);x=torch.randn(3,12)
        runner=types.SimpleNamespace(input_batch=types.SimpleNamespace(_req_ids=['p'],req_id_to_index={'p':0}))
        o=r.RopeObserver(module,runner,rank=0,max_events=1000,max_bytes=1024*1024);r.install_parents(o,{'a.rotary_emb':module})
        try:
            with patch.object(r,'SCHEMAS',(str(OP._schema),)):
                with o.scope('execute_model',(types.SimpleNamespace(num_scheduled_tokens={'p':3}),),{}):module(positions,x)
        finally:o.remove()
        self.assertEqual(o.errors,[]);self.assertFalse(module._forward_hooks);self.assertFalse(module._forward_pre_hooks)
        pages=[o.page(0,256)]
        with patch.object(join,'FUSED',str(OP._schema)):
            self.assertEqual(len(join.review_pages(pages,['a.rotary_emb'])['calls']),1)
            for defect in ('options','lookup','rows','outputs'):
                changed=copy.deepcopy(pages)
                event=next(e for e in changed[0]['events'] if e['kind']=='operator' and e['schema']==str(OP._schema))
                if defect=='options':event['actual_options']['has_gate']=False
                if defect=='lookup':event['lookup']['verified']=False
                if defect=='rows':next(e for e in changed[0]['events'] if e['kind']=='rope_end')['rows']['request_ids']=['wrong']
                if defect=='outputs':event['outputs'][1]['shape']=[3,99]
                changed[0]['sha256']=fingerprint({k:v for k,v in changed[0].items() if k!='sha256'})
                with self.assertRaises(ValueError):join.review_pages(changed,['a.rotary_emb'])

    def test_actual_parent_lookup_and_fault_cache_without_mutation(self):
        cache=torch.randn(8192,4)
        module=types.SimpleNamespace(rotary_emb=types.SimpleNamespace(cos_sin_cache=cache,mrope_section=[1,1,0],mrope_interleaved=True,rotary_dim=2),
            num_heads=2,num_kv_heads=1,head_dim=2,config=types.SimpleNamespace(rms_norm_eps=1e-5),attn_output_gate=True)
        positions=torch.tensor([4095,4096,4100]);pos=positions.expand(3,-1);saved=cache.clone()
        for handler,donor in ((None,pos),('position_clip',pos.clamp_max(4095)),('position_row_swap',(pos+4095)%8192)):
            proof=r.lookup_proof(module,positions,cache[donor],handler)
            self.assertTrue(proof['verified']);self.assertEqual(proof['position_max'],4100)
            self.assertEqual(proof['changed_positions'],int((pos!=donor).sum()))
            self.assertTrue(torch.equal(cache,saved))
        with self.assertRaisesRegex(ValueError,'LOOKUP_DIFFER'):r.lookup_proof(module,positions,cache[pos]+1,None)
        with self.assertRaisesRegex(ValueError,'POSITION_BOUNDS'):r.lookup_proof(module,torch.tensor([8192]),cache[:1],None)
        with self.assertRaisesRegex(ValueError,'HANDLER_UNREVIEWED'):r.lookup_proof(module,positions,cache[pos],'unknown')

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
