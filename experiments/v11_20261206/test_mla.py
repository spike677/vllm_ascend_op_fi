import types,unittest
import torch
from fault_injection.b3.mla_rope import operands,MLARopeMode,validate
from fault_injection.b3.acceptance_trace import AcceptanceTrace
from fault_injection.b3.group import Group
from fault_injection.b3 import mla_admission
from test_model_roles import Unit,model_fixture

S=types.SimpleNamespace


def data(prefill=True):
    pos=torch.tensor([1,2,3]);tables=(torch.arange(8192*4,dtype=torch.float32).view(8192,4),torch.ones(8192,4))
    part=S(input_positions=pos,cos=tables[0][pos].unsqueeze(1).unsqueeze(2),sin=tables[1][pos].unsqueeze(1).unsqueeze(2))
    meta=S(num_actual_tokens=3,num_prefills=int(prefill),num_decodes=int(not prefill),prefill=part if prefill else None,decode=None if prefill else part)
    return meta,part,tables


class Op:
    def __init__(self,kv=False,explode=False):
        fields=['x','weight','cos','sin'] if kv else ['x','cos','sin']
        self._schema=S(name='npu::npu_kv_rmsnorm_rope_cache' if kv else 'npu::npu_interleave_rope',
                       arguments=[S(name=n,default_value=None) for n in fields])
        self.calls=[];self.explode=explode
    def __call__(self,*args,**kwargs):
        values={f.name:v for f,v in zip(self._schema.arguments,args)};values.update(kwargs);self.calls.append(values)
        if self.explode:raise RuntimeError('operator failed')
        return values['cos']+values['sin']


class MLAProbeTests(unittest.TestCase):
    def test_private_lookup_preserves_metadata_and_fixed_b3_shift(self):
        for prefill in (True,False):
            meta,part,tables=data(prefill);before=(part.cos.clone(),part.sin.clone(),part.input_positions.clone())
            original,wrong,pos,donor=operands(meta,prefill,tables,['r'])
            self.assertEqual(donor.tolist(),[4096,4097,4098])
            self.assertTrue(torch.equal(wrong[0],tables[0][donor].unsqueeze(1).unsqueeze(2)))
            for a,b in zip((part.cos,part.sin,pos),before):self.assertTrue(torch.equal(a,b))
            self.assertNotEqual(wrong[0].data_ptr(),original[0].data_ptr())

    def test_wrong_layout_rows_range_and_mixed_frame_refuse_without_write(self):
        for change in ('rows','range','lookup','mixed','two_requests'):
            meta,part,tables=data();original=part.cos.clone()
            if change=='rows':meta.num_actual_tokens=4
            elif change=='range':part.input_positions[0]=-1
            elif change=='lookup':part.input_positions[0]=4
            elif change=='mixed':meta.num_decodes=1
            with self.assertRaises(ValueError):operands(meta,True,tables,['a','b'] if change=='two_requests' else ['a'])
            self.assertTrue(torch.equal(part.cos,original))

    def mode(self):
        meta,part,tables=data();a,b,p,d=operands(meta,True,tables,['request'])
        runtime=S(indices={'site':0},counts=torch.zeros((1,3),dtype=torch.int64),failure=None,sequence=1,request_ids=['request'],
                  acceptance_trace=AcceptanceTrace(mode='acceptance',rank=0,owner='o',generation=1,recipe_sha256='a'*64))
        return MLARopeMode(runtime,'site',a,b,p,d,tables),runtime,a,b

    def test_real_consumer_order_single_call_and_private_recovery_proofs(self):
        mode,r,a,b=self.mode();before=[x.clone() for x in a];q=Op();kv=Op(True)
        qout=mode.__torch_dispatch__(q,(),(torch.zeros(1),*a))
        kout=mode.__torch_dispatch__(kv,(),(torch.zeros(1),torch.ones(1),*a))
        self.assertTrue(torch.equal(qout,b[0]+b[1]));self.assertTrue(torch.equal(kout,qout))
        self.assertEqual(len(q.calls),1);self.assertEqual(len(kv.calls),1)
        self.assertEqual(mode.calls,['q','kv']);self.assertEqual(r.counts.tolist(),[[2,2,0]])
        doc=r.acceptance_trace.document();self.assertTrue(doc['complete']);self.assertEqual(doc['counts']['restored'],4)
        for x,y in zip(a,before):self.assertTrue(torch.equal(x,y))

    def test_foreign_operand_order_and_operator_failure_never_create_consumption(self):
        mode,r,a,b=self.mode();kv=Op(True)
        mode.__torch_dispatch__(kv,(),(torch.zeros(1),torch.ones(1),*a))
        self.assertEqual(r.counts.tolist(),[[0,0,1]]);self.assertIs(kv.calls[0]['cos'],a[0])
        mode,r,a,b=self.mode();q=Op()
        mode.__torch_dispatch__(q,(),(torch.zeros(1),a[0].clone(),a[1]))
        self.assertEqual(r.counts.tolist(),[[0,0,1]])
        mode,r,a,b=self.mode();q=Op(explode=True)
        with self.assertRaises(RuntimeError):mode.__torch_dispatch__(q,(),(torch.zeros(1),*a))
        self.assertEqual(len(q.calls),1);self.assertEqual(r.acceptance_trace.document()['counts']['consumed'],0)

    def test_foreign_preprocess_wrapper_and_unsupported_variants_refuse(self):
        class Impl:
            use_mla_rope=True;fa_quant_layer=False;speculative_config=None
            def mla_preprocess_prefill(self,q_c,kv_no_split,kv_cache,attn_metadata):pass
            def mla_preprocess_decode(self,q_c,kv_no_split,kv_cache,attn_metadata):pass
        impl=Impl();parent=S(attn=S(impl=impl));runtime=S(model_device=torch.device('cpu'))
        self.assertIs(validate(runtime,parent),impl)
        impl.mla_preprocess_decode=lambda *a:None
        with self.assertRaises(ValueError):validate(runtime,parent)
        del impl.mla_preprocess_decode;impl.fa_quant_layer=True
        with self.assertRaises(ValueError):validate(runtime,parent)

    def test_structural_selection_does_not_change_qwen_and_limits_mla_scope(self):
        from fault_injection.b3.model_roles import SemanticTargets
        qwen,runner=model_fixture();self.assertFalse(mla_admission.selected(SemanticTargets(qwen)))
        layer=Unit();layer.self_attn=Unit();layer.self_attn.kv_a_proj_with_mqa=Unit();resolver=S(layers=[layer])
        self.assertTrue(mla_admission.selected(resolver))
        parallel=S(enable_expert_parallel=False,prefill_context_parallel_size=1,decode_context_parallel_size=1)
        runtime=S(group=Group((0,1),0),runner=S(vllm_config=S(parallel_config=parallel)),model_device=torch.device('cpu'))
        for name in mla_admission.INITIAL_RECIPES:mla_admission.validate_recipe(runtime,resolver,name)
        with self.assertRaises(ValueError):mla_admission.validate_recipe(runtime,resolver,'b3.row14.key_integer_quant.token_post')
        parallel.enable_expert_parallel=True
        with self.assertRaises(ValueError):mla_admission.validate_recipe(runtime,resolver,'b3.row18.norm_output')
        parallel.enable_expert_parallel=False;runtime.group=Group((0,1,2,3),0)
        with self.assertRaises(ValueError):mla_admission.validate_recipe(runtime,resolver,'b3.row18.norm_output')


if __name__=='__main__':unittest.main()
