import types
import unittest
from unittest.mock import patch
import torch
from fault_injection.b3.native import ResidualMode,KVTail,FIACapture,owned_copy,validate_residual_sources
from fault_injection.b3.quant import QuantMode
from test_quant import dynamic_quant,qmm
from fault_injection.b3.recipes import native_projection_width
from fault_injection.b3.acceptance_trace import AcceptanceTrace


class FakeNative:
    """ABI protocol double; these tests make no claim of NPU Native evidence."""
    def __init__(self):self.rows={};self.serial=0;self.copy_count=0
    def acquire(self,t):
        self.serial+=1;self.rows[self.serial]=[t,t.clone(),False,False];return self.serial
    def copy(self,dst,src):
        self.rows[dst][0].copy_(self.rows[src][0]);self.rows[dst][2]=True;self.copy_count+=1
    def apply(self,token,mode,indices):
        assert mode==5
        self.rows[token][0].view(-1)[indices]=0
        self.rows[token][2]=True
    def consumed(self,token):self.rows[token][3]=True
    def restore(self,token):
        t,saved,written,consumed=self.rows[token]
        if written and not consumed:raise RuntimeError('CONSUMER_REQUIRED')
        t.copy_(saved);del self.rows[token]
    def count(self):return len(self.rows)


@torch.library.custom_op('b3_nativetest::npu_add_rms_norm',mutates_args=())
def add_norm(x:torch.Tensor,residual:torch.Tensor)->tuple[torch.Tensor,torch.Tensor]:
    summed=x+residual
    return summed.clone(),summed


@torch.library.custom_op('b3_nativetest::npu_fused_infer_attention_score',mutates_args=())
def paged(value:torch.Tensor,block_table:torch.Tensor)->tuple[torch.Tensor,torch.Tensor]:
    return value.clone(),torch.zeros(1)


def runtime():
    return types.SimpleNamespace(native=FakeNative(),indices={'s':0},counts=torch.zeros(1,3,dtype=torch.int64),failure=None)


class NativeProtocolTests(unittest.TestCase):
    def test_fia_diagnostic_preserves_full_live_shapes_without_writes(self):
        r=runtime();r.native_fia_sources={};r.sequence=4;r.request_ids=['request-a']
        output=torch.ones((3,2,4),dtype=torch.bfloat16)
        with FIACapture(r,'s'):captured,_=paged(output,torch.tensor([[0]]))
        self.assertTrue(torch.equal(captured,output))
        self.assertEqual(r.native_fia_shapes['s']['shape'],[3,2,4])
        self.assertEqual(r.native_fia_shapes['s']['sequence'],4)
        self.assertEqual(r.native_fia_shapes['s']['request_ids'],['request-a'])
        x=torch.ones((3,12),dtype=torch.bfloat16);residual=x*2;before=residual.clone()
        with ResidualMode(r,'s',r.native_fia_sources['s'],residual):result,_=add_norm(x,residual)
        diagnostic=r.native_mapping_diagnostics['s']
        self.assertEqual(diagnostic['fia_output']['shape'],[3,2,4])
        self.assertEqual(diagnostic['residual_full']['shape'],[3,12])
        self.assertEqual(diagnostic['source']['shape'],[1,8])
        self.assertEqual(r.native.copy_count,0);self.assertEqual(r.native.count(),0)
        self.assertTrue(torch.equal(result,x+before));self.assertTrue(torch.equal(residual,before))

    def test_whole_residual_scope_uses_local_input_width_and_rejects_unknown_metadata(self):
        layer=types.SimpleNamespace(input_layernorm=types.SimpleNamespace(weight=torch.ones(8)))
        self.assertTrue(native_projection_width(types.SimpleNamespace(input_size_per_partition=8),layer)['legal'])
        narrow=native_projection_width(types.SimpleNamespace(input_size_per_partition=4,input_size=8),layer)
        self.assertFalse(narrow['legal']);self.assertEqual(narrow['input_width'],4)
        with self.assertRaisesRegex(ValueError,'LOCAL_WIDTH_UNPROVEN'):
            native_projection_width(types.SimpleNamespace(input_size=8),layer)

    def test_decoder_validates_actual_patched_forward_not_defining_class(self):
        class Norm:pass
        class Decoder:
            def forward(self):pass
        layer=Decoder();layer.input_layernorm=Norm();layer.post_attention_layernorm=Norm()
        paths=[]
        def source(obj):
            paths.append(obj)
            return 'forward' if getattr(obj,'__self__',None) is layer else 'norm'
        hashes={'forward':'b642c10eb68978ca0df25f92ea866add08b31e654d99e78eaac0195d8bc6c74b',
                'norm':'b173bf93aa86da125c02b8e2e3b3711ae8128742b7b0a4ffb2a7232433ed6755'}
        r=types.SimpleNamespace(model_device=types.SimpleNamespace(type='npu'),modules={'layer':layer},_source_sha=hashes.__getitem__)
        with patch('fault_injection.b3.native.inspect.getsourcefile',source):validate_residual_sources(r)
        self.assertIs(paths[0].__self__,layer)
        hashes['forward']='different'
        with patch('fault_injection.b3.native.inspect.getsourcefile',source):
            with self.assertRaisesRegex(ValueError,'SOURCE_CHANGED:decoder'):validate_residual_sources(r)

    def test_real_residual_consumer_full_row_and_shape_failure_before_write(self):
        r=runtime();x=torch.ones((2,8),dtype=torch.bfloat16);residual=x*2;source=x[-1:]*9
        before=residual.clone()
        with ResidualMode(r,'s',source,residual):out,_=add_norm(x,residual)
        self.assertTrue(torch.equal(out[-1],torch.full((8,),10,dtype=torch.bfloat16)))
        self.assertTrue(torch.equal(residual,before));self.assertEqual(r.native.count(),0)
        self.assertEqual(r.counts.tolist(),[[1,1,0]])
        calls=r.native.copy_count
        with ResidualMode(r,'s',source[:,:4],residual):out,_=add_norm(x,residual)
        self.assertEqual(r.native.copy_count,calls)
        self.assertEqual(r.failure,'B3_FIA_WHOLE_RESIDUAL_ROW_MAPPING_UNPROVEN')
        self.assertEqual(r.native_mapping_diagnostics['s']['source']['shape'],[1,4])
        self.assertEqual(r.native_mapping_diagnostics['s']['target']['shape'],[1,8])

    def test_input_full_mapping_real_quant_pair_and_exact_restore(self):
        r=runtime();r.indices={'layer.q':0};r.recipe={'handler':'input_buffer_swap'};r.request_ids=['one'];r.pending={}
        x=torch.ones((2,8),dtype=torch.bfloat16);source=torch.arange(1,17).reshape(2,8).to(torch.bfloat16)
        r.native_residuals={'layer':source};before=x.clone();w=torch.ones((8,3),dtype=torch.int8);scale=torch.ones(3)
        eq,es=dynamic_quant(source);expected=qmm(eq,w,scale,es)
        with QuantMode(r,'layer.q',x):
            q,s=dynamic_quant(x);result=qmm(q,w,scale,s)
        self.assertTrue(torch.equal(result,expected));self.assertTrue(torch.equal(x,before))
        self.assertEqual(r.native.count(),0);self.assertEqual(r.counts.tolist(),[[1,1,0]])

    def test_v_tail32_each_head_actual_consumer_then_exact_restore(self):
        r=runtime();cache=torch.ones((2,2,2,64),dtype=torch.bfloat16);impl=types.SimpleNamespace(value_cache=cache)
        r.native_kv_writes={'s':dict(slot=3,valid=torch.tensor(True))};before=cache.clone()
        with KVTail(r,'s',impl):result,_=paged(cache,torch.tensor([[0,1]]))
        expected=before.clone();expected.view(-1,2,64)[3,:,32:]=0
        self.assertTrue(torch.equal(result,expected));self.assertTrue(torch.equal(cache,before))
        self.assertEqual(r.native.count(),0);self.assertEqual(r.counts.tolist(),[[1,1,0]])
        r.native_kv_writes={'s':dict(slot=3,valid=torch.tensor(False))}
        with KVTail(r,'s',impl):result,_=paged(cache,torch.tensor([[0,1]]))
        self.assertTrue(torch.equal(result,before));self.assertEqual(r.native.count(),0)

    def test_shared_source_refuses_without_native_acquire(self):
        native=FakeNative();x=torch.ones((2,8),dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError,'MAPPING'):owned_copy(native,x,x)
        self.assertEqual(native.count(),0)

    def trace(self,r):
        r.acceptance_trace=AcceptanceTrace(mode='acceptance',rank=0,owner='o',generation=1,recipe_sha256='a'*64)
        r.sequence=1;r.request_ids=['one'];r.native_config={'sha256':'b'*64}

    def test_native_input_trace_actual_read_restore_and_prewrite_refusal(self):
        for refuse in (False,True):
            r=runtime();self.trace(r);r.indices={'layer.q':0};r.recipe={'handler':'input_buffer_swap'};r.pending={}
            x=torch.ones((2,8),dtype=torch.bfloat16);source=torch.arange(1,17).reshape(2,8).to(torch.bfloat16)
            r.native_residuals={'layer':source};before=x.clone();w=torch.ones((8,3),dtype=torch.int8);scale=torch.ones(3)
            if refuse:r.acceptance_trace.prepare=lambda *args:(_ for _ in ()).throw(ValueError('BEFORE_WRITE_REFUSED'))
            with QuantMode(r,'layer.q',x):
                q,s=dynamic_quant(x);result=qmm(q,w,scale,s)
            self.assertEqual(r.acceptance_trace.summary()['complete'],not refuse)
            self.assertTrue(torch.equal(x,before));self.assertEqual(r.native.count(),0)
            if refuse:self.assertEqual(r.native.copy_count,0)
            else:self.assertEqual(r.acceptance_trace.events[0]['readers'],['b3_quanttest::npu_dynamic_quant'])

    def test_native_tail_trace_detects_wrong_write_without_skipping_standard_restore(self):
        for wrong in (False,True):
            r=runtime();self.trace(r);cache=torch.ones((2,2,2,64),dtype=torch.bfloat16);before=cache.clone()
            impl=types.SimpleNamespace(value_cache=cache);r.native_kv_writes={'s':dict(slot=3,valid=torch.tensor(True))}
            if wrong:
                apply=r.native.apply
                def bad(token,mode,indices):
                    apply(token,mode,indices);r.native.rows[token][0][indices]=-123
                r.native.apply=bad
            with KVTail(r,'s',impl):result,_=paged(cache,torch.tensor([[0,1]]))
            self.assertTrue(torch.equal(cache,before));self.assertEqual(r.native.count(),0)
            self.assertEqual(r.acceptance_trace.summary()['complete'],not wrong)
            self.assertEqual(r.acceptance_trace.events[0]['counts']['restored'],1)
            self.assertEqual(r.acceptance_trace.events[0]['counts']['failed'],int(wrong))
