"""Execute selected, SHA-checked public 0.30 functions with CPU call recorders.

No vLLM import, model, RPC, or NPU. The function bodies are not rewritten.
These fixtures demonstrate branch semantics, not NPU consumer qualification.
"""
import argparse,ast,copy,hashlib,json,os,pathlib,sys,types,unittest
from dataclasses import dataclass
from unittest.mock import patch

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--public',type=pathlib.Path,required=True);parser.add_argument('--output',type=pathlib.Path,required=True)
    args=parser.parse_args();root=pathlib.Path(__file__).resolve().parents[2];sys.path.insert(0,str(root))
    if os.name=='nt':
        dll=os.add_dll_directory(r'C:\Users\admin\.cache\codex-runtimes\codex-primary-runtime\dependencies\native\jxrlib\jxrlib\bin')
    import torch
    from fault_injection.b3.prepared_linear import PreparedInputLedger,pair
    reviewed=[]
    manifests={repo:{row['path']:row['sha256'] for row in json.loads((args.public/(repo+'.json')).read_bytes())['files']} for repo in ('vllm','vllm-ascend')}
    def function(repo,path,entry,namespace):
        source=args.public/repo/path;raw=source.read_bytes();digest=hashlib.sha256(raw).hexdigest()
        assert digest==manifests[repo][path],path
        node=ast.parse(raw)
        for name in entry.split('.'):
            node=next(n for n in node.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name==name)
        assert isinstance(node,ast.FunctionDef)
        module=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),copy.deepcopy(node)],type_ignores=[])
        exec(compile(ast.fix_missing_locations(module),str(source),'exec'),namespace)
        reviewed.append(dict(path=path,entry=entry,sha256=digest,line=node.lineno,body_sha256=hashlib.sha256(ast.dump(node,include_attributes=False).encode()).hexdigest()))
        return namespace[node.name]

    @dataclass(frozen=True)
    class Prepared:
        quantized: torch.Tensor
        scale: torch.Tensor
        output_dtype: torch.dtype

    class SourceTests(unittest.TestCase):
        def test_norm_bias_dispatch_and_return_identity(self):
            calls=[]
            def add_norm(x,residual,weight,bias,eps):
                calls.append((x,residual,weight,bias,eps));return x+1,None,residual+2
            fake=types.SimpleNamespace(ops=types.SimpleNamespace(_C_ascend=types.SimpleNamespace(npu_add_rms_norm_bias=add_norm)))
            namespace=dict(torch=fake,enable_custom_op=lambda:True)
            method=function('vllm-ascend','vllm_ascend/ops/layernorm.py','AscendRMSNorm.forward_oot',namespace)
            npu=types.ModuleType('torch_npu');npu.npu_rms_norm=lambda x,w,e:(x*2,None)
            modules={'torch_npu':npu,'vllm_ascend':types.ModuleType('vllm_ascend'),'vllm_ascend.vllm_ascend_C':types.ModuleType('vllm_ascend.vllm_ascend_C')}
            norm=types.SimpleNamespace(weight=torch.ones(4),bias=torch.full((4,),3.),bias_loaded=True,variance_epsilon=1e-6)
            x=torch.ones(2,4);residual=torch.full((2,4),5.)
            with patch.dict(sys.modules,modules):
                output=method(norm,x);self.assertTrue(torch.equal(output,x*2+3));self.assertEqual(calls,[])
                output,res=method(norm,x,residual)
            self.assertIs(calls[0][0],x);self.assertIs(calls[0][1],residual);self.assertIs(calls[0][3],norm.bias)
            self.assertTrue(torch.equal(output,x+1));self.assertTrue(torch.equal(res,residual+2));self.assertNotEqual(res.data_ptr(),residual.data_ptr())

        def test_actual_norm_body_with_row26_restore_protocol(self):
            sys.path[:0]=[str(root/'experiments/v11_20261206'),str(root/'experiments/b3_full_20261205')]
            from test_030_runtime_paths import add_bias
            from test_row26 import context,proof
            from fault_injection.b3.row26 import ResidualMode
            fake=types.SimpleNamespace(ops=types.SimpleNamespace(_C_ascend=types.SimpleNamespace(npu_add_rms_norm_bias=add_bias)))
            method=function('vllm-ascend','vllm_ascend/ops/layernorm.py','AscendRMSNorm.forward_oot',dict(torch=fake,enable_custom_op=lambda:True))
            modules={n:types.ModuleType(n) for n in ('torch_npu','vllm_ascend','vllm_ascend.vllm_ascend_C')}
            norm=types.SimpleNamespace(weight=torch.ones(5120,dtype=torch.bfloat16),bias=None,variance_epsilon=1e-6)
            r=context();source=torch.full((2,3072),3,dtype=torch.bfloat16);residual=torch.full((2,5120),9,dtype=torch.bfloat16);saved=residual.clone()
            with patch.dict(sys.modules,modules),ResidualMode(r,'s',proof(r,source),residual):
                output,result_residual=method(norm,torch.ones_like(residual),residual)
            self.assertTrue(torch.equal(result_residual[:,:3072],source+1))
            self.assertTrue(torch.equal(result_residual[:,3072:],saved[:,3072:]+1))
            self.assertTrue(torch.equal(residual.view(torch.uint8),saved.view(torch.uint8)))
            self.assertEqual(r.counts.tolist(),[[1,1,0]]);self.assertEqual(r.native.count(),0)

        def test_decoder_full_linear_and_sequence_parallel_layouts(self):
            for sp in (False,True):
                for kind in ('full_attention','linear_attention'):
                    calls=[]
                    def gather(x):calls.append(('gather',len(x)));return torch.cat((x,x))
                    def scatter(x):calls.append(('scatter',len(x)));return x[:2]
                    def norm(x,residual=None):
                        calls.append(('norm',len(x),None if residual is None else len(residual)))
                        return x if residual is None else (x+residual,residual)
                    def attention(**kw):calls.append(('attention',len(kw['hidden_states'])));return kw['hidden_states']
                    def dense(mlp,x):calls.append(('dense_sp',len(x)));return x
                    namespace=dict(torch=torch,sp_all_gather=gather,sp_reduce_scatter=scatter,Qwen3NextSparseMoeBlock=type('Moe',(),{}),_sequence_parallel_dense_mlp_forward=dense)
                    method=function('vllm-ascend','vllm_ascend/patch/worker/patch_qwen3_5.py','AscendQwen3_5DecoderLayer.forward',namespace)
                    module=types.SimpleNamespace(use_attn_reduce_scatter_for_moe=sp,input_layernorm=norm,post_attention_layernorm=norm,layer_type=kind,layer_scale=False,self_attn=attention,linear_attn=attention,mlp=lambda x:x)
                    result,res=method(module,torch.ones(2,4),None,torch.arange(4 if sp else 2))
                    self.assertEqual(tuple(result.shape),(2,4));self.assertEqual(tuple(res.shape),(2,4))
                    self.assertIn(('attention',4 if sp else 2),calls);self.assertIn(('norm',2,2),calls)
                    self.assertEqual(any(c[0]=='dense_sp' for c in calls),sp)

        def linear(self):
            calls=[]
            def dynamic(x,**kw):
                calls.append(('prepare',x,kw));return x.to(torch.int8),torch.ones(x.shape[0])
            def matmul(q,w,ws,**kw):
                calls.append(('consumer',q,kw));return ((q.float()@w.float())*kw['pertoken_scale'].reshape(-1,1)).to(kw['output_dtype'])
            namespace=dict(torch=torch,torch_npu=types.SimpleNamespace(npu_dynamic_quant=dynamic,npu_quant_matmul=matmul),PreparedLinearInput=Prepared)
            path='vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py';prefix='AscendW8A8DynamicLinearMethod.'
            apply=function('vllm-ascend',path,prefix+'apply',namespace)
            prepare=function('vllm-ascend',path,prefix+'prepare_input_for_overlap',namespace)
            scheme=types.SimpleNamespace(act_quant_type=torch.int8);layer=types.SimpleNamespace(weight=torch.ones(4,2,dtype=torch.int8),weight_scale=torch.ones(2))
            return apply,prepare,scheme,layer,calls

        def test_tensor_and_prepared_consumer_paths(self):
            apply,prepare,scheme,layer,calls=self.linear();x=torch.arange(12,dtype=torch.bfloat16).reshape(3,4)
            expected=apply(scheme,layer,x);self.assertEqual([v[0] for v in calls],['prepare','consumer']);calls.clear()
            value=prepare(scheme,layer,x);ledger=PreparedInputLedger();context=dict(declared_type=Prepared,site='qkv',owner='o',generation=1,frame=1,request_ids=['r'])
            ledger.record(value,x,**context);source,q,s=ledger.consume(value,**context)
            actual=apply(scheme,layer,value)
            self.assertEqual([v[0] for v in calls],['prepare','consumer']);self.assertIs(calls[-1][1],q);self.assertIs(calls[-1][2]['pertoken_scale'],s)
            self.assertTrue(torch.equal(actual,expected));self.assertTrue(torch.equal(source,x));ledger.assert_empty()

        def test_prepared_squeeze_and_missing_scale(self):
            apply,prepare,scheme,layer,calls=self.linear();q=torch.ones(3,1,4,dtype=torch.int8);s=torch.ones(3,1)
            value=Prepared(q,s,torch.bfloat16);a,b,_=pair(value,Prepared);result=apply(scheme,layer,value)
            self.assertEqual(result.shape,(3,1,2));self.assertEqual(calls[0][1].data_ptr(),a.data_ptr());self.assertEqual(calls[0][2]['pertoken_scale'].data_ptr(),b.data_ptr())
            self.assertIsNone(prepare(scheme,layer,torch.ones(2,1,4)));self.assertEqual(len(calls),1)
            with self.assertRaises(AssertionError):apply(scheme,layer,Prepared(q,None,torch.bfloat16))

        def test_actual_030_functions_with_installed_prepared_adapter(self):
            sys.path.insert(0,str(root/'experiments/v11_20261206'))
            from test_prepared_runtime import setup,dynamic,matmul,PreparedLinearInput
            from fault_injection.b3.runtime import Consumption
            from fault_injection.b3.prepared_runtime import end_frame,pending
            from fault_injection.b3.primitives import activation_quant
            path='vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py';prefix='AscendW8A8DynamicLinearMethod.'
            namespace=dict(torch=torch,PreparedLinearInput=PreparedLinearInput,
                torch_npu=types.SimpleNamespace(npu_dynamic_quant=lambda x,**kw:dynamic(x),npu_quant_matmul=matmul))
            apply=function('vllm-ascend',path,prefix+'apply',namespace)
            prepare=function('vllm-ascend',path,prefix+'prepare_input_for_overlap',namespace)
            scheme_type=type('AscendW8A8DynamicLinearMethod',(),dict(act_quant_type=torch.int8,apply=apply,prepare_input_for_overlap=prepare))
            x=torch.tensor([[-4.,-1.,.5,7.],[2.,3.,-5.,1.]],dtype=torch.bfloat16)
            for handler in ('saturation','requant','floor','batch','scale_over','scale_transfer','requant_output'):
                runtime,layer,scheme=setup(handler,scheme_type())
                value=scheme.prepare_input_for_overlap(layer,x)
                before=(x.clone(),value.quantized.clone(),value.scale.clone())
                q,s=value.quantized,value.scale
                if handler in ('saturation','requant','floor','batch'):q,s=activation_quant(x,s,handler)
                if handler=='scale_over':s=s*64
                if handler=='scale_transfer':s=s/256
                expected=matmul(q,layer.weight,layer.weight_scale,s)
                if handler=='requant_output':
                    scale=value.scale.reshape(-1,1)/256
                    expected=(torch.round(expected.float()/scale).clamp(-128,127)*scale).to(expected.dtype)
                with Consumption(runtime):actual=scheme.apply(layer,value)+0
                end_frame(runtime)
                self.assertTrue(torch.equal(actual,expected));self.assertIsNone(runtime.failure)
                self.assertEqual(runtime.counts.tolist(),[[1,1,0]]);self.assertEqual(pending(runtime),0)
                self.assertTrue(all(torch.equal(a,b) for a,b in zip(before,(x,value.quantized,value.scale))))

        def test_030_source_admission_uses_reviewed_full_contracts(self):
            from fault_injection.b3.stack import StackAdapter
            from fault_injection.b3.source_contracts import check_source_contract
            from fault_injection.b3.reviewed_source_contracts_030 import CONTRACTS
            import tempfile
            for key,path in [('quant.dynamic','vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py'),('quant.prepared','vllm_ascend/quantization/prepared_linear_input.py')]:
                original=args.public/'vllm-ascend'/path
                self.assertTrue(StackAdapter().check_source(key,original)['admissible'])
                with tempfile.TemporaryDirectory() as directory:
                    target=pathlib.Path(directory)/'source.py';raw=original.read_text(encoding='utf8')
                    target.write_text('# packaging comment\n'+raw,encoding='utf8')
                    self.assertTrue(check_source_contract(target,CONTRACTS[key])['admissible'])
                    changed=(raw.replace('frozen=True','frozen=False') if key=='quant.prepared' else raw.replace('pertoken_scale=pertoken_scale,','pertoken_scale=pertoken_scale*2,'))
                    self.assertNotEqual(changed,raw);target.write_text(changed,encoding='utf8')
                    self.assertFalse(check_source_contract(target,CONTRACTS[key])['admissible'])

        def test_all_six_reviewed_contracts_match_only_the_pinned_branches(self):
            from experiments.v11_20261206.build_030_source_contracts import SPECS
            from fault_injection.b3.stack import StackAdapter
            self.assertEqual(len(SPECS),6)
            for key,(path,_) in SPECS.items():
                result=StackAdapter().check_source(key,args.public/'vllm-ascend'/path)
                self.assertTrue(result['admissible'],(key,result))

        def pcp(self,fail=False):
            calls=[]
            def gather(values,slots,replicated):
                calls.append(dict(kind='gather',rows=values[0].shape[0],replicated=replicated))
                return (torch.cat(values[:1]*2),torch.cat(values[1:]*2)),torch.tensor([4,5,-1,9])
            helper=function('vllm-ascend','vllm_ascend/attention/context_parallel/common_cp.py','get_pcp_num_replicated_tokens',{})
            method=function('vllm-ascend','vllm_ascend/attention/attention_v1.py','AscendAttentionBackendImpl._reshape_and_cache_pcp',dict(_gather_prefill_cache_inputs=gather,get_pcp_num_replicated_tokens=helper))
            metadata=types.SimpleNamespace(slot_mapping=torch.tensor([4,5,-1,9]),pcp_local_num_input_tokens=2,num_actual_tokens=2,num_decode_tokens=1)
            def writer(query,key,value,cache,meta,output):
                calls.append(dict(kind='write',rows=key.shape[0],actual=meta.num_actual_tokens,slots=meta.slot_mapping.tolist()))
                if fail:raise RuntimeError('writer failed')
            impl=types.SimpleNamespace(is_pcp_decode_sharded=True,reshape_and_cache=writer)
            values=dict(query=torch.ones(2,2),key=torch.ones(2,2),value=torch.ones(2,2),kv_cache=(1,2),attn_metadata=metadata,output=torch.zeros(2,2))
            return method,impl,metadata,values,calls

        def test_pcp_writer_sees_gathered_rows_and_restores_metadata(self):
            method,impl,metadata,values,calls=self.pcp();slots=metadata.slot_mapping
            result=method(impl,**values)
            self.assertEqual(calls,[dict(kind='gather',rows=2,replicated=0),dict(kind='write',rows=4,actual=4,slots=[4,5,-1,9])])
            self.assertEqual(result[1].shape[0],4);self.assertIs(metadata.slot_mapping,slots);self.assertEqual(metadata.num_actual_tokens,2)

        def test_pcp_failure_also_restores_metadata(self):
            method,impl,metadata,values,calls=self.pcp(True);slots=metadata.slot_mapping
            with self.assertRaisesRegex(RuntimeError,'writer failed'):method(impl,**values)
            self.assertIs(metadata.slot_mapping,slots);self.assertEqual(metadata.num_actual_tokens,2)

        def test_pcp_short_or_missing_local_count_never_writes(self):
            for count,error in [(3,RuntimeError),(None,AssertionError)]:
                method,impl,metadata,values,calls=self.pcp();metadata.pcp_local_num_input_tokens=count
                with self.assertRaises(error):method(impl,**values)
                self.assertEqual(calls,[])

        def test_mrope_1d_and_three_planes_follow_actual_lookup(self):
            calls=[]
            def fused(**kw):
                calls.append(kw);q=kw['qkv'][:,:2];return q,q,q,None
            fake=types.SimpleNamespace(ops=types.SimpleNamespace(vllm=types.SimpleNamespace(triton_split_qkv_rmsnorm_mrope=fused)))
            namespace=dict(torch=fake)
            path='vllm_ascend/patch/worker/patch_qwen3_5.py'
            function('vllm-ascend',path,'_uses_multimodal_rope',namespace)
            method=function('vllm-ascend',path,'AscendQwen3NextAttention.forward',namespace)
            cache=torch.arange(64).reshape(8,8).to(torch.bfloat16)
            module=types.SimpleNamespace(config=types.SimpleNamespace(model_type='qwen3_5',rms_norm_eps=1e-6),rotary_emb=types.SimpleNamespace(cos_sin_cache=cache,mrope_section=[1,1,0],mrope_interleaved=True,rotary_dim=2),qkv_proj=lambda x:(x,None),q_norm=types.SimpleNamespace(weight=torch.zeros(2)),k_norm=types.SimpleNamespace(weight=torch.zeros(2)),num_heads=1,num_kv_heads=1,head_dim=2,attn_output_gate=False,attn=lambda q,k,v:q+k+v,o_proj=lambda x:(x,None))
            for positions in (torch.tensor([1,2]),torch.tensor([[1,2],[2,3],[3,4]])):
                output=torch.zeros(2,2);method(module,positions,torch.ones(2,6),output)
                expected=cache[positions.expand(3,-1) if positions.ndim==1 else positions].float()
                self.assertTrue(torch.equal(calls[-1]['cos_sin'],expected));self.assertTrue(torch.equal(output,torch.full((2,2),3.)))

    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(SourceTests))
    report=dict(status='PASSED' if result.wasSuccessful() else 'FAILED',tests=result.testsRun,errors=len(result.errors),failures=len(result.failures),source_functions=list({(v['path'],v['entry']):v for v in reviewed}.values()),scope='unchanged public function bodies with CPU call recorders; no framework import or NPU',prepared_runtime_adapter_tested=True,npu_verified=False,qualification_granted=False)
    args.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='source_functions'}));return not result.wasSuccessful()

if __name__=='__main__':raise SystemExit(main())
