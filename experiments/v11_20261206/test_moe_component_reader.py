import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch
from fault_injection.b3 import moe_component_reader as reader

def fixture():
    class AscendMoERunner:
        def _forward_impl(self,*args):return args[0]*2
    class AscendRoutedExperts:
        def forward_impl(self,*args):return args[0]*3
    layer=AscendMoERunner();routed=AscendRoutedExperts();layer.routed_experts=routed
    layer.moe_config=NS(ep_size=1,tp_size=2);layer.hidden_size=4
    layers={'moe':layer};parallel=NS(prefill_context_parallel_size=1,decode_context_parallel_size=1,data_parallel_size=1)
    runtime=NS(runner=NS(compilation_config=NS(static_forward_context=layers),vllm_config=NS(parallel_config=parallel)),model=NS(named_modules=lambda:[('moe',layer),('routed',routed)]))
    context=NS(no_compile_layers=dict(layers),moe_layer_index=0,all_moe_layers=['moe'],attn_metadata={'mla':object()})
    args=dict(hidden_states=torch.ones(2,4),router_logits=torch.zeros(2,4),shared_experts_input=None,input_ids=None,layer_name='from_forward_context',hidden_dim_unpadded=0)
    mods={reader.RUNNER:NS(_USE_LAYERNAME=False),reader.ASCEND:NS(AscendMoERunner=AscendMoERunner),reader.ROUTED:NS(AscendRoutedExperts=AscendRoutedExperts)}
    return runtime,context,args,mods,layer

class Tests(unittest.TestCase):
    def test_only_hidden_input_and_no_context_index_advance(self):
        r,c,a,m,l=fixture()
        with patch.dict(sys.modules,m),patch.object(reader,'source_proof'):
            result=reader.numeric_arguments(r,a,c)
        self.assertEqual(len(result),1);self.assertIs(result[0],a['hidden_states']);self.assertEqual(c.moe_layer_index,0)
        self.assertTrue(torch.equal(l._forward_impl(*result),a['hidden_states']*2))

    def test_explicit_name_and_schema_dispatch(self):
        r,c,a,m,l=fixture();a['layer_name']='moe'
        m['vllm.forward_context']=NS(get_forward_context=lambda:c)
        schema=NS(name='vllm::moe_forward_shared',arguments=[NS(name=k) for k in a])
        with patch.dict(sys.modules,m),patch.object(reader,'source_proof'):
            result=reader.select(r,schema,tuple(a.values()),{})
            self.assertIs(result[0],a['hidden_states'])
            self.assertIsNone(reader.select(r,NS(name='vllm::moe_forward'),(),{}))

    def test_unknown_source_owner_branch_and_empty_call_refused(self):
        cases=('source','context','runner','routed','not_member','cp','dp','ep','tp','input_ids','padded','shape','empty','dummy','index','opaque_name','schema')
        for case in cases:
            with self.subTest(case=case):
                r,c,a,m,l=fixture()
                if case=='context':c.no_compile_layers['moe']=NS()
                if case=='runner':l._forward_impl=lambda *args:None
                if case=='routed':l.routed_experts.forward_impl=lambda *args:None
                if case=='not_member':r.model.named_modules=lambda:[]
                if case=='cp':r.runner.vllm_config.parallel_config.decode_context_parallel_size=2
                if case=='dp':r.runner.vllm_config.parallel_config.data_parallel_size=2
                if case=='ep':l.moe_config.ep_size=2
                if case=='tp':l.moe_config.tp_size=4
                if case=='input_ids':a['input_ids']=torch.tensor([1])
                if case=='padded':a['hidden_dim_unpadded']=4
                if case=='shape':a['hidden_states']=torch.ones(2,5)
                if case=='empty':a['hidden_states']=torch.ones(0,4)
                if case=='dummy':c.attn_metadata=None
                if case=='index':c.moe_layer_index=1
                if case=='opaque_name':m[reader.RUNNER]._USE_LAYERNAME=True
                if case=='schema':a['extra']=None
                with patch.dict(sys.modules,m),patch.object(reader,'source_proof',side_effect=ValueError('source') if case=='source' else None):
                    self.assertIsNone(reader.numeric_arguments(r,a,c))

    def test_source_manifest_requires_all_exact_files(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'source.py';p.write_bytes(b'reviewed');sha=hashlib.sha256(p.read_bytes()).hexdigest()
            with patch.dict(sys.modules,{'fake':NS(__file__=str(p))}),patch.object(reader,'SOURCES',{'fake':sha}):
                reader.source_proof(NS())
                p.write_bytes(b'changed')
                with self.assertRaises(ValueError):reader.source_proof(NS())
            with patch.object(reader,'SOURCES',{'missing':sha}):
                with self.assertRaises(ValueError):reader.source_proof(NS())

if __name__=='__main__':unittest.main()
