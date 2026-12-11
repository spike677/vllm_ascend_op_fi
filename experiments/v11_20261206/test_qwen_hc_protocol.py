import sys
import unittest
from types import SimpleNamespace as NS,FunctionType,MethodType
from unittest.mock import patch
import torch
from fault_injection.b3 import qwen_hc_protocol as protocol


def fixture():
    def template(self,*args,**kwargs):return None
    def cls(module,name,methods):
        attrs={'__module__':module}
        for method,origin in methods.items():
            fn=FunctionType(template.__code__,{});fn.__module__,fn.__qualname__=origin;attrs[method]=fn
        return type(name,(),attrs)
    am='vllm.models.qwen4_exp.amd.model';hm='vllm_ascend.models.qwen4_exp.hc_fused'
    H=cls(hm,'AscendTextGatedResidual',{m:(hm,'AscendTextGatedResidual.'+m) for m in ('mix','combine','combine_and_mix','_can_mix_textgr_nz')})
    M=cls(am,'Qwen4ExpSparseMoeBlock',{'forward':('vllm.model_executor.models.qwen3_next','Qwen3NextSparseMoeBlock.forward')})
    L=cls(am,'Qwen4ExpDecoderLayer',{'forward':(am,'Qwen4ExpDecoderLayer.forward')})
    dm='vllm_ascend.models.qwen4_exp.model'
    D=cls(dm,'AscendQwen4ExpModel',{'forward':(dm,'AscendQwen4ExpModel.forward')})
    def hc():
        h=H();h._textgr_enabled=True;h._textgr_gamma=torch.ones(16);h.hyper_hidden_size=16;h.hc_count=4;return h
    layers=[]
    for kind in ('full_attention','linear_attention'):
        l=L();l.layer_type=kind;l.use_sequence_parallel=l.use_hc_sequence_parallel=False;l.mlp=M();l.mlp.is_sequence_parallel=False
        l.attn_hyper_connection=hc();l.mlp_hyper_connection=hc();layers.append(l)
    d=D();d.layers=layers;d.config=NS(model_type='qwen4_exp_text',num_hidden_layers=2,layer_types=['full_attention','linear_attention'],hc_count=4,hidden_size=4)
    d.start_layer=0;d.end_layer=2;d.use_hc_sequence_parallel=False;d.hyper_connection_mixer=hc()
    r=NS(vllm_config=NS(model_config=NS(enforce_eager=True,dtype=torch.bfloat16),parallel_config=NS(pipeline_parallel_size=1,data_parallel_size=1,prefill_context_parallel_size=1,decode_context_parallel_size=1,use_sequence_parallel_moe=False),speculative_config=None,lora_config=None))
    hmod=NS(__name__=hm,AscendTextGatedResidual=H,_hc_decomposed_scope_active=lambda:False)
    mods={'vllm_ascend.models.qwen4_exp':NS(hc_fused=hmod)}
    reg=NS(rules={'profile':'qwen4'},source=lambda obj:{},model=NS(language_model=NS(model=d)),runner=r)
    return reg,d,r,mods,hmod


class Tests(unittest.TestCase):
    def test_generated_registry_selects_hc_not_dense_glm(self):
        from fault_injection.b3.component_registry import ComponentRegistry
        from fault_injection.b3.component_rules import REGISTRY
        from fault_injection.b3.recipes import recipe
        full='vllm_ascend.models.qwen4_exp.model.AscendQwen4ExpForConditionalGeneration'
        module,name=full.rsplit('.',1);model=type(name,(),{'__module__':module})();model.language_model=NS(model=NS())
        image=next(k for k,v in REGISTRY['images'].items() if v['profile']=='qwen4')
        decl=REGISTRY['images'][image]['model_role_wiring'][full]['decoder.mlp_output']
        self.assertEqual(decl['runtime_requirements'],['qwen_hc_moe_output'])
        self.assertEqual(decl['reviewed_internal_names'],['b3.row7.mlp_contribution_loss'])
        self.assertTrue(any(x['path'].endswith('patch_qwen4_config.py') for x in decl['source_evidence']))
        ref=next(r for r in decl['source_evidence'] if r['path']==module.replace('.','/')+'.py')
        reg=ComponentRegistry(image,model=model,runner=NS())
        with patch.object(reg,'source',return_value={'path':ref['path'],'sha256':ref['sha256']}),patch.object(protocol,'check') as check,patch.object(protocol,'targets') as targets,patch('fault_injection.b3.dense_mlp_protocol.check',side_effect=AssertionError('GLM_PROTOCOL_MUST_NOT_RUN')):
            result=reg.preflight(recipe('b3.row7.mlp_contribution_loss')[0],[('actual.mlp',object())])
            self.assertTrue(result['eligible_for_role_trial']);check.assert_called_once();targets.assert_called_once()

    def test_complete_moe_cohort_and_hc_consumers(self):
        reg,d,r,mods,_=fixture()
        with patch.dict(sys.modules,mods):
            self.assertEqual(protocol.check(reg,d,r),[l.mlp for l in d.layers])
            protocol.targets(reg,{},[(str(i),l.mlp) for i,l in enumerate(d.layers)])
            with self.assertRaisesRegex(ValueError,'TARGET_COHORT'):protocol.targets(reg,{},[('0',d.layers[0].mlp)])

    def test_unreviewed_branch_and_method_refusal(self):
        for case in ('image','eager','dtype','pp','lora','mtp','model','raw_config','count','layer_types','start','end','sp','layer_sp','moe_sp','shared','unprepared','geometry','graph','method'):
            with self.subTest(case=case):
                reg,d,r,mods,h=fixture();pc=r.vllm_config.parallel_config
                if case=='image':reg.rules['profile']='026'
                if case=='eager':r.vllm_config.model_config.enforce_eager=False
                if case=='dtype':r.vllm_config.model_config.dtype=torch.float16
                if case=='pp':pc.pipeline_parallel_size=2
                if case=='lora':r.vllm_config.lora_config=object()
                if case=='mtp':r.vllm_config.speculative_config=object()
                if case=='model':d.config.model_type='other'
                if case=='raw_config':d.config.model_type='qwen4_moe_text'
                if case=='count':d.config.num_hidden_layers=3
                if case=='layer_types':d.config.layer_types=['full_attention']*2
                if case=='start':d.start_layer=1
                if case=='end':d.end_layer=1
                if case=='sp':pc.use_sequence_parallel_moe=True
                if case=='layer_sp':d.layers[0].use_hc_sequence_parallel=True
                if case=='moe_sp':d.layers[0].mlp.is_sequence_parallel=True
                if case=='shared':d.layers[1].mlp=d.layers[0].mlp
                if case=='unprepared':d.hyper_connection_mixer._textgr_gamma=None
                if case=='geometry':d.layers[0].attn_hyper_connection.hc_count=2
                if case=='graph':h._hc_decomposed_scope_active=lambda:True
                if case=='method':d.layers[0].mlp.forward=MethodType(lambda self:None,d.layers[0].mlp)
                with patch.dict(sys.modules,mods),self.assertRaises(ValueError):protocol.check(reg,d,r)

    def test_reader_arguments_are_exact_and_source_bound(self):
        from fault_injection.b3.reviewed_component_readers import numeric_arguments
        name='vllm::qwen4_exp_ascend_hc_combine_final'
        args=dict(residual=object(),block_output=object(),injection=None,hc_count=4)
        self.assertEqual(numeric_arguments(name,args,reviewed=True),(args['residual'],args['block_output'],None))
        self.assertIsNone(numeric_arguments(name,args,reviewed=False))
        for bad in (dict(args,output=object()),dict(args,hc_count=True),dict(args,hc_count=0)):
            self.assertIsNone(numeric_arguments(name,bad,reviewed=True))

    def test_consumption_only_after_successful_actual_operator(self):
        from fault_injection.b3.runtime import Consumption
        schema=torch._C.parse_schema('vllm::qwen4_exp_ascend_hc_combine_final(Tensor residual, Tensor block_output, Tensor? injection, int hc_count) -> Tensor')
        x=torch.ones((2,4));y=torch.ones((2,1));ptr=y.untyped_storage().data_ptr()
        class Op:
            _schema=schema
            def __init__(self,fail=False):self.calls=0;self.fail=fail
            def __call__(self,*args):
                self.calls+=1
                if self.fail:raise RuntimeError('combine failed')
                return x+y
        def runtime():return NS(mode='daily',contract_store=None,measurement=False,pending={ptr:(0,y)},counts=torch.zeros((1,3),dtype=torch.int64),weight_pointers={},kv_pointers={},targets=['mlp'])
        with patch('fault_injection.b3.reviewed_component_readers.source_matches',return_value=True):
            r=runtime();op=Op();Consumption(r).__torch_dispatch__(op,(),(x,y,None,4),{})
            self.assertEqual(op.calls,1);self.assertEqual(r.counts[0,1].item(),1);self.assertFalse(r.pending)
            r=runtime();op=Op(True)
            with self.assertRaisesRegex(RuntimeError,'combine failed'):Consumption(r).__torch_dispatch__(op,(),(x,y,None,4),{})
            self.assertEqual(op.calls,1);self.assertEqual(r.counts.sum().item(),0);self.assertIn(ptr,r.pending)


if __name__=='__main__':unittest.main()
