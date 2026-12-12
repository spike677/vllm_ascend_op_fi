"""CPU reproduction for the missing selector trace, including tuple returns."""
import sys,types,unittest
from unittest.mock import patch
import torch
stub=types.ModuleType('extension')
stub.B3Extension=object
with patch.dict(sys.modules,{'demoncat.runtime.vllm_ascend.worker_extension.b3_extension':stub}):
    from blue_worker import Trial
class Method:
    def apply(self,*,layer,x,topk_ids,topk_weights):
        return types.SimpleNamespace(routed_out=x*topk_weights)
class Expert:
    layer_name='layers.0.experts'
    def __init__(self):self.quant_method=Method()
    def _select_experts(self,router_logits):return torch.topk(router_logits,2)
    def forward_impl(self,scores):
        w,i=self._select_experts(router_logits=scores)
        return self.quant_method.apply(layer=self,x=w,topk_ids=i,topk_weights=w).routed_out,None
class TestGate(unittest.TestCase):
    def test_two_producers_from_pinned_source(self):
        import ast
        from prepare import ROOT
        src=ROOT.parents[1]/'.codex-tmp/p3-static-src-20261210/qwen4/vllm_ascend/ops/fused_moe/fused_moe.py'
        tree=ast.parse(src.read_bytes())
        cls,=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='AscendMoERunner']
        env={'F':torch.nn.functional,'torch':torch}
        names=['_compute_router_logits','_apply_router_linear','_prepare_router_input']
        tree.body=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in names]
        exec(compile(tree,str(src),'exec'),env)
        for fp32 in [True,False]:
            activation=torch.tensor([[.6,.2,.8,1.]],dtype=torch.bfloat16)
            gate=types.SimpleNamespace(weight_fp32=torch.eye(4)) if fp32 else lambda a:(a.clone(),None)
            for k in names[:2]:
                trial=Trial(None,'router');trial.req='example';trial.step=1
                obj=types.SimpleNamespace(routed_experts=Expert(),gate=gate)
                for f in ('_select_experts','forward_impl'):trial.pin(Expert,f,trial.observe_expert)
                try:
                    tensors=[activation,activation] if k==names[0] else [env['_prepare_router_input'](obj,activation,activation)]
                    scores=trial.gate(env[k],obj,*tensors)
                    obj.routed_experts.forward_impl(scores)
                    prod,select,disp,ret=trial.events
                    self.assertEqual(prod['producer'],k)
                    self.assertEqual(prod['after'],select['scores'])
                    self.assertEqual(disp['indices'],select['indices'])
                    self.assertEqual(ret['output'],disp['routed'])
                finally:trial.remove()
    def test_binding(self):
        trial=Trial(None,'router');trial.req='one';trial.step=1
        obj=types.SimpleNamespace(routed_experts=Expert())
        for k in ('_select_experts','forward_impl'):trial.pin(Expert,k,trial.observe_expert)
        try:
            scores=trial.gate(lambda x:torch.tensor([[.1,.2,.8,1.]]),obj)
            obj.routed_experts.forward_impl(scores)
            gate,topk,disp,res=trial.events
            self.assertEqual(gate['after'],topk['scores'])
            self.assertNotEqual(gate['before']['sha'],gate['after']['sha'])
            self.assertEqual(topk['indices'],disp['indices'])
            self.assertEqual(res['output'],disp['routed'])
        finally:trial.remove()
        self.assertNotIn('apply',vars(obj.routed_experts.quant_method))
if __name__=='__main__':unittest.main()
