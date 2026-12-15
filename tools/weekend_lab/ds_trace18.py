"""Observe the V4.1 routed selector and the exact shared-expert QMM operands."""
import torch
from ds_base_trace18 import Trace as ModuleTrace,sample
from routes18 import check


def alias(x, expected):
    return (isinstance(x,torch.Tensor) and x.dtype==expected.dtype and x.device==expected.device
            and x.shape==expected.shape and x.stride()==expected.stride() and x.numel()>0
            and x.data_ptr()==expected.data_ptr())


class Trace(ModuleTrace):
    def __init__(self,runner,site,row,owner):
        if row not in (13,23):
            super().__init__(runner,site,row,owner)
            return
        self.owner,self.seen,self.example=owner,0,None
        model=runner.model
        if row==13:
            check(site.endswith('.mlp.gate'),'GATE_SITE')
            mlp=model.get_submodule(site.removesuffix('.gate'))
            check(mlp.gate is model.get_submodule(site) and mlp.hash is False and mlp.gate.tid2eid is None,
                  'NONHASH_ROUTER')
            cfg=runner.vllm_config.model_config.hf_text_config
            obj,key=mlp.experts.routed_experts,'_select_experts'
            def match(a,kw,out):
                x=kw.get('router_logits')
                if not (isinstance(x,torch.Tensor) and x.ndim==2 and x.shape[0]>0 and
                        x.shape[1]==cfg.n_routed_experts and x.dtype==torch.float32 and
                        isinstance(out,(list,tuple)) and len(out)==2):return
                if all(isinstance(t,torch.Tensor) and tuple(t.shape)==(len(x),cfg.num_experts_per_tok)
                       for t in out):
                    return dict(operator=key,site=site,scores=sample(x),selection=sample(out))
        else:
            import torch_npu
            check(site.endswith('.mlp.shared_experts.down_proj'),'SHARED_SITE')
            proj=model.get_submodule(site)
            weight,scale=proj.weight,proj.weight_scale
            check(weight.dtype==torch.int8 and weight.ndim==2 and scale.numel()==weight.shape[-1],
                  'SHARED_WEIGHT_SCALE')
            obj,key=torch_npu,'npu_quant_matmul'
            def match(a,kw,out):
                w=a[1] if len(a)>1 else kw.get('x2')
                s=a[2] if len(a)>2 else kw.get('scale')
                if alias(w,weight) and alias(s,scale) and isinstance(out,torch.Tensor) and (
                        out.dtype==torch.bfloat16 and tuple(out.shape)==(64,weight.shape[-1])):
                    return dict(operator=key,site=site,weight=sample(w),scale=sample(s),output=sample(out))
        self.obj,self.key=obj,key
        self.defined=key in vars(obj)
        self.prior=vars(obj).get(key)
        fn=getattr(obj,key)
        check(callable(fn),'SOURCE_MISSING')
        def action(*a,**kw):
            result=fn(*a,**kw)
            hit=match(a,kw,result)
            if hit is not None:
                self.seen+=1
                if self.example is None:self.example=hit
            return result
        self.pinned=action
        setattr(obj,key,action)
