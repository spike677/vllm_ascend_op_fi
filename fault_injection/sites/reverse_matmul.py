"""Row19: local unquantized BF16 projection, explicit four-way reverse split-K.

Uses the existing output lease/consumer protocol. It never substitutes a
quantized projection or a finite gain for the requested accumulation rule.
Registration remains closed until real deployment evidence is reviewed.
"""
import torch
from .projection39 import Projection39Site,ProjectionConsumerMode
from .mla28 import require,fingerprint
from fault_injection.engines.region_lease import exact
from fault_injection.engines.reverse_splitk import reverse_splitk
from fault_injection.effect_summary import numeric_change


class ReverseMatmulSite(Projection39Site):
    def classify(self,module,args,t):
        ok,reason=super().classify(module,args,t)
        if not ok:return ok,reason
        from vllm.model_executor.layers.linear import ColumnParallelLinear
        scheme=getattr(module.quant_method,'quant_method',module.quant_method)
        if type(scheme).__name__ not in ('UnquantizedLinearMethod','AscendUnquantizedLinearMethod'):
            return False,'REVERSE_SPLITK_QUANTIZED_OR_UNKNOWN_METHOD_EXCLUDED'
        if not isinstance(module,ColumnParallelLinear) or module.gather_output:
            return False,'REVERSE_SPLITK_LOCAL_COLUMN_SHARD_REQUIRED'
        w=getattr(module,'weight',None)
        if (not args or not isinstance(args[0],torch.Tensor) or args[0].ndim!=2
            or args[0].dtype!=torch.bfloat16 or t.ndim!=2 or not isinstance(w,torch.Tensor)
            or w.dtype!=torch.bfloat16 or w.shape!=(t.shape[1],args[0].shape[1])
            or args[0].shape[1]<4):return False,'REVERSE_SPLITK_OPERAND_LAYOUT_UNSUPPORTED'
        return True,None

    def replacement(self,module,args,t,event):
        x=args[0];w=module.weight
        left=x[-1:];right=w[0:1].T
        before={k:fingerprint(v.reshape(-1)) for k,v in dict(input=left,weight=right).items()}
        control=left@right
        bias=getattr(module,'bias',None) if not module.skip_bias_add else None
        if bias is not None:control=control+bias[:1]
        require(exact(control.reshape(1),t[-1,:1]),'REVERSE_SPLITK_NATIVE_FULL_RANGE_CONTROL_MISMATCH')
        value,info=reverse_splitk(left,right,splits=4)
        if bias is not None:value=value+bias[:1]
        require(torch.isfinite(value).all().item(),'REVERSE_SPLITK_NONFINITE_RECOMPUTE')
        require(before=={k:fingerprint(v.reshape(-1)) for k,v in dict(input=left,weight=right).items()},'REVERSE_SPLITK_READONLY_OPERANDS_CHANGED')
        event.update(input_sha256=before,arithmetic=info,full_range_control_exact=True,
            paired_output=numeric_change(control.detach().cpu(),value.detach().cpu()),
            changed_elements=int(not exact(control,value)),non_target_elements_untouched=True,
            selection='last_actual_token_first_local_output_column')
        return lambda region:value.reshape_as(region)

    def finish_forward(self):
        require(not self.active and not self.pending and self.region_leases.count()==0,
                'REVERSE_SPLITK_FORWARD_RECOVERY_INCOMPLETE')


def reverse_four_bf16(model,runner,*,fault,region_leases):
    return ReverseMatmulSite(model,runner,fault=fault,region_leases=region_leases)


class ReverseHeadMode(ProjectionConsumerMode):
    """Observe the actual BF16 head linear, including its downstream gather."""
    def __init__(self,site):super().__init__(site.region_leases);self.site=site

    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        kwargs=kwargs or {};site=self.site
        actual=func._schema.name==site.operator
        values={a.name:v for a,v in zip(func._schema.arguments,args)};values.update(kwargs)
        weight=values.get('weight')
        actual=actual and weight is site.head.weight
        result=super().__torch_dispatch__(func,types,args,kwargs)
        if not actual:return result
        from torch.utils._python_dispatch import _disable_current_modes
        with _disable_current_modes():
            x=values.get('input');bias=values.get('bias')
            require(site.active and isinstance(x,torch.Tensor) and x.ndim==2
                and weight.ndim==2 and x.dtype==weight.dtype==result.dtype==torch.bfloat16
                and result.ndim==2 and x.shape[1]==weight.shape[1] and x.shape[1]>=4,
                'REVERSE_HEAD_REAL_BF16_LINEAR_REQUIRED')
            calls=site.forward_calls[-1];calls[site.sites[0]]=calls.get(site.sites[0],0)+1
            event=dict(site=site.sites[0],request_ids=list(site.runner.input_batch.req_ids),
                eligible=True,applied=False,changed=0,consumed=False,restored=False,failed=False,
                selection='last_actual_token_first_local_vocabulary_column',actual_operator=func._schema.name)
            site.events.append(event)
            left=x[-1:];right=weight[:1].T
            before=dict(input=fingerprint(left.reshape(-1)),weight=fingerprint(right.reshape(-1)))
            control=left@right
            if bias is not None:control=control+bias[:1]
            require(exact(control.reshape(1),result[-1,:1]),'REVERSE_HEAD_FULL_RANGE_CONTROL_MISMATCH')
            value,info=reverse_splitk(left,right,splits=4)
            if bias is not None:value=value+bias[:1]
            require(before==dict(input=fingerprint(left.reshape(-1)),weight=fingerprint(right.reshape(-1))),
                'REVERSE_HEAD_OPERANDS_CHANGED')
            event.update(input_sha256=before,arithmetic=info,full_range_control_exact=True,
                paired_output=numeric_change(control.cpu(),value.cpu()),changed_elements=int(not exact(control,value)),
                non_target_elements_untouched=True)
            self.watch(result[-1,:1],event,inject=site.fault,replacement=lambda t:value.reshape_as(t))
        return result


class ReverseHeadSite:
    """Separate real LM-head route; quantized body projections remain excluded."""
    operator='aten::linear'
    def __init__(self,model,runner,*,fault,region_leases):
        self.model,self.runner,self.fault,self.region_leases=model,runner,fault,region_leases
        self.events=[];self.forward_calls=[];self.sites=[];self.uncovered=[];self.hooks=[];self.active=False
        self.mode=ReverseHeadMode(self)

    @property
    def pending(self):return len(self.mode.pending)

    def candidate(self,module):
        from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
        scheme=getattr(module,'quant_method',None)
        return isinstance(module,ParallelLMHead) and type(scheme).__name__ in ('UnquantizedEmbeddingMethod','AscendUnquantizedEmbeddingMethod')

    def install(self):
        heads=[(n,m) for n,m in self.model.named_modules() if self.candidate(m)]
        require(len(heads)==1,'REVERSE_HEAD_UNIQUE_UNQUANTIZED_TARGET_REQUIRED')
        name,self.head=heads[0];self.sites=[name]
        require(self.head.weight.dtype==torch.bfloat16,'REVERSE_HEAD_BF16_WEIGHT_REQUIRED')
        def enter(*unused):
            require(not self.active and not self.pending,'REVERSE_HEAD_OVERLAPPING_FORWARD')
            self.forward_calls.append({});self.active=True;self.mode.__enter__()
        self.hooks.append(self.model.register_forward_pre_hook(enter))
        return self.sites

    def finish_forward(self):
        require(self.active and self.forward_calls[-1].get(self.sites[0])==1
            and not self.pending and self.region_leases.count()==0,'REVERSE_HEAD_CONSUMER_UNPROVEN')
        self.mode.__exit__(None,None,None);self.active=False

    def close(self):
        require(not self.pending and self.region_leases.count()==0,'REVERSE_HEAD_RESTORE_PENDING')
        if self.active:self.finish_forward()
        for h in self.hooks:h.remove()
        self.hooks.clear()
