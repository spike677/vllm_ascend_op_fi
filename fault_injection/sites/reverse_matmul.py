"""Row19: local unquantized BF16 projection, explicit four-way reverse split-K.

Uses the existing output lease/consumer protocol. It never substitutes a
quantized projection or a finite gain for the requested accumulation rule.
Registration remains closed until real deployment evidence is reviewed.
"""
import torch
from .projection39 import Projection39Site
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
