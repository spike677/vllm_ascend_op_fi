"""Dense MLP output-row loss, a documented phenomenon proxy.

The selected row is the last actual row in the live MLP return. This does not
claim MoE overflow or a historical unrecorded row-selection algorithm.
"""
import torch
from torch.utils._python_dispatch import _disable_current_modes
from .module_input import BaseSite, InputReadMode, changed
from .mla28 import require, fingerprint
from fault_injection.effect_summary import numeric_change


class MlpOutputRowsSite(BaseSite):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.mode=InputReadMode(self)

    def candidate(self,module):
        # Structural discovery is followed by actual return and consumer proof.
        return all(isinstance(getattr(module,k,None),torch.nn.Module)
                   for k in ('gate_up_proj','act_fn','down_proj'))

    def install(self):
        self.hooks.append(self.model.register_forward_pre_hook(self.enter))
        visual=getattr(self.model,'visual',None)
        excluded={id(m) for m in visual.modules()} if visual is not None else set()
        for name,module in self.model.named_modules():
            if id(module) in excluded or not self.candidate(module):continue
            self.sites.append(name)
            def output(mod,args,value,_name=name):
                require(self.active and isinstance(value,torch.Tensor) and value.ndim==2
                    and value.dtype==torch.bfloat16 and value.is_contiguous() and value.shape[0]>0,
                    'MLP_REAL_DENSE_BF16_RETURN_REQUIRED')
                with _disable_current_modes():
                    event=self.event(_name,value);region=value[-1]
                    event.update(target='last_actual_mlp_output_row',native_return_identity=True,
                        module_type=type(mod).__module__+'.'+type(mod).__qualname__,
                        producer_output_sha256=fingerprint(value),non_target_sha256=fingerprint(value[:-1]))
                    def replacement(t):
                        result=torch.zeros_like(t)
                        event.update(changed_elements=changed(t,result),
                            paired_output=numeric_change(t.cpu(),result.cpu()))
                        return result
                    self.mode.watch(region,event,inject=self.fault,replacement=replacement)
                    require(fingerprint(value[:-1])==event['non_target_sha256'],'MLP_NON_TARGET_ROWS_CHANGED')
                    event['non_target_rows_unchanged']=True
            self.hooks.append(module.register_forward_hook(output))
        require(self.sites,'MLP_OUTPUT_NO_NATURAL_DENSE_CANDIDATE')
        return self.sites

    def finish_forward(self):
        super().finish_forward()
        require(all(e.get('consumer_operator') in ('aten::add','npu::npu_add_rms_norm')
                    for e in self.events),'MLP_RESIDUAL_CONSUMER_UNPROVEN')


def last_row_zero(model,runner,*,fault,region_leases):
    return MlpOutputRowsSite(model,runner,fault=fault,region_leases=region_leases)
