"""Dense MLP output-row loss, a documented phenomenon proxy.

The selected row is the last actual row in the live MLP return. This does not
claim MoE overflow or a historical unrecorded row-selection algorithm.
"""
import torch
from torch.utils._python_dispatch import _disable_current_modes
from .module_input import BaseSite, InputReadMode, changed
from .mla28 import require, fingerprint
from fault_injection.effect_summary import numeric_change


class MlpReadMode(InputReadMode):
    metadata_operator='vllm::maybe_chunk_residual'

    def audit_metadata_source(self):
        import hashlib,inspect
        from pathlib import Path
        from vllm_ascend.ops import register_custom_ops
        require(hashlib.sha256(Path(inspect.getsourcefile(register_custom_ops)).read_bytes()).hexdigest()==
            'ab93899f54889999cd767b0db01334ad46f20e29fca0d96ce0fee31538fe2a52','MLP_METADATA_SOURCE_CHANGED')

    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        if self.pending and func._schema.name==self.metadata_operator:
            # This pinned helper reads x.size(0), not x values. Never consume
            # or restore the pending MLP output at this apparent Tensor input.
            self.audit_metadata_source()
            values={a.name:v for a,v in zip(func._schema.arguments,args)};values.update(kwargs or {})
            x,residual=values['x'],values['residual']
            require(x.shape==residual.shape and all(
                p['region'].untyped_storage()._cdata==x.untyped_storage()._cdata
                and p['region'].untyped_storage()._cdata!=residual.untyped_storage()._cdata for p in self.pending),
                'MLP_METADATA_REGION_OR_SHARD_CHANGED')
            result=func(*args,**(kwargs or {}))
            require(result is residual,'MLP_METADATA_RETURN_CHANGED')
            for p in self.pending:p['event']['metadata_only_call_not_consumed']=True
            return result
        return super().__torch_dispatch__(func,types,args,kwargs)


class MlpOutputRowsSite(BaseSite):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.mode=MlpReadMode(self)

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
        require(all(e.get('consumer_operator') in ('aten::add','npu::npu_add_rms_norm','_C_ascend::npu_add_rms_norm_bias')
                    for e in self.events),'MLP_RESIDUAL_CONSUMER_UNPROVEN')


def last_row_zero(model,runner,*,fault,region_leases):
    return MlpOutputRowsSite(model,runner,fault=fault,region_leases=region_leases)
