"""A.quant variants at a source-verified DynamicQuant -> real QMM pair.

Uses the existing quant_call ownership/forward/join lifecycle. Quantized operands
are restored only after the actual QMM read completes on the recorded stream.
No synthetic activation is substituted for a discovered request call.
"""
from types import SimpleNamespace
import hashlib
import torch
from torch.utils._python_dispatch import _disable_current_modes
from fault_injection.engines.activation_quant import transform
from fault_injection.engines.region_lease import exact
from fault_injection.effect_summary import numeric_change
from .mla28 import fingerprint, require
from .quant_call import QuantCallSite


class ActivationQuantSite(QuantCallSite):
    def __init__(self, model, runner, *, fault, region_leases, variant, scale_multiplier=1.0):
        if variant not in ('saturation', 'rounding_trunc'):
            raise ValueError('ACTIVATION_QUANT_VARIANT_UNREVIEWED')
        self.variant, self.scale_multiplier = variant, scale_multiplier
        super().__init__(model, runner, fault=fault, region_leases=region_leases,
            options=SimpleNamespace(target_layers=(), target_count=1))

    def candidate_types(self):
        from vllm.model_executor.layers.linear import LinearBase
        return (LinearBase,)

    def qmm(self, c, q, w, ws, kwargs):
        scale = kwargs.get('pertoken_scale')
        require(c['quant'] is not None and c['quant'][0] is q and c['quant'][1] is scale,
                'ACTIVATION_QUANT_QMM_JOIN_UNPROVEN')
        require(torch.npu.current_stream() == c['stream'], 'ACTIVATION_QUANT_STREAM_CHANGED')
        require(set(kwargs) <= {'pertoken_scale', 'bias', 'output_dtype'}, 'ACTIVATION_QUANT_QMM_SCHEMA_CHANGED')
        x = c['x']
        require(x.ndim == q.ndim == 2 and x.shape == q.shape and x.shape[0] == self.actual_rows()
                and x.dtype == torch.bfloat16 and q.dtype == torch.int8 and scale.dtype == torch.float32
                and x.is_contiguous() and q.is_contiguous() and scale.is_contiguous(),
                'ACTIVATION_QUANT_LAYOUT_OR_REQUEST_PADDING_UNPROVEN')
        name = c['name'];calls = self.forward_calls[-1];calls[name] = calls.get(name, 0)+1
        event = dict(site=name, ordinal=len(self.events)+1, forward=len(self.forward_calls),
            request_ids=list(self.runner.input_batch.req_ids), eligible=True, applied=False,
            changed=0, changed_elements=0, consumed=False, restored=False, failed=False,
            input_shape=list(x.shape), variant=self.variant, scale_multiplier=self.scale_multiplier)
        self.events.append(event)
        with _disable_current_modes():
            try:
                original = {k:fingerprint(t) for k,t in dict(x=x,q=q,scale=scale,w=w,ws=ws).items()}
                event['input_sha256'] = original
                baseline = self.real_qmm(q,w,ws,**kwargs)
                if not self.fault:
                    self.region_leases.complete(c['stream'])
                    event.update(consumed=True, consumer_operator='npu::npu_quant_matmul', restored=True)
                    return baseline
                new_q,new_scale,info,dequant = transform(x,scale,variant=self.variant,scale_multiplier=self.scale_multiplier)
                require(new_q.dtype==q.dtype and new_scale.dtype==scale.dtype and new_q.shape==q.shape and new_scale.shape==scale.shape,
                        'ACTIVATION_QUANT_REPLACEMENT_LAYOUT_CHANGED')
                event.update(info)
                event['dequantized_sha256']=fingerprint(dequant)
                event['changed_elements']=int((q != new_q).sum().item())+int((scale != new_scale).sum().item())
                event['changed']=int(event['changed_elements']>0)
                tokens=[self.region_leases.acquire(t) for t in (q,scale)]
                for token,value in zip(tokens,(new_q,new_scale)):self.region_leases.write(token,value)
                event.update(applied=True,quantized_sha256=fingerprint(q),effective_scale_sha256=fingerprint(scale))
                require(exact(q,new_q) and exact(scale,new_scale),'ACTIVATION_QUANT_WRITE_READBACK_FAILED')
                # The genuine call consumes these very objects. Completion is an
                # event on the recorded stream, not the return of Python code.
                output=self.real_qmm(q,w,ws,**kwargs)
                require(torch.npu.current_stream()==c['stream'],'ACTIVATION_QUANT_STREAM_CHANGED')
                for token in tokens:self.region_leases.consumed(token)
                event.update(consumed=True,consumer_operator='npu::npu_quant_matmul',same_stream_completed=True)
                for token in reversed(tokens):self.region_leases.restore(token)
                after={k:fingerprint(t) for k,t in dict(x=x,q=q,scale=scale,w=w,ws=ws).items()}
                require(after==original,'ACTIVATION_QUANT_INPUT_OR_PARAMETER_NOT_RESTORED')
                combined=hashlib.sha256((original['q']+original['scale']).encode()).hexdigest()
                event.update(restored=True,before_sha256=combined,restored_sha256=combined,
                    paired_output=numeric_change(baseline.cpu(),output.detach().cpu()),
                    output_sha256=fingerprint(output),original_execution_verified=True,
                    output_forwarded_to_model=True)
                return output
            except BaseException:
                event['failed']=True
                raise

    def finish_forward(self):
        require(not self.active and not self.pending and self.region_leases.count()==0,
                'ACTIVATION_QUANT_FORWARD_OR_LEASE_INCOMPLETE')


def rounding_trunc(model, runner, *, fault, region_leases):
    return ActivationQuantSite(model,runner,fault=fault,region_leases=region_leases,variant='rounding_trunc')


def saturation_half_scale(model, runner, *, fault, region_leases):
    """Explicit candidate parameter: current actual per-token scale multiplied .5."""
    return ActivationQuantSite(model,runner,fault=fault,region_leases=region_leases,
        variant='saturation',scale_multiplier=.5)
