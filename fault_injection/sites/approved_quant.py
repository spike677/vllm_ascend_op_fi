"""Actual SwiGLU/DynamicQuant/QMM sites for the three fixed named variants.

Only private operands are rewritten. The original activation, Q, scales and
weights remain unchanged. Every hit reuses the existing same-stream leases.
"""
from types import SimpleNamespace
import torch
from torch.utils._python_dispatch import _disable_current_modes
from fault_injection.engines import approved_quant_variants as math
from fault_injection.engines.region_lease import exact
from fault_injection.effect_summary import numeric_change
from .mla28 import fingerprint, require
from .quant_call import QuantCallSite

ACTIVATION_VARIANTS = ('act_fn_output_fp16_round', 'act_fn_output_mantissa3_round')
VARIANTS = (*ACTIVATION_VARIANTS, 'qmm_pertoken_scale_gain', 'faulty_requant_half')


class ApprovedQuantSite(QuantCallSite):
    def __init__(self, model, runner, *, fault, region_leases, variant):
        require(variant in VARIANTS, 'APPROVED_QUANT_VARIANT_REQUIRED')
        self.variant = variant
        self.inputs = {}
        self.activation_sites = []
        super().__init__(model, runner, fault=fault, region_leases=region_leases,
                         options=SimpleNamespace(target_layers=(), target_count=1))

    def candidate_types(self):
        from vllm.model_executor.layers.linear import LinearBase
        return (LinearBase,)

    def leased_input(self, name, x):
        require(x.dtype == torch.bfloat16 and x.ndim == 2 and x.is_contiguous(),
                'APPROVED_QUANT_BF16_TOKEN_MATRIX_REQUIRED')
        with _disable_current_modes():
            value = getattr(math, self.variant)(x) if self.fault else x
            arithmetic = None
            if self.fault:
                if self.variant == 'act_fn_output_mantissa3_round':
                    from fault_injection.engines.mantissa3 import reference_cpu
                    reference = reference_cpu(x.detach().cpu())
                else:
                    reference=getattr(math,self.variant)(x.detach().cpu())
                if self.variant == 'faulty_requant_half':
                    # The approved definition is round-to-nearest-even with the
                    # CPU Torch reference. Device division can cross half ties;
                    # do not loosen the elementwise requirement or change gain.
                    device_value=value.detach().cpu()
                    changed=(device_value != reference).flatten()
                    indices=changed.nonzero().flatten()[:8]
                    cpu_x=x.detach().cpu();cpu_y=cpu_x.float()*.5
                    cpu_scale=(cpu_y.abs().amax(-1,keepdim=True)/127).clamp_min(1e-12)
                    npu_y=x.float()*.5
                    npu_scale=(npu_y.abs().amax(-1,keepdim=True)/127).clamp_min(1e-12)
                    npu_ratio=(npu_y/npu_scale).detach().cpu()
                    cpu_ratio=cpu_y/cpu_scale
                    arithmetic=dict(execution='torch_cpu_reference_to_original_device',
                        npu_candidate_changed_elements=int(changed.sum().item()),
                        npu_candidate_comparison_only=True,samples=[])
                    for i in indices.tolist():
                        row=i//x.shape[-1]
                        arithmetic['samples'].append(dict(index=i,input=float(cpu_x.flatten()[i]),
                            cpu_scale=float(cpu_scale[row,0]),npu_scale=float(npu_scale[row,0].item()),
                            cpu_ratio=float(cpu_ratio.flatten()[i]),npu_ratio=float(npu_ratio.flatten()[i]),
                            cpu_result=float(reference.flatten()[i]),npu_result=float(device_value.flatten()[i])))
                    value=reference.to(device=x.device,dtype=x.dtype)
                require(exact(value.detach().cpu(),reference),'APPROVED_QUANT_CPU_REFERENCE_MISMATCH')
            private = x.clone() if self.fault else x
            token = self.region_leases.acquire(private) if self.fault else None
            if token is not None:
                self.region_leases.write(token, value)
                require(exact(private, value), 'APPROVED_QUANT_INPUT_READBACK_FAILED')
            self.inputs[id(private)] = dict(original=x, private=private, token=token,
                site=name, before=fingerprint(x), changed_elements=int((x != value).sum().item()),
                arithmetic=arithmetic)
            return private

    def prepare_input(self, name, module, x):
        if self.variant == 'faulty_requant_half':
            return self.leased_input(name, x)
        return x

    def install(self):
        super().install()
        if self.variant in ACTIVATION_VARIANTS:
            from vllm.model_executor.layers.activation import SiluAndMul
            for name, module in self.model.named_modules():
                if name.endswith('.mlp.act_fn') and isinstance(module, SiluAndMul):
                    self.activation_sites.append(name)
                    def output(mod, args, value, _name=name):
                        require(self.active, 'SWIGLU_OUTSIDE_ACTUAL_MODEL_FORWARD')
                        return self.leased_input(_name, value)
                    self.hooks.append(module.register_forward_hook(output))
            require(self.activation_sites, 'SWIGLU_OUTPUT_SITE_NOT_FOUND')
            self.sites=list(self.activation_sites)
        return self.sites

    def qmm(self, c, q, w, ws, kwargs):
        scale = kwargs.get('pertoken_scale')
        require(c['quant'] is not None and c['quant'][0] is q and c['quant'][1] is scale,
                'APPROVED_QUANT_QMM_JOIN_UNPROVEN')
        require(torch.npu.current_stream() == c['stream'], 'APPROVED_QUANT_STREAM_CHANGED')
        joined = self.inputs.get(id(c['x']))
        if self.variant in ACTIVATION_VARIANTS and joined is None:
            return self.real_qmm(q, w, ws, **kwargs)
        require(set(kwargs) <= {'pertoken_scale', 'bias', 'output_dtype'}, 'APPROVED_QUANT_QMM_SCHEMA_CHANGED')
        x = c['x']
        require(x.shape == q.shape and x.shape[0] == self.actual_rows()
                and q.dtype == torch.int8 and scale.dtype == torch.float32
                and scale.shape == (q.shape[0],), 'APPROVED_QUANT_ACTUAL_ROWS_UNPROVEN')
        if self.variant != 'qmm_pertoken_scale_gain':
            require(joined is not None and joined['private'] is x, 'APPROVED_QUANT_INPUT_CONSUMER_UNPROVEN')
        calls = self.forward_calls[-1]
        observed_site=joined['site'] if joined else c['name']
        calls[observed_site] = calls.get(observed_site, 0) + 1
        event = dict(site=joined['site'] if joined else c['name'], projection=c['name'],
            ordinal=len(self.events)+1, forward=len(self.forward_calls), variant=self.variant,
            request_ids=list(self.runner.input_batch.req_ids), input_shape=list(x.shape),
            eligible=True, applied=False, changed=0, changed_elements=0,
            consumed=False, restored=False, failed=False)
        self.events.append(event)
        with _disable_current_modes():
            try:
                original = {k:fingerprint(t) for k,t in dict(q=q,scale=scale,w=w,ws=ws).items()}
                tokens = []
                if self.variant == 'qmm_pertoken_scale_gain':
                    baseline = self.real_qmm(q,w,ws,**kwargs)
                    private = scale.clone()
                    if self.fault:
                        token = self.region_leases.acquire(private);tokens.append(token)
                        value = math.qmm_pertoken_scale_gain(scale)
                        require(exact(value.detach().cpu(),math.qmm_pertoken_scale_gain(scale.detach().cpu())),
                                'APPROVED_QUANT_CPU_REFERENCE_MISMATCH')
                        self.region_leases.write(token,value)
                        require(exact(private,value),'APPROVED_QUANT_SCALE_READBACK_FAILED')
                        event['changed_elements'] = int((scale != private).sum().item())
                    output = self.real_qmm(q,w,ws,**dict(kwargs,pertoken_scale=private)) if self.fault else baseline
                    event.update(q_unchanged=True, scale_argument='pertoken_scale', fixed_gain=2.0,
                        private_scale_sha256=fingerprint(private))
                    before = fingerprint(scale)
                else:
                    if joined['token'] is not None:tokens.append(joined['token'])
                    require(fingerprint(joined['original']) == joined['before'], 'APPROVED_QUANT_ORIGINAL_INPUT_CHANGED')
                    # Control uses the same original activation, actual quantizer,
                    # weights, scale, bias and genuine QMM invocation.
                    cq, cs = self.real_quant(joined['original'])
                    event['dynamic_quant_changed_elements']=int((cq != q).sum().item())
                    event['dynamic_scale_changed_elements']=int((cs != scale).sum().item())
                    baseline = self.real_qmm(cq,w,ws,**dict(kwargs,pertoken_scale=cs))
                    output = self.real_qmm(q,w,ws,**kwargs)
                    event['changed_elements'] = joined['changed_elements']
                    event.update(dynamic_quant_consumed=True, quantizer='npu::npu_dynamic_quant',
                        modified_input_sha256=fingerprint(x), original_input_sha256=joined['before'])
                    if joined.get('arithmetic') is not None:event['arithmetic']=joined['arithmetic']
                    before = joined['before']
                for token in tokens:self.region_leases.consumed(token)
                self.region_leases.complete(c['stream'])
                require(torch.npu.current_stream() == c['stream'], 'APPROVED_QUANT_STREAM_CHANGED')
                for token in reversed(tokens):self.region_leases.restore(token)
                require(original == {k:fingerprint(t) for k,t in dict(q=q,scale=scale,w=w,ws=ws).items()},
                        'APPROVED_QUANT_ORIGINAL_OPERANDS_CHANGED')
                if joined:
                    require(fingerprint(joined['original']) == joined['before'] and fingerprint(x) == joined['before'],
                            'APPROVED_QUANT_PRIVATE_BYTES_NOT_RESTORED')
                    del self.inputs[id(x)]
                event.update(applied=self.fault, changed=int(self.fault and event['changed_elements']>0),
                    consumed=True, restored=True, consumer_operator='npu::npu_quant_matmul',
                    same_stream_completed=True, before_sha256=before, restored_sha256=before,
                    original_operands_unchanged=True, output_forwarded_to_model=True,
                    reference_cpu_exact=self.fault,
                    paired_output=numeric_change(baseline.detach().cpu(),output.detach().cpu()))
                return output
            except BaseException:
                event['failed'] = True
                raise

    def finish_forward(self):
        require(not self.active and not self.pending and not self.inputs and self.region_leases.count()==0,
                'APPROVED_QUANT_CONSUMER_OR_RECOVERY_INCOMPLETE')

    def close(self):
        require(not self.inputs, 'APPROVED_QUANT_INPUT_NOT_CONSUMED')
        return super().close()
