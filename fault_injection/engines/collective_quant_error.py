"""Row38's per-tensor INT8 communication-input error, without transport changes."""
import torch

def round_trip(source, step, dtype):
    """Use one FP32 per-tensor step, including when the caller streams tiles."""
    q = torch.round(source / step).clamp(-128, 127)
    return (q * step).to(dtype=dtype)


def quantize_dequantize(value, *, quant_bits=8):
    if quant_bits != 8:
        raise ValueError('ROW38_ONLY_INT8_SUPPORTED')
    if not isinstance(value, torch.Tensor) or value.dtype not in (torch.float32, torch.float16, torch.bfloat16) or not value.numel():
        raise ValueError('ROW38_REAL_FLOAT_INPUT_REQUIRED')
    source = value.detach().float()
    if not bool(torch.isfinite(source).all().item()):
        raise ValueError('ROW38_NONFINITE_INPUT')
    maximum = source.abs().amax()
    step = maximum / 127
    if maximum.item() == 0:
        return value.detach().clone(), dict(quant_bits=8, granularity='per_tensor', step=0.0, changed_elements=0, max_abs_error=0.0)
    transformed = round_trip(source, step, value.dtype)
    delta = (source - transformed.float()).abs()
    return transformed, dict(quant_bits=8, granularity='per_tensor', step=float(step.item()),
        changed_elements=int((value != transformed).sum().item()), max_abs_error=float(delta.amax().item()),
        mse=float(delta.square().mean().item()), input_preserved=True)

def paired_output_error(reference, injected):
    if reference.shape != injected.shape or reference.dtype != injected.dtype or reference.device != injected.device:
        raise ValueError('ROW38_REFERENCE_PAIR_LAYOUT_MISMATCH')
    a, b = reference.detach().float(), injected.detach().float()
    if not bool(torch.isfinite(a).all().item() and torch.isfinite(b).all().item()):
        raise ValueError('ROW38_REFERENCE_PAIR_NONFINITE')
    delta = (a-b).abs();denominator = float(a.abs().amax().item());maximum = float(delta.amax().item())
    return dict(changed_elements=int((a!=b).sum().item()), max_abs_error=maximum,
        relative_max_error=maximum/denominator if denominator else (0.0 if maximum==0 else None),
        relative_denominator='max(abs(reference_output))', reference_absmax=denominator,
        mse=float(delta.square().mean().item()))

def compare_logprob_positions(normal, fault):
    """Token-ID keyed API values; never infer no effect from unchanged argmax."""
    if len(normal)!=len(fault) or not normal:
        raise ValueError('ROW38_GENERATION_POSITION_MISMATCH')
    result=[]
    for index,(left,right) in enumerate(zip(normal,fault)):
        shared=set(left)&set(right)
        changes={str(k):float(right[k])-float(left[k]) for k in sorted(shared,key=str) if float(right[k])!=float(left[k])}
        result.append(dict(position=index+1, probability_values_changed=bool(changes),
            logprob_deltas=changes, only_normal=sorted(set(left)-shared,key=str),only_fault=sorted(set(right)-shared,key=str)))
    return result
