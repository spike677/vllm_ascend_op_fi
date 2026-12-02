"""Full encoding-space arithmetic check on the current real Worker's NPU."""
import hashlib
import torch
from fault_injection.engines.mantissa3 import act_fn_output_mantissa3_round, reference_cpu


def arithmetic_proof(rank):
    original=torch.arange(-32768,32768,dtype=torch.int32).to(torch.int16)
    cpu=original.view(torch.bfloat16).reshape(256,256)
    expected=reference_cpu(cpu).view(torch.int16)
    source=cpu.to('npu')
    actual=act_fn_output_mantissa3_round(source).cpu().view(torch.int16)
    if not torch.equal(actual,expected):raise ValueError('MANTISSA3_NPU_REFERENCE_BITWISE_MISMATCH')
    if not torch.equal(source.cpu().view(torch.int16).flatten(),original):raise ValueError('MANTISSA3_INPUT_MUTATED')
    digest=lambda value:hashlib.sha256(value.contiguous().numpy().tobytes()).hexdigest()
    return dict(rank=rank,device=str(source.device),encodings=65536,k=3,rounding='nearest_even',
        cpu_reference_sha256=digest(expected),npu_result_sha256=digest(actual),input_unchanged=True,bitwise_equal=True)
