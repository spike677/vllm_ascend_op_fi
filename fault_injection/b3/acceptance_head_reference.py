"""Independent acceptance-only reverse BF16 head reduction and CPU semantics."""
import json
import torch
from .acceptance_semantics import ReferenceValue,require


def _truncate(value):
    bits=value.contiguous().view(torch.int16)
    return torch.where(torch.bitwise_and(bits,0x7f80).ne(0x7f80),torch.bitwise_and(bits,-128),bits).view(torch.bfloat16)


def _raw_cpu(value):return value.detach().contiguous().view(torch.uint8).cpu().view(value.dtype)


def head_reference(x,weight,bias=None,*,evidence=True):
    if x.ndim!=2 or weight.ndim!=2 or x.shape[1]!=weight.shape[1] or x.shape[1]<32 or x.dtype!=torch.bfloat16 or weight.dtype!=x.dtype:
        raise ValueError('B3_REFERENCE_HEAD_LAYOUT')
    source=x[-1:].detach().clone();matrix=weight.detach()
    output=torch.zeros((1,matrix.shape[0]),dtype=x.dtype,device=x.device)
    counts=0;maximum=0.;max_terms=0
    for part in range(31,-1,-1):
        lo,hi=part*x.shape[1]//32,(part+1)*x.shape[1]//32
        product=torch.mm(source[:,lo:hi],matrix[:,lo:hi].transpose(0,1))
        reduced=_truncate(product);added=torch.add(output,reduced);next_output=_truncate(added)
        if evidence:
            actual=_raw_cpu(product).double();left=_raw_cpu(source[:,lo:hi]).double()
            cpu_matrix=_raw_cpu(matrix[:,lo:hi])
            # Bound host memory; do not clone the model matrix on the NPU.
            for start in range(0,matrix.shape[0],4096):
                stop=min(start+4096,matrix.shape[0]);right=cpu_matrix[start:stop].double()
                exact=left@right.T;got=actual[:,start:stop]
                require(torch.isfinite(exact).all() and torch.isfinite(got).all(),'HEAD_FINITE')
                # BF16 products are exact FP32 operands. A k-term FP32
                # reduction has gamma_k * sum(abs(products)) forward error;
                # severe cancellation makes output-relative ULPs unsuitable.
                terms=hi-lo;u=2.**-24;require(terms*u<1,'HEAD_DOT_TERMS')
                absolute_sum=left.abs()@right.abs().T;gamma=terms*u/(1-terms*u)
                accumulator_bound=gamma*absolute_sum
                lower=(exact-accumulator_bound).to(torch.bfloat16).double()
                upper=(exact+accumulator_bound).to(torch.bfloat16).double()
                allowed=(got>=lower)&(got<=upper)
                if not bool(allowed.all()):
                    indices=torch.nonzero(~allowed)[:8]
                    detail=[dict(column=start+int(j),expected=float(exact[i,j]),actual=float(got[i,j]),lower=float(lower[i,j]),upper=float(upper[i,j])) for i,j in indices]
                    raise ValueError('B3_SEMANTIC_HEAD_DOT_FP32_ACCUMULATION:'+json.dumps(dict(part=part,k=terms,detail=detail)))
                bound=torch.maximum((lower-exact).abs(),(upper-exact).abs())
                ratio=torch.where(bound==0,torch.zeros_like(bound),(got-exact).abs()/bound)
                maximum=max(maximum,float(ratio.max()));max_terms=max(max_terms,terms);counts+=exact.numel()
            old,term,actual_sum,actual_next=map(_raw_cpu,(output,reduced,added,next_output))
            expected_sum=(old.double()+term.double()).to(torch.bfloat16)
            require(torch.equal(actual_sum.view(torch.int16),expected_sum.view(torch.int16)),'HEAD_ADD_BITS')
            require(torch.equal(_raw_cpu(reduced).view(torch.int16),_truncate(_raw_cpu(product)).view(torch.int16)),'HEAD_PARTIAL_TRUNCATE_BITS')
            require(torch.equal(actual_next.view(torch.int16),_truncate(expected_sum).view(torch.int16)),'HEAD_ACCUMULATOR_TRUNCATE_BITS')
        output=next_output
    if bias is not None:
        if evidence:
            before=_raw_cpu(output);cpu_bias=_raw_cpu(bias)
        output=torch.add(output,bias)
        if evidence:require(torch.equal(_raw_cpu(output).view(torch.int16),(before.double()+cpu_bias.double()).to(torch.bfloat16).view(torch.int16)),'HEAD_BIAS_BITS')
    if not evidence:return output
    return ReferenceValue(output,dict(schema='dcat.b3.semantic.v1',status='SEMANTIC_SCOPE_PASSED',scope='head_reverse32',reference_dtype='CPU_float64',
        dot_accumulator_unit_roundoff=2.**-24,dot_gamma='k*u/(1-k*u)',dot_final_rounding='BF16_RNE_INTERVAL',
        dot_max_terms=max_terms,dot_max_bound_ratio=maximum,addition='EXACT_BF16_BITS',mantissa='EXACT_SIGN_EXPONENT_BITS',
        parts=32,order='reverse',elements=counts,byte_gate_satisfied=False))
