"""Full contraction references for projection adapters.

These functions have no role in selecting a layer or inferring the kernel that
ran. Callers supply validated operands. An FP32 bound is not hardware evidence.
"""
from dataclasses import dataclass

import torch

from .quant_squeeze_v2 import require

FP32_MAX = ((1 << 24) - 1) << 104
BLOCKS = {'block256': 256, 'block512': 512, 'block1024': 1024}
PATTERNS = ('half', *BLOCKS, 'alternating')


def cast_boundary(product, bias, *, dtype, rowwise=False):
    """Narrow the sum, then compare against narrowing immediately before bias.

    The wide partial must be available independently. Subtracting a bias from
    an already narrowed result cannot reconstruct it. No narrow accumulation.
    """
    require(isinstance(product, torch.Tensor) and isinstance(bias, torch.Tensor)
            and product.ndim == 2 and product.numel() > 0 and type(rowwise) is bool
            and bias.shape == (product.shape if rowwise else product.shape[1:])
            and product.dtype in (torch.float32, torch.float64)
            and bias.device == product.device and dtype in (torch.bfloat16, torch.float16)
            and bias.dtype in (product.dtype, dtype), 'CAST_BOUNDARY_OPERANDS')
    require(bool(torch.isfinite(product).all()) and bool(torch.isfinite(bias).all()),
            'CAST_BOUNDARY_NONFINITE')
    b = bias.to(product.dtype)
    narrow = product.to(dtype)
    late = (product + b).to(dtype)
    early = (narrow.to(product.dtype) + b).to(dtype)
    require(all(bool(torch.isfinite(t).all()) for t in (narrow, late, early)),
            'CAST_BOUNDARY_RANGE')
    return late, early


def fused_cast(native, left, right, *, bias=None):
    """The trailing K slice supplies the actual addend for a bias-free GEMM.

    Use the same wide partials twice. Cancellation can span many output ULPs.
    Only transplant adjacent encodings where the late cast reproduces the
    original producer bit for bit. Never approximate an unavailable partial.
    """
    require(left.ndim==right.ndim==2 and left.dtype==right.dtype==torch.float32
            and left.shape[1]==right.shape[0]>=(2 if bias is None else 1) and native.dtype==torch.bfloat16
            and native.shape==(len(left),right.shape[1]) and
            native.device==left.device==right.device,'CAST_GEOMETRY')
    if bias is not None:
        product=torch.mm(left,right.contiguous())
        late,early=cast_boundary(product,bias.float(),dtype=native.dtype,rowwise=bias.ndim==2)
    else:
        split=left.shape[1]//2
        a=torch.mm(left[:,:split].contiguous(),right[:split].contiguous())
        b=torch.mm(left[:,split:].contiguous(),right[split:].contiguous())
        late,early=cast_boundary(a,b,dtype=native.dtype,rowwise=True)
    start=late.contiguous().view(torch.int16).int()
    end=early.contiguous().view(torch.int16).int()
    anchor=start==native.contiguous().view(torch.int16).int()
    use=anchor & ((start-end).abs()==1) & ((start<0)==(end<0))
    result=torch.where(use,early,native)
    return result,int(anchor.sum().item())


@dataclass(frozen=True)
class Cancellation:
    k: int
    exponent: int
    pattern: str
    peak_terms: int

    @property
    def reference_overflow(self):
        return self.peak_terms * (1 << (2*self.exponent)) > FP32_MAX


def cancellation(k, *, pattern, exponent=None):
    """Generalized fault39 amplitude. Controls keep this same amplitude."""
    require(type(k) is int and k > 0 and k % 2 == 0 and pattern in PATTERNS,
            'RANGE_GEOMETRY')
    half = k // 2
    if exponent is None:
        exponent = next((e for e in range(64) if half * (1 << (2*e)) > FP32_MAX), None)
    require(type(exponent) is int and 0 <= exponent <= 63, 'RANGE_EXPONENT')
    block = BLOCKS.get(pattern, 1 if pattern == 'alternating' else half)
    return Cancellation(k, exponent, pattern, min(half, block))


def directions(plan):
    """Signs along logical K. Block controls negate the complete first half."""
    require(plan == cancellation(plan.k, pattern=plan.pattern, exponent=plan.exponent), 'RANGE_PLAN')
    if plan.pattern == 'alternating':
        return (1, -1) * (plan.k // 2)
    block = BLOCKS.get(plan.pattern, plan.k // 2)
    first = tuple(1 if i // block % 2 == 0 else -1 for i in range(plan.k // 2))
    return first + tuple(-x for x in first)


def cancellation_vectors(plan, *, device):
    """Two finite BF16 inputs with zero exact dot product over the entire K."""
    require(isinstance(plan, Cancellation), 'RANGE_PLAN')
    signs = directions(plan)
    a = 1 << plan.exponent
    x = torch.full((plan.k,), float(a), dtype=torch.bfloat16, device=device)
    w = torch.tensor(signs, dtype=torch.bfloat16, device=device) * float(a)
    return x, w
