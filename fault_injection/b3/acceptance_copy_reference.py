"""Acceptance-only reference for the existing valid-mapping selection stage.

Preserve IEEE words during transfer. Execute the admitted device operation;
never normalize actual values or accept arbitrary NaN payloads as equal.
"""
import hashlib,math
import torch
from .acceptance_semantics import ReferenceValue


def mapped_reference(source, fallback, valid):
    semantics=source.semantics if isinstance(source,ReferenceValue) else None
    value=source.value if semantics is not None else source
    if value.shape!=fallback.shape or value.dtype!=fallback.dtype or valid.numel()!=1:
        raise ValueError('B3_REFERENCE_MAPPING_LAYOUT')
    private=value.detach().contiguous().reshape(-1).view(torch.uint8).to(fallback.device).clone().view(value.dtype).reshape(value.shape)
    expected=torch.where(valid,private,fallback.detach())
    return ReferenceValue(expected,semantics) if semantics is not None else expected


def generic_kv_reference(producer,recipe,*,site,call_index):
    """CPU word/value oracle from producer bytes; no production transform call."""
    if recipe.target!='kv' or recipe.mode not in ('bitflip_sign','bitflip_exponent','nan','inf','zero','random') or call_index<0:
        raise ValueError('B3_REFERENCE_KV_RECIPE')
    value=producer.detach().contiguous().reshape(-1).view(torch.uint8).cpu().clone().view(producer.dtype)
    n=value.numel()
    if not n or producer.dtype not in (torch.bfloat16,torch.float16,torch.float32):raise ValueError('B3_REFERENCE_KV_DTYPE')
    result=value.clone()
    salt=lambda name:int.from_bytes(hashlib.sha256(f'{recipe.seed}:{name}'.encode()).digest()[:8],'big')
    if recipe.mode=='zero':result.zero_()
    elif recipe.mode=='random':
        positions=torch.arange(n,dtype=torch.int64)
        integers=((positions+salt(site)%2147483647)*48271+1)%2147483647
        result=(integers.float()/2147483647*128-64).to(producer.dtype)
    else:
        seed=salt(f'{site}/call/{call_index}');step=seed%n or 1
        while math.gcd(step,n)!=1:step=(step+1)%n or 1
        count=max(1,(n*recipe.basis_points+9999)//10000) if recipe.element_count is None else min(n,recipe.element_count)
        positions=torch.tensor([((j-(seed>>32)%n)*pow(step,-1,n))%n for j in range(count)],dtype=torch.int64)
        if recipe.mode in ('nan','inf'):result[positions]=float(recipe.mode)
        else:
            integer=torch.int32 if producer.dtype==torch.float32 else torch.int16
            bit=(-(1<<31) if producer.dtype==torch.float32 else -32768) if recipe.mode=='bitflip_sign' else (1<<30 if producer.dtype==torch.float32 else 1<<14)
            words=result.view(integer);words[positions]=torch.bitwise_xor(words[positions],bit)
    return result.reshape(producer.shape)
