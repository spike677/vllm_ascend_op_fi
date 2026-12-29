"""Order-only BF16 reduction on shared partial products of one real projection.

Temporary tensors only. A change from the framework's original GEMM can include
a tiling effect. Only comparisons among reductions of the *same* partial
products isolate order. The original GEMM's internal order remains unknown.
"""
import torch

from .quant_squeeze_v2 import require


def orders(partials):
    """Return left fold, reversed fold and adjacent binary tree at one dtype."""
    require(isinstance(partials,torch.Tensor) and partials.ndim==3,'REDUCTION_PARTIALS')
    n=partials.shape[0]
    require(n>=2 and n&(n-1)==0 and
            partials.dtype==torch.bfloat16 and partials.numel()>0,'REDUCTION_PARTIALS')
    forward=partials[0]
    reverse=partials[-1]
    for i in range(1,n):
        forward=torch.add(forward,partials[i])
        reverse=torch.add(reverse,partials[n-1-i])
    tree=partials
    while len(tree)>1:
        tree=torch.add(tree[0::2],tree[1::2])
    return forward,reverse,tree[0]


def reduce_vocab(x, weight, *, groups):
    """Recompute an unbiased, dense local head. Caller supplies valid rows only."""
    require(x.ndim==weight.ndim==2 and x.shape[1]==weight.shape[1] and
            x.dtype==weight.dtype==torch.bfloat16 and x.device==weight.device and
            x.numel()>0 and weight.numel()>0 and weight.is_contiguous(),'REDUCTION_HEAD_LAYOUT')
    m,k=x.shape
    require(type(groups) is int and 2<=groups<=64 and groups&(groups-1)==0 and
            k%groups==0 and k//groups>=16,'REDUCTION_K_PARTITION')
    # Keep the transposed weight tile below 64 MiB. Limit the per-tile
    # partial-product buffer separately. Never clone the backing allocation.
    chunk=k//groups
    tile=(64<<20)//(2*max(k,m*groups))
    tile=tile//128*128
    require(tile>=128,'REDUCTION_TILING_BUDGET')
    left=x.reshape(m,groups,chunk).transpose(0,1).contiguous()
    outputs=[[] for _ in range(3)]
    for part in weight.split(tile,dim=0):
        right=part.view(-1,groups,chunk).permute(1,2,0).contiguous()
        partials=torch.bmm(left,right)
        for parts,value in zip(outputs,orders(partials)):
            parts.append(value)
    return tuple(torch.cat(items,dim=1) for items in outputs)
