"""Explicit BF16 local split-K order proxy; never a quantized-matmul surrogate."""
import torch


def reverse_splitk(left,right,*,splits=4):
    if (left.ndim!=2 or right.ndim!=2 or left.dtype!=torch.bfloat16
        or right.dtype!=torch.bfloat16 or left.device!=right.device
        or left.shape[1]!=right.shape[0] or left.numel()==0 or right.numel()==0):
        raise ValueError('REVERSE_SPLITK_BF16_MATRIX_OPERANDS_REQUIRED')
    if type(splits) is not int or not 2<=splits<=left.shape[1]:
        raise ValueError('REVERSE_SPLITK_PARTITION_REQUIRED')
    if not torch.isfinite(left).all().item() or not torch.isfinite(right).all().item():
        raise ValueError('REVERSE_SPLITK_FINITE_OPERANDS_REQUIRED')
    bounds=[(i*left.shape[1]//splits,(i+1)*left.shape[1]//splits) for i in range(splits)]
    total=None
    # Each real BF16 matmul uses the backend's own multiplication/accumulation.
    # Its BF16 partial result is then reduced in explicitly reversed K order.
    for start,stop in reversed(bounds):
        part=left[:,start:stop]@right[start:stop]
        total=part if total is None else total+part
    return total,dict(splits=splits,k=left.shape[1],bounds=[list(x) for x in bounds],
        reduction_order=list(reversed(range(splits))),partial_dtype='torch.bfloat16',
        reduction_dtype='torch.bfloat16',same_k_set=True,
        semantics='BLUE_EXPLICIT_REVERSE_SPLITK_NOT_HISTORICAL_KERNEL_REPLAY')
