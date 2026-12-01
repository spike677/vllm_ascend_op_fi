"""Written-spec W.quant/W.perturb arithmetic. Authority/lifetime stays in v2.

These functions neither choose tensors nor write memory. A census-backed v2
provider must include every live derived copy in its exclusive region budget.
"""
import torch

BACKUP_LIMIT_BYTES=256*1024*1024


def transform(value,variant):
    if not isinstance(value,torch.Tensor) or value.numel()==0 or not value.is_contiguous():
        raise ValueError('PERSISTENT_PARAMETER_DENSE_NONEMPTY_REQUIRED')
    if value.dtype!=torch.int8 and not value.is_floating_point():
        raise ValueError('PERSISTENT_PARAMETER_DTYPE_UNSUPPORTED')
    if value.is_floating_point() and not torch.isfinite(value).all().item():
        raise ValueError('PERSISTENT_PARAMETER_BASELINE_NONFINITE')
    if variant=='weight_faulty_requant':
        return (value.to(torch.int16)+1).clamp(-128,127).to(torch.int8) if value.dtype==torch.int8 else value+1
    if variant=='weight_param_perturb':
        return torch.bitwise_xor(value,1) if value.dtype==torch.int8 else value*1.0009765625
    if variant=='parameter_perturb':
        return torch.bitwise_xor(value,1) if value.dtype==torch.int8 else value+.001
    raise ValueError('PERSISTENT_PARAMETER_VARIANT_UNKNOWN')


def lm_head_rows(weight,*,vocab_start,vocab_end,token_rows=(10,11,12),tied=False):
    """Return local indices only after proving all selected tokens share a rank.

    Empty means this rank does not own the target rows, not a fabricated write.
    Cross-rank ownership is refused locally before any mutation.
    """
    if tied:raise ValueError('LM_HEAD_TIED_EMBEDDING_UNSUPPORTED')
    if weight.ndim!=2 or weight.dtype!=torch.bfloat16 or not weight.is_contiguous():
        raise ValueError('LM_HEAD_BF16_DENSE_2D_REQUIRED')
    if (type(vocab_start) is not int or type(vocab_end) is not int or vocab_start<0
        or vocab_end<=vocab_start or vocab_end-vocab_start>weight.shape[0]
        or tuple(token_rows)!=(10,11,12)):
        raise ValueError('LM_HEAD_REVIEWED_VOCAB_SHARD_REQUIRED')
    local=[token-vocab_start for token in token_rows if vocab_start<=token<vocab_end]
    if local and len(local)!=len(token_rows):raise ValueError('LM_HEAD_TARGET_ROWS_SPLIT_ACROSS_RANKS')
    return tuple(local)


def backup_bytes(tensors):
    """Conservative count includes every supplied original/derived object.

    Aliases are deliberately not discounted here: v2 rejects overlapping
    regions and its census must resolve them before prepare.
    """
    total=0
    for tensor in tensors:
        if not isinstance(tensor,torch.Tensor) or tensor.numel()==0:
            raise ValueError('PERSISTENT_BACKUP_OBJECT_REQUIRED')
        # Private NZ layouts and view-backed regions may hold more bytes than
        # numel suggests. Reserve the full backing allocation conservatively.
        total+=max(tensor.numel()*tensor.element_size(),tensor.untyped_storage().nbytes())
    if total>BACKUP_LIMIT_BYTES:raise ValueError('PERSISTENT_BACKUP_EXCEEDS_256_MIB')
    return total
