"""Runtime operand checks for full-K controls. No installation or dispatch here."""
from dataclasses import dataclass

import torch

from .quant_squeeze_v2 import require


@dataclass(frozen=True)
class ProjectionLayout:
    tokens: int
    groups: int
    k: int
    columns: int
    input_backing: int
    weight_backing: int

    @property
    def output_elements(self):
        return self.tokens * self.groups * self.columns


def backing(t):
    """Small slices can conceal a much larger backing. Inspect before copying."""
    require(isinstance(t, torch.Tensor) and t.layout == torch.strided
            and t.dtype == torch.bfloat16 and t.device.type != 'meta'
            and t.is_contiguous() and t.numel() > 0, 'RANGE_DENSE_BF16')
    size = t.untyped_storage().nbytes()
    require((t.storage_offset()+t.numel()) * t.element_size() <= size <= 512 << 20,
            'RANGE_BACKING')
    return size


def operands(x, weight, *, grouped, storage_format):
    """Expected physical [T,K] x [N,K] or [T,G,K] x [G,K,N]."""
    sx, sw = backing(x), backing(weight)
    require(x.device == weight.device and x.untyped_storage().data_ptr() !=
            weight.untyped_storage().data_ptr(), 'RANGE_STORAGE_ALIAS')
    require(storage_format(x) == storage_format(weight) == 2, 'RANGE_ND')
    require(type(grouped) is bool and x.ndim == weight.ndim == (3 if grouped else 2),
            'RANGE_AXES')
    if grouped:
        t, g, k = x.shape
        n = weight.shape[-1]
        require(weight.shape[:2] == (g, k), 'RANGE_GROUPED_K')
    else:
        t, k = x.shape
        n, g = weight.shape[0], 1
        require(weight.shape[1] == k, 'RANGE_LINEAR_K')
    require(k % 2 == 0, 'RANGE_UNPAIRED_K')
    return ProjectionLayout(t, g, k, n, sx, sw)


def check_wo_a(options):
    """Only the observed unscaled floating transpose_batchmatmul signature."""
    require(options == dict(bias=None, scale=None, perm_x1=(1,0,2), perm_x2=(0,1,2),
                            perm_y=(1,0,2), batch_split_factor=1), 'RANGE_WO_A_ARGS')


def source_rows(*, rows, members, stride, counts, active):
    """Resolve rows after all_to_all_single using the actual output-projection group.

    counts are this step's send lengths, including any inner runner padding.
    active contains independently confirmed live offsets per sender. Missing or
    conflicting sender evidence must not turn a receive slot into a live token.
    """
    require(isinstance(members, tuple) and members and all(type(i) is int and i >= 0
            for i in members) and len(set(members)) == len(members)
            and set(counts) == set(active) == set(members), 'RANGE_SOURCE_GROUP')
    require(type(stride) is int and stride > 0 and rows == len(members)*stride,
            'RANGE_RECV_ROWS')
    result = {}
    for idx, rank in enumerate(members):
        length = counts[rank]
        valid = active[rank]
        require(type(length) is int and 0 <= length <= stride and isinstance(valid, tuple)
                and all(type(i) is int and 0 <= i < length for i in valid)
                and len(set(valid)) == len(valid), 'RANGE_SOURCE_SPAN')
        for offset in valid:
            result[idx*stride+offset] = (rank, offset)
    return result
