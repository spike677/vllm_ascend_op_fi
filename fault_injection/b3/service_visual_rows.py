"""Patch ownership derived at the visual operator, before spatial merging."""
import torch

from .quant_squeeze import Span, validate_spans


def patch_spans(grid, count, *, single_tile_call=False):
    """Bind only a verified image-tower call. Refuse incomplete or padded input.

    Qwen's tower accepts packed (time,height,width) grids. A V4.1 ViT call
    serves one already sliced region with an explicit (height,width).
    A tile boundary is never crossed, even if two tiles came from one image.
    """
    if type(count) is not int or count <= 0 or type(single_tile_call) is not bool:
        raise ValueError('PATCH_COUNT')
    if isinstance(grid,torch.Tensor):
        if grid.ndim != 2 or grid.dtype not in (torch.int32,torch.int64):
            raise ValueError('PATCH_GRID_TYPE')
        grid = grid.detach().cpu().tolist()
    if type(grid) not in (list,tuple) or not grid or (single_tile_call and len(grid)!=1):
        raise ValueError('PATCH_GRID_BATCH')
    spans = []
    offset = 0
    for i,shape in enumerate(grid):
        if (type(shape) not in (list,tuple) or len(shape) != (2 if single_tile_call else 3)
                or not all(type(d) is int and d > 0 for d in shape)):
            raise ValueError('PATCH_GRID_DIMS')
        if not single_tile_call and shape[0] != 1:
            raise ValueError('PATCH_TEMPORAL_TILE')
        size = shape[-2] * shape[-1]
        spans.append(Span('local-image-'+str(i),offset,offset+size))
        offset += size
    if offset != count:
        raise ValueError('PATCH_GRID_COVERAGE')
    validate_spans(spans,count)
    return tuple(spans)
