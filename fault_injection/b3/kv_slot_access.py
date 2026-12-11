"""Logical token slots over dense or reviewed block-strided BF16 caches.

Never flatten a padded page or restore the adjacent V/padding bytes.
"""
import hashlib
from pathlib import Path
import sys
import torch
from .foundation_binding import require

SOURCE_SHA = 'a4065903535329e1765a4d0a80997ff33d5e53c631773eedd03aa547de9223a5'


def validate(cache):
    require(isinstance(cache, torch.Tensor) and cache.dtype == torch.bfloat16
        and cache.ndim == 4 and all(n > 0 for n in cache.shape)
        and not cache.requires_grad, 'B3_KV_BFLOAT16_4D_REQUIRED')
    blocks, tokens, heads, dim = cache.shape
    stride = cache.stride()
    require(stride[1:] == (heads * dim, dim, 1)
        and stride[0] >= tokens * heads * dim, 'B3_KV_BLOCK_STRIDE_UNPROVEN')
    end = cache.storage_offset() + (blocks - 1) * stride[0] + tokens * heads * dim
    require(end * cache.element_size() <= cache.untyped_storage().nbytes(), 'B3_KV_STORAGE_BOUNDS')
    if cache.device.type == 'npu':
        import torch_npu
        require(int(torch_npu.get_npu_format(cache)) == 2, 'B3_KV_ND_STORAGE_REQUIRED')


def bind_strided(runtime, module):
    """Only the reviewed new-runner key-quant path can opt into padded pages."""
    require(type(runtime.runner).__module__ == 'vllm_ascend.worker.v2.model_runner'
        and runtime.recipe['name'] == 'b3.row14.key_integer_quant.token_post',
        'B3_KV_STRIDED_ROUTE_UNREVIEWED')
    source = sys.modules.get('vllm_ascend.worker.v2.attn_utils')
    path = getattr(source, '__file__', None)
    require(path and hashlib.sha256(Path(path).read_bytes()).hexdigest() == SOURCE_SHA,
        'B3_KV_STRIDED_SOURCE_UNREVIEWED')
    impl = module.impl
    key, value = impl.key_cache, impl.value_cache
    validate(key); validate(value)
    pair = module.kv_cache
    require(isinstance(pair, (tuple, list)) and len(pair) == 2
        and pair[0] is key and pair[1] is value, 'B3_KV_STRIDED_LIVE_BINDING')
    require(not impl.use_bnsd_kv_cache and key.shape == value.shape
        and key.stride() == value.stride(), 'B3_KV_STRIDED_KV_GEOMETRY')
    size = key.shape[1] * key.shape[2] * key.shape[3]
    require(key.untyped_storage()._cdata == value.untyped_storage()._cdata
        and value.storage_offset() == key.storage_offset() + size
        and key.stride(0) >= 2 * size, 'B3_KV_COMBINED_PAGE_LAYOUT')
    return dict(shape=list(key.shape), stride=list(key.stride()), dtype=str(key.dtype),
        key_offset=key.storage_offset(), value_offset=value.storage_offset(),
        allocation_source_sha256=SOURCE_SHA, slot_access='BLOCK_AND_TOKEN_INDEX')


def read(cache, index):
    validate(cache)
    if cache.is_contiguous():
        return cache.view(-1, *cache.shape[-2:]).index_select(0, index)
    return cache[index // cache.shape[1], index % cache.shape[1]]


def write(cache, index, values):
    validate(cache)
    if cache.is_contiguous():
        cache.view(-1, *cache.shape[-2:]).index_copy_(0, index, values)
    else:
        cache.index_put_((index // cache.shape[1], index % cache.shape[1]), values)


def slot_view(cache, slot):
    """Return the actual contiguous head row without flattening padded pages."""
    validate(cache)
    require(type(slot) is int and 0 <= slot < cache.shape[0] * cache.shape[1],
            'B3_KV_SLOT_OUT_OF_RANGE')
    row = cache[slot // cache.shape[1], slot % cache.shape[1]]
    require(row.is_contiguous() and row.untyped_storage()._cdata == cache.untyped_storage()._cdata,
            'B3_KV_SLOT_VIEW_UNPROVEN')
    return row
