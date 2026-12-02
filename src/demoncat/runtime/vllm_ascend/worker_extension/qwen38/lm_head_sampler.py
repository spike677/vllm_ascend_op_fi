"""LM-head sampler read proof for Ascend's alias-schema dtype conversion.

An aten::to view/no-op is not a consumer. A dense full-region BF16 -> FP32
copy is a consumer only after distinct-storage and exact value verification.
This does not change the shared norm guard or the engine failure policy.
"""
import torch
from torch.utils._python_dispatch import _disable_current_modes
from fault_injection.engines.region_lease import exact
from fault_injection.sites.norm18_variance import FullNormConsumerMode
from ..serving_context import require


class LMHeadSamplerMode(FullNormConsumerMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        result = super().__torch_dispatch__(func, types, args, kwargs)
        if func._schema.name != 'aten::to' or not isinstance(result, torch.Tensor):
            return result
        source = args[0] if args else kwargs.get('self')
        if not isinstance(source, torch.Tensor): return result
        # No-op/alias casts and other conversions do not get extra permission.
        if (source.dtype != torch.bfloat16 or result.dtype != torch.float32
                or result.device != source.device or result.shape != source.shape
                or not source.is_contiguous() or not result.is_contiguous()
                or result.untyped_storage()._cdata == source.untyped_storage()._cdata):
            return result
        matched = [lease for lease in self.pending
            if lease['token'] is None
            and lease['region'].device == source.device
            and lease['region'].dtype == source.dtype
            and lease['region'].shape == source.shape
            and lease['region'].stride() == source.stride()
            and lease['region'].storage_offset() == source.storage_offset()
            and lease['region'].untyped_storage()._cdata == source.untyped_storage()._cdata]
        if matched:
            with _disable_current_modes():
                require(exact(result, source.to(torch.float32)), 'LM_HEAD_SAMPLER_CAST_VALUES_DIFFER')
            for lease in matched:
                lease['event']['sampler_cast'] = dict(source_dtype=str(source.dtype),
                    result_dtype=str(result.dtype), shape=list(source.shape),
                    distinct_storage=True, exact_conversion=True)
            self.complete_consumers(matched, 'aten::to:verified_bfloat16_to_float32_copy')
        return result
