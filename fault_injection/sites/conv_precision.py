"""Shared real Conv3d producer/consumer route for precision named variants."""
from fault_injection.engines.precision_transforms import conv_operands
from fault_injection.effect_summary import numeric_change
from fault_injection.sites.mla28 import fingerprint,require
from .conv_output import ExternalVisionGainSite


class ConvPrecisionSite(ExternalVisionGainSite):
    def __init__(self,*args,variant='compute_fp16',bits=None,**kwargs):
        super().__init__(*args,**kwargs)
        if variant not in ('compute_fp16','precision_bits'):raise ValueError('CONV_PRECISION_VARIANT_UNKNOWN')
        self.variant,self.bits=variant,bits

    def replacement(self,value,producer,event):
        arguments=conv_operands(producer['arguments'],variant=self.variant,bits=self.bits)
        result=producer['function'](**arguments).to(value.dtype)
        require(result.shape==value.shape and result.is_contiguous(),'CONV_PRECISION_OUTPUT_LAYOUT_CHANGED')
        self.region_leases.complete(self.region_leases.stream())
        require([fingerprint(t) for t in producer['readonly']]==producer['before'],'CONV_PRECISION_ORIGINAL_OPERANDS_MUTATED')
        event.update(effect='ACTUAL_CONV_PRECISION_RECOMPUTE',variant=self.variant,bits=self.bits,
            replacement_input_sha256=fingerprint(arguments['input']),replacement_weight_sha256=fingerprint(arguments['weight']),
            paired_output=numeric_change(value.detach().cpu(),result.detach().cpu()),
            original_geometry_preserved=True,actual_conv_recomputed=True)
        return result


def compute_fp16(model,runner,*,fault,region_leases):
    return ConvPrecisionSite(model,runner,fault=fault,region_leases=region_leases,variant='compute_fp16')


def input_precision8(model,runner,*,fault,region_leases):
    return ConvPrecisionSite(model,runner,fault=fault,region_leases=region_leases,variant='precision_bits',bits=8)
