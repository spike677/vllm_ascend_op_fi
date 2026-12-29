"""Shared real Conv3d producer/consumer route for precision named variants."""
from fault_injection.engines.precision_transforms import conv_operands
from fault_injection.effect_summary import numeric_change
from fault_injection.sites.mla28 import fingerprint,require
from .conv_output import ExternalVisionGainSite


class ConvPrecisionSite(ExternalVisionGainSite):
    def __init__(self,*args,variant='compute_fp16',bits=None,operand_counts=False,**kwargs):
        super().__init__(*args,**kwargs)
        if variant not in ('compute_fp16','precision_bits','input_e4m3range'):raise ValueError('CONV_PRECISION_VARIANT_UNKNOWN')
        self.variant,self.bits=variant,bits
        self.operand_counts=operand_counts

    def replacement(self,value,producer,event):
        arguments=conv_operands(producer['arguments'],variant=self.variant,bits=self.bits)
        if self.variant=='input_e4m3range':
            from fault_injection.engines.approved_quant_variants import conv3d_input_e4m3range_fakequant
            from fault_injection.engines.region_lease import exact
            expected=conv3d_input_e4m3range_fakequant(producer['arguments']['input'].detach().cpu())
            require(exact(arguments['input'].detach().cpu(),expected),'CONV_INPUT_CPU_REFERENCE_MISMATCH')
            event['reference_cpu_exact']=True
        result=producer['function'](**arguments).to(value.dtype)
        require(result.shape==value.shape and result.is_contiguous(),'CONV_PRECISION_OUTPUT_LAYOUT_CHANGED')
        self.region_leases.complete(self.region_leases.stream())
        require([fingerprint(t) for t in producer['readonly']]==producer['before'],'CONV_PRECISION_ORIGINAL_OPERANDS_MUTATED')
        def count(a,b):
            return int((a != b.to(a.dtype)).sum().item())
        input_changes=count(producer['arguments']['input'],arguments['input'])
        weight_changes=count(producer['arguments']['weight'],arguments['weight'])
        event.update(input_changed_elements=input_changes,weight_changed_elements=weight_changes)
        event.update(effect='ACTUAL_CONV_PRECISION_RECOMPUTE',variant=self.variant,bits=self.bits,
            replacement_input_sha256=fingerprint(arguments['input']),replacement_weight_sha256=fingerprint(arguments['weight']),
            paired_output=numeric_change(value.detach().cpu(),result.detach().cpu()),
            original_geometry_preserved=True,actual_conv_recomputed=True)
        return result

    def install(self):
        result=super().install()
        if self.operand_counts:
            def counts(module,args,value):
                event=self.events[-1]
                event['output_changed_elements']=event['changed_elements']
                event['changed_elements']=event.get('input_changed_elements',0)+event.get('weight_changed_elements',0)
                event['changed_elements_basis']='input_plus_weight'
            self.hooks.append(self.model.visual.patch_embed.proj.register_forward_hook(counts))
        return result


def compute_fp16(model,runner,*,fault,region_leases):
    return ConvPrecisionSite(model,runner,fault=fault,region_leases=region_leases,variant='compute_fp16')


def input_precision8(model,runner,*,fault,region_leases):
    return ConvPrecisionSite(model,runner,fault=fault,region_leases=region_leases,variant='precision_bits',bits=8)


def input_e4m3range(model,runner,*,fault,region_leases):
    return ConvPrecisionSite(model,runner,fault=fault,region_leases=region_leases,variant="input_e4m3range")
