"""Explicit Conv3d variants of row20; no Native buffer substitution routing.

The unsuffixed written-spec name selects symmetric 8-bit fake quantization.
These are source-pinned built-ins and still need a deployment permit/record.
"""
VARIANTS = {
    '20.operator_input_precision_transform': ('precision_bits', 8),
    '20.operator_input_precision_transform.bits4': ('precision_bits', 4),
    '20.operator_input_precision_transform.bits2': ('precision_bits', 2),
    '20.operator_input_precision_transform.to_fp16': ('compute_fp16', None),
}


def make_site(binding, *, fault):
    import torch
    from fault_injection.sites.conv_precision import ConvPrecisionSite
    from fault_injection.engines.region_lease import RegionLeases
    variant, bits = VARIANTS[binding.mechanism]
    def complete(stream):
        event = torch.npu.Event(); event.record(stream); event.synchronize()
    leases = RegionLeases(binding.group['owner'], binding.group['group_generation'],
        stream=torch.npu.current_stream, complete=complete)
    return ConvPrecisionSite(binding.model, binding.worker.model_runner,
        fault=fault, region_leases=leases, variant=variant, bits=bits, operand_counts=True)
