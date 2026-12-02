"""Fixed named variants. Pure observation wrappers live in test tools."""

def evidence_site(model, runner, *, fault, region_leases, variant, scale_multiplier=1.0):
    from fault_injection.sites.activation_quant import ActivationQuantSite

    class EvidenceSite(ActivationQuantSite):
        pass
    return EvidenceSite(model, runner, fault=fault, region_leases=region_leases, variant=variant, scale_multiplier=scale_multiplier)

def saturation_evidence(model, runner, *, fault, region_leases):
    return evidence_site(model, runner, fault=fault, region_leases=region_leases, variant='saturation', scale_multiplier=0.5)

def trunc_evidence(model, runner, *, fault, region_leases):
    return evidence_site(model, runner, fault=fault, region_leases=region_leases, variant='rounding_trunc')

def vision_evidence(model, runner, *, fault, region_leases):
    from fault_injection.sites.conv_precision import ConvPrecisionSite

    class EvidenceSite(ConvPrecisionSite):
        pass
    return EvidenceSite(model, runner, fault=fault, region_leases=region_leases, variant='compute_fp16')

def reverse_evidence(model, runner, *, fault, region_leases):
    from fault_injection.sites.reverse_matmul import ReverseHeadSite

    class EvidenceSite(ReverseHeadSite):
        pass
    return EvidenceSite(model, runner, fault=fault, region_leases=region_leases)

def input_evidence(model, runner, *, fault, region_leases):
    from fault_injection.sites.module_input import PairedModuleInputSite

    class EvidenceSite(PairedModuleInputSite):
        pass
    return EvidenceSite(model, runner, fault=fault, region_leases=region_leases)

def mlp_evidence(model, runner, *, fault, region_leases):
    from fault_injection.sites.mlp_output import MlpOutputRowsSite

    class EvidenceSite(MlpOutputRowsSite):
        pass
    return EvidenceSite(model, runner, fault=fault, region_leases=region_leases)

def vision_gain_evidence(model, runner, *, fault, region_leases):
    from fault_injection.sites.conv_output import ExternalVisionGainSite
    from fault_injection.effect_summary import numeric_change
    from fault_injection.sites.mla28 import fingerprint

    class EvidenceSite(ExternalVisionGainSite):

        def replacement(self, value, producer, event):
            result = super().replacement(value, producer, event)
            event.update(paired_output=numeric_change(value.detach().cpu(), result.detach().cpu()), producer_output_sha256=fingerprint(value), output_gain=0.75)
            return result
    return EvidenceSite(model, runner, fault=fault, region_leases=region_leases)

def sampler_evidence(model, runner, *, fault, region_leases):
    from demoncat.runtime.vllm_ascend.worker_extension.external_sampling import ExponentialNoiseSite

    class EvidenceSite(ExponentialNoiseSite):
        pass
    return EvidenceSite(model, runner, fault=fault, region_leases=region_leases)

def approved_site(model, runner, *, fault, region_leases, variant):
    from fault_injection.sites.approved_quant import ApprovedQuantSite

    class EvidenceSite(ApprovedQuantSite):
        pass
    return EvidenceSite(model, runner, fault=fault, region_leases=region_leases, variant=variant)

def act3_evidence(model, runner, *, fault, region_leases):
    return approved_site(model, runner, fault=fault, region_leases=region_leases, variant='act_fn_output_fp16_round')

def act3_mantissa_evidence(model, runner, *, fault, region_leases):
    return approved_site(model, runner, fault=fault, region_leases=region_leases, variant='act_fn_output_mantissa3_round')

def scale10_evidence(model, runner, *, fault, region_leases):
    return approved_site(model, runner, fault=fault, region_leases=region_leases, variant='qmm_pertoken_scale_gain')

def requant11_evidence(model, runner, *, fault, region_leases):
    return approved_site(model, runner, fault=fault, region_leases=region_leases, variant='faulty_requant_half')

def input32_evidence(model, runner, *, fault, region_leases):
    from fault_injection.sites.conv_precision import ConvPrecisionSite

    class EvidenceSite(ConvPrecisionSite):
        pass
    return EvidenceSite(model, runner, fault=fault, region_leases=region_leases, variant='input_e4m3range')
