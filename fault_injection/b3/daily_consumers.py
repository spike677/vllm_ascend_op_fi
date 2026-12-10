"""Numeric readers, separate from optional source/contract qualification.

Unknown operations are observations, not numeric read receipts. Copies and
views propagate existing storage tracking and are classified by Consumption.
"""
READERS = frozenset('''aten::add aten::sub aten::mul aten::div aten::pow
aten::neg aten::abs aten::exp aten::log aten::sqrt aten::rsqrt aten::sigmoid
aten::silu aten::gelu aten::relu aten::tanh aten::clamp aten::round aten::floor
aten::mm aten::bmm aten::addmm aten::matmul aten::linear aten::sum aten::mean
aten::max aten::min aten::amax aten::amin aten::argmax aten::argmin aten::topk
aten::sort aten::_softmax aten::softmax aten::_log_softmax aten::multinomial
aten::native_layer_norm aten::layer_norm aten::rms_norm aten::convolution
aten::eq aten::ne aten::lt aten::le aten::gt aten::ge aten::isnan aten::isinf
npu::npu_rms_norm npu::npu_quant_matmul
npu::npu_dynamic_quant npu::npu_swiglu npu::npu_moe_gating_top_k_softmax
npu::npu_fused_infer_attention_score npu::npu_fused_infer_attention_score_v2
vllm::all_reduce'''.split())


def known(schema):
    from .operator_readers import family
    name = getattr(schema, "name", schema)
    return name in READERS or family(schema) is not None
