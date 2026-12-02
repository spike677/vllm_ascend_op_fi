"""Explicit canonical routes; no arbitrary numbered external mechanism."""
ALIASES = {
    'external.row28_legal_query32_proxy': '28.fia.query_partition_proxy',
    'external.row3_mantissa3_round': '3.act_fn_output_mantissa3_round',
    'external.row3_gate_fp16_round': '3.act_fn_output_fp16_round',
    'external.quant_argument_rowscale': '10.qmm_pertoken_scale_gain',
    'external.row11_faulty_requant': '11.faulty_requant_half',
    'external.conv3d_input_cast': '32.conv3d_input_e4m3range_fakequant',
}


def canonical_name(name):
    return ALIASES.get(name, name)


def is_external_name(name):
    return isinstance(name, str) and (name.startswith('external.') or name in ALIASES.values())
