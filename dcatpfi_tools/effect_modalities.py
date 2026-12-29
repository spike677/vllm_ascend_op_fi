"""Reviewed observation scopes, never product admission or qualification."""
VISUAL_PREFILL_MECHANISMS=frozenset((
    '17.spatial_padding', 'external.conv3d_compute_downcast', 'external.conv3d_output_gain',
    'external.conv3d_internal_recompute', '32.conv3d_input_e4m3range_fakequant',
    '20.operator_input_precision_transform', '20.operator_input_precision_transform.bits4',
    '20.operator_input_precision_transform.bits2', '20.operator_input_precision_transform.to_fp16',
))
