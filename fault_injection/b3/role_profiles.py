"""Reviewed semantic hints, kept separate from live binding and validation.

Names locate candidates only. Structural discovery and user candidates enter
the same binder; no profile can set a validation or qualification result.
"""
PROFILE_ID = 'reviewed-decoder-protocol-c22-v1'
PROFILES = {
    'decoder.mlp_output': ('layers', ('mlp',)),
    'decoder.generic_activation': ('layers', ('input_layernorm', 'post_attention_layernorm', 'mlp', 'self_attn|linear_attn')),
    'decoder.input_and_post_attention_norm': ('layers', ('input_layernorm', 'post_attention_layernorm')),
    'decoder.input_and_post_attention_norm.last_four_comparison': ('last_four', ('input_layernorm', 'post_attention_layernorm')),
    'decoder.swiglu_output': ('activation', ('act_fn',)),
    'decoder.lm_head': ('language', ('lm_head',)),
    'decoder.logits': ('language', ('lm_head',)),
    'decoder.dynamic_quant_projection': ('quant', ('o_proj', 'out_proj', 'down_proj', 'gate_up_proj')),
    'decoder.local_column_projection': ('quant_column', ()),
    'decoder.native_residual_projection': ('native_geometry', ()),
    'decoder.final_mlp_output_projection.last_valid_token': ('last', ('mlp.down_proj',)),
    'attention.output_projection': ('attention', ('o_proj',)),
    'attention.full_attention_backend': ('attention', ('attn',)),
    'attention.new_key_all_layers': ('attention', ('attn',)),
    'attention.rope': ('attention', ('rotary_emb',)),
    'vision.patch_conv3d': ('model', ('visual.patch_embed.proj',)),
    'sampler.exponential_noise': ('runner', ('sampler',)),
}
STRUCTURAL_TYPES = {
    'norm': frozenset(('RMSNorm', 'GemmaRMSNorm', 'AscendGemmaRMSNorm', 'LayerNorm')),
    'activation': frozenset(('SiluAndMul', 'AscendSiluAndMul')),
    'vision': frozenset(('Conv3d','AscendConv3dLayer')),
    'column': frozenset(('ColumnParallelLinear',)),
    'quant_scheme': frozenset(('AscendW8A8DynamicLinearMethod',)),
}
