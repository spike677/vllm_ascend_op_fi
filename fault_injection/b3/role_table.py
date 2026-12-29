"""Declarative semantic-role requirements; resolution does not grant admission."""
def rule(structure,boundary,layout,consumer):
    return dict(structure=structure,boundary=boundary,layout=layout,consumer=consumer,
                source_validation='StackAdapter plus unchanged per-mechanism validators',
                qualified=False)


ROLES={
 'decoder.mlp_output':rule('each live decoder.mlp','module output','actual token rows; private result','subsequent numeric operation; alias propagation required'),
 'decoder.generic_activation':rule('input norm, post-attention norm, attention and MLP in every decoder','module output','actual tensor dtype, shape and storage','numeric operation, including reviewed opaque readers'),
 'decoder.lm_head':rule('language model lm_head','parameter/read boundary','actual vocabulary partition and padding','linear read on owning rank; explicit nonowner guard'),
 'decoder.logits':rule('language model lm_head and runner.sample_tokens','logits output/sample input','full vocabulary, actual request row','sample_tokens numeric consumer'),
 'decoder.dynamic_quant_projection':rule('o_proj/out_proj/down_proj/gate_up_proj with reviewed dynamic W8A8 method','quant apply','matching quantized tensor and per-token scale','actual DynamicQuant to QMM'),
 'decoder.local_column_projection':rule('ColumnParallelLinear with gather_output false and reviewed dynamic quant','local matmul','actual local column partition','local QMM before gather/reduction'),
 'decoder.native_residual_projection':rule('decoder projection local input width equals live residual width','pre DynamicQuant','contiguous full BF16 rows; Native ownership','actual DynamicQuant of same owned region'),
 'decoder.input_and_post_attention_norm':rule('both named norm objects in every live decoder','norm output','returned normalized tensor; residual separately preserved','following actual numeric read'),
 'decoder.input_and_post_attention_norm.last_four_comparison':rule('both norm objects in last four live decoders','norm output','comparison-only range','following actual numeric read'),
 'decoder.swiglu_output':rule('actual mlp.act_fn or separately reviewed expert activation','activation output','private actual output dtype','MLP output projection'),
 'attention.rope':rule('each attention parent rotary role; preserve shared table call sites','fused rotary operand','Qwen 3-row positions or reviewed MLA one-dimensional positions','Qwen fused split or MLA Q and fused-KV rotary operators'),
 'attention.full_attention_backend':rule('each full attention parent.attn','backend operator boundary','source-reviewed FIA tensors and metadata','actual attention and subsequent result consumer'),
 'attention.output_projection':rule('each full attention o_proj','parameter/read boundary','actual quantization and row partition; derived copies','actual QMM/linear using owned weight'),
 'attention.new_key_all_layers':rule('each full attention backend with reviewed page lifecycle','KV write/read/release','actual cache dtype/layout, slot mapping and page generation','attention backend read before release; exact or legal-writer recovery'),
 'decoder.final_mlp_output_projection.last_valid_token':rule('last decoder mlp.down_proj','output','last actual token, not padded tail','subsequent numeric operation'),
 'vision.patch_conv3d':rule('visual.patch_embed.proj on an actual visual model','Conv3d/forward_oot','real patch geometry, input dtype and convolution parameters','actual dispatched convolution'),
 'sampler.exponential_noise':rule('runner.sampler with reviewed implementation','exponential then division','actual probability/noise tensor','in-place probability division'),
 'tp.collective_buffers':rule('actual runtime TP group','collective entry or Native HCCL','actual membership, buffer dtype/layout and library identity','real collective, Native route requires Native call proof'),
}


def describe(role):
    if role not in ROLES:raise ValueError('V11_ROLE_CONTRACT_MISSING:'+role)
    return dict(role=role,**ROLES[role])
