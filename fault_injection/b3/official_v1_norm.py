"""Reviewed Qwen2 V1 RMSNorm role on the two official A2 images only."""
MODEL = 'vllm.model_executor.models.qwen2.Qwen2ForCausalLM'
ROLE = 'decoder.input_and_post_attention_norm'
NAME = 'b3.row18.norm_output'
PATHS = ('vllm/model_executor/models/qwen2.py', 'vllm/model_executor/custom_op.py',
         'vllm/model_executor/layers/layernorm.py', 'vllm_ascend/ops/layernorm.py')
IMAGES = {
    'sha256:74224d25260decde6abdd26c6ebc383faadbaf792115631bdbe966793742c4db': (
        'eb2f0eeb13c57a28bbc06bc64afff18cd8865f89fbe9ff2a3cf3a896f037cfe9',
        '967b74c14b8a8e69af8828300414fbd3a6954ec573a253ca0f67aa02b0ed473f',
        '4126258bf85aa3af54c78cfbf2a0f32000491e42be37661f2d1ac9f0beea00f3',
        '1770057c3cd170a7433910fc02db2a36bf0443eb218215a243db31761b95e4a6'),
    'sha256:d5492ecfdb3071ff2d4bae3f849245014c54b63035d9eefb35243869461ddae1': (
        '6684104ba6dc40325bb1f6e632ec90633fa83a7b95883bb2181e9dc0008c3e21',
        'caaa422b914d74a58c3d7a1653af76e2834f41cc2d4fbe65d10d4ad50dbb4d38',
        '7be031e88921fb21661f3b9ee28b4ccb7746405e0ff32ed5895d75b43d3357ed',
        'ca11570d3bfcb659b4aa9e337f199d26851bf0a5baf3a9a79d642f7e3dc15b6b'),
}


def reviewed(image):
    if image not in IMAGES:
        return None
    sources = dict(zip(PATHS, IMAGES[image], strict=True))
    refs = [dict(path=p, sha256=h) for p,h in sources.items()]
    reasons = dict(
        component_protocol='AscendRMSNorm.forward_oot returns a tensor or (normalized, residual).',
        producer_consumer='Qwen2DecoderLayer.forward feeds input and post-attention outputs to attention and MLP.',
        sharing='Plain and residual paths have different return contracts. Leave the residual unchanged.',
        unique_boundary='Require separate live objects for both declared slots of each local layer.',
        lifecycle_recovery='Transient normalized output only. Require real reads, clean and restored request.')
    model = dict(reviewed_internal_names=[NAME], source_evidence=refs[:1],
                 conditions={k:dict(state='MATCHED',reason=v,evidence=refs) for k,v in reasons.items()})
    protocol = dict(component='norm', producer='AscendRMSNorm.forward_oot', consumers=['self_attn','mlp'],
                    boundary='normalized tensor', binding='per local decoder layer',
                    recovery='transient output; detach and check a new request',source_evidence=refs)
    role = dict(role=ROLE, selector=('layers',('input_layernorm','post_attention_layernorm')),
                implementations={'vllm_ascend.ops.layernorm.AscendRMSNorm':refs[-1]},
                component_type=['norm'], protocols=[protocol], binding_phase='after_load_and_patches_before_arm',
                qualification='UNVERIFIED_BINDING', qualification_granted=False)
    return dict(profile='official_v1_qwen2_norm', sources=sources, roles={ROLE:role},
                model_role_wiring={MODEL:{ROLE:model}}, model_types=[MODEL], protocols=[protocol])
