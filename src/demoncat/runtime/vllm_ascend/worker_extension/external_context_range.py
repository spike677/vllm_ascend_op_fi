"""Explicit reviewed row6 8K range; never a user-selectable global relaxation."""
from .serving_context import require

ROW6 = 'external.row6_rope_clip4096'


def context_limit(mechanism, spec=None):
    if mechanism != ROW6:
        return 4096 if mechanism == '33.paged_decode' else 1024
    require(spec is not None and spec.mechanism == ROW6
            and spec.stage == 'model' and spec.region_kind == 'transient'
            and spec.max_generation_tokens == 4, 'ROW6_EXPLICIT_TRANSIENT_SITE_REQUIRED')
    d=spec.expected_deployment
    expected=dict(max_model_len=8192,max_num_batched_tokens=8192,max_num_seqs=1,
                  tp=2,pp=1,dp=1,eager=True,dtype='torch.bfloat16',hardware_family='A2')
    require(type(d) is dict and all(type(d.get(k)) is type(v) and d[k]==v for k,v in expected.items()),
            'ROW6_REVIEWED_A2_8K_DEPLOYMENT_REQUIRED')
    require(str(d.get('vllm','')).split('+')[0]=='0.26.0'
            and str(d.get('vllm_ascend','')).split('+')[0]=='0.26.0rc1'
            and d.get('cann')==['9.1.0']
            and d.get('model_class')=='vllm.model_executor.models.qwen3_5.Qwen3_5ForConditionalGeneration'
            and d.get('live_config_matches_file') is True,
            'ROW6_REVIEWED_SOFTWARE_AND_MODEL_REQUIRED')
    for key in ('model_config_sha256','quant_model_description_sha256'):
        value=d.get(key)
        require(type(value) is str and len(value)==64 and all(c in '0123456789abcdef' for c in value),
                'ROW6_MODEL_IDENTITY_REQUIRED:'+key)
    indices=d.get('safetensors_index_sha256')
    require(type(indices) is dict and bool(indices) and all(type(k) is str and k.endswith('.safetensors.index.json')
            and type(v) is str and len(v)==64 and all(c in '0123456789abcdef' for c in v)
            for k,v in indices.items()),'ROW6_WEIGHT_INDEX_IDENTITY_REQUIRED')
    return 8192
