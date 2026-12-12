"""Source-reviewed opaque input readers. Output buffers never count as reads."""
import hashlib
import sys
from pathlib import Path

SOURCES = {'gdn': [{'module': 'vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn', 'sha256': '1227d6f385a52296e9f08223544b1c5fdc7e8d9aa09a848e7a8e522a8dc51214'}, {'module': 'vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn', 'sha256': 'ab382eb452adb1466f68d0e9e303f70b2b5248f77f3e73f211ea07e94dfd3c92'}], 'gdn_impl': [{'module': 'vllm_ascend.ops.gdn', 'sha256': '4e0663d014503b49ce68e36b95a4dd728e33671983d4d8788db0dbfb9cea64f6'}, {'module': 'vllm_ascend.attention.gdn', 'sha256': 'e9e31f8b5c4a39555571beb8460a3b5b50aeb9fb64cc7ab549cdbf2b8192ab40'}], 'qkv': [{'module': 'vllm_ascend.ops.triton.linearnorm.split_qkv_rmsnorm_mrope', 'sha256': 'ba3c7e740c3a2a9c8850733d3be77fefac79bc3ed02a45b4be076b58d6f7632d'}, {'module': 'vllm_ascend.ops.triton.linearnorm.split_qkv_rmsnorm_mrope', 'sha256': '695ee59e9c921cbf458933dc043751b80de76674fe19891ba022ca50d448a5cf'}], 'residual': [{'module': 'vllm_ascend.ops.register_custom_ops', 'sha256': 'ab93899f54889999cd767b0db01334ad46f20e29fca0d96ce0fee31538fe2a52'}, {'module': 'vllm_ascend.ops.register_custom_ops', 'sha256': '439e4554e3149d028dc73db1fb3c43f707a24e139a525c7295d9d167fd55093e'}]}

SOURCES['unquantized'] = [{'module': 'vllm_ascend.ops.linear', 'sha256': '6cc82934522e4d3ebb62fcf2ce8281e0e9d1a0c0c1a1a9a628b599a325f6c58b'}, {'module': 'vllm_ascend.ops.linear', 'sha256': '24580cd816b38d968855b8ed35bbaa04f5a9c0bfb168c0af950739855bee6b95'}]
# Official V1 A2 v0.30 and v0.32rc1 register the same schema with
# unquantized_gemm -> F.linear(x, weight, bias). Fake handles shape only.
SOURCES['unquantized'].extend([
    {'module':'vllm_ascend.ops.linear','sha256':'7654777d9252fc6a3cc2c95f92b67a42410a0de24a5912ef20e807cf64ab74e6'},
    {'module':'vllm_ascend.ops.linear','sha256':'28a0e5ec9ac35a82fa3d9a95e0e45fc6f7e0bbaf32e968d5cc5a007a7beb5b44'},
])
SOURCES['topk_v2'] = [{'module': 'vllm_ascend.worker.v2.sample.apply_top_k_top_p', 'sha256': '8dc1c91a6bcda613bb3640866f10d2770456501af3300f4aeba6cb390c891fbe'}]


SOURCES['qwen_hc'] = [{'module': 'vllm_ascend.ops.triton.qwen4_exp.hc', 'sha256': '19c96a9a07b86128a19b17b892de7867d2cb09628fbae91d8dee0b3aa263c3f1'}]

def source_matches(runtime,key):
    cache=getattr(runtime,'component_reader_source_cache',None)
    if cache is None:cache=runtime.component_reader_source_cache={}
    for record in SOURCES[key]:
        module=sys.modules.get(record['module']);path=getattr(module,'__file__',None)
        identity=(key,id(module),path,record['sha256'])
        if identity not in cache:
            try:cache[identity]=hashlib.sha256(Path(path).read_bytes()).hexdigest()==record['sha256']
            except (TypeError,OSError):cache[identity]=False
        if cache[identity]:return True
    return False


def numeric_arguments(name,arguments,*,reviewed):
    if not reviewed:return None
    if name=='vllm::qwen_gdn_attention_core':
        required={'qkv_or_qkvz','b_or_ba','a_or_z_out','core_attn_out','layer_name','use_aiter'}
        if set(arguments)!=required or arguments['use_aiter'] is not False:return None
        return tuple(arguments[k] for k in ('qkv_or_qkvz','b_or_ba','a_or_z_out'))
    if name=='vllm::qwen_gdn_packed_attention_core_norm_with_output':
        if set(arguments)!={'mixed_qkvz','mixed_ba','core_attn_out','layer_name','is_prefill'}:return None
        if type(arguments['is_prefill']) is not bool:return None
        return (arguments['mixed_qkvz'],arguments['mixed_ba'])
    if name=='vllm::unquantized_gemm':
        if set(arguments)!={'x','weight','bias'}:return None
        return (arguments['x'],arguments['weight'],arguments['bias'])
    if name=='npu::npu_top_k_top_p':
        if set(arguments)!={'logits','k','p'}:return None
        if arguments['k'] is None and arguments['p'] is None:return None
        return (arguments['logits'],arguments['k'],arguments['p'])
    if name=='vllm::triton_split_qkv_rmsnorm_mrope':
        base={'qkv','q_weight','k_weight','cos_sin','num_q_heads','num_kv_heads','head_size','eps','mrope_section','is_interleaved','rope_dim','q_bias','k_bias','has_gate'}
        if set(arguments) not in (base,base|{'positions','weight_offset'}):return None
        return tuple(arguments.get(k) for k in ('qkv','q_weight','k_weight','cos_sin','q_bias','k_bias','positions'))
    if name=='vllm::qwen4_exp_ascend_hc_combine_final':
        if set(arguments)!={'residual','block_output','injection','hc_count'} or type(arguments['hc_count']) is not int or arguments['hc_count']<1:return None
        return (arguments['residual'],arguments['block_output'],arguments['injection'])
    if name=='vllm::maybe_chunk_residual':return ()
    return None


def select(runtime,schema,args,kwargs):
    keys={'vllm::qwen4_exp_ascend_hc_combine_final':('qwen_hc',),
          'vllm::qwen_gdn_attention_core':('gdn','gdn_impl'),
          'vllm::qwen_gdn_packed_attention_core_norm_with_output':('gdn_impl',),
          'vllm::unquantized_gemm':('unquantized',),
          'npu::npu_top_k_top_p':('topk_v2',),
          'vllm::triton_split_qkv_rmsnorm_mrope':('qkv',),
          'vllm::maybe_chunk_residual':('residual',)}.get(schema.name)
    if keys is None:return None
    arguments={field.name:value for field,value in zip(schema.arguments,args)}
    arguments.update(kwargs)
    for field in schema.arguments:
        if field.name not in arguments and field.has_default_value():arguments[field.name]=field.default_value
    return numeric_arguments(schema.name,arguments,reviewed=all(source_matches(runtime,k) for k in keys))


def weight_arguments(runtime,schema,args,kwargs):
    # The source-reviewed opaque GEMM calls F.linear(x, weight, bias).
    # Only the weight operand counts; shape buffers and bias never do.
    if schema.name!='vllm::unquantized_gemm':return ()
    numeric=select(runtime,schema,args,kwargs)
    return (numeric[1],) if numeric is not None else ()
