"""Validated-scope descriptions are warnings, never runtime authorization."""
SERIAL_WARNING='该机制只验证过串行请求；开启期间宿主会把并发请求排队逐个执行。绕过宿主入口的并发请求可能触发守卫，使服务进入 C 隔离，需要重建服务。'


def notices(mechanism):
    context=8192 if mechanism=='external.row6_rope_clip4096' else 1024
    tokens=16 if mechanism in ('external.row38_entry_int8','external.row38_hccl_int8') else 4
    seqs=8 if mechanism=='quant.batch_shared_scale' else 1
    values=[f'已验证范围：上下文 {context}、生成 {tokens} 个 token、{seqs} 个序列；超出部分的故障行为预期相同，但没有实测。']
    if seqs==1:values.insert(0,SERIAL_WARNING)
    if mechanism=='15.alias_detach':values.append('故障数值依赖未初始化内存，不逐位可复现；命中位置与OFF/health恢复仍须精确。')
    return values


def service_range(worker,*,visual=False):
    config=worker.model_runner.vllm_config
    context=config.model_config.max_model_len
    scheduler=config.scheduler_config
    from .serving_context import require
    require(type(context) is int and context>2 and type(scheduler.max_num_seqs) is int and scheduler.max_num_seqs>0,
            'PRODUCT_ACTUAL_SERVICE_RANGE_REQUIRED')
    return dict(max_context=context,max_tokens=context-2,max_num_seqs=scheduler.max_num_seqs,
                single_chunk=not bool(getattr(scheduler,'enable_chunked_prefill',False)),image_grid=None)
