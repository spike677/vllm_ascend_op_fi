"""Select the reviewed request-state adapter without broadening old specs."""
def reset(runtime,payload):
    from . import request_state_reset, qsa_state_reset, mla_state_reset
    context=runtime.runner.compilation_config.static_forward_context
    qsa_owner=False
    for owner in context.values():
        key=(type(owner).__module__,type(owner).__name__)
        if key in qsa_state_reset.QSA_OWNERS.values():
            qsa_owner=True
            break
    if not qsa_owner and any((type(o).__module__,type(o).__name__)==
            ('vllm_ascend.attention.mla_v1','AscendMLAAttention') for o in context.values()):
        return mla_state_reset.reset(runtime,payload,profile='030')
    adapter=qsa_state_reset if qsa_owner else request_state_reset
    if not qsa_owner and any((type(o).__module__,type(o).__name__)==
            ('vllm.model_executor.layers.attention.mla_attention','MLAAttention')
            for o in context.values()):
        adapter=mla_state_reset
    return adapter.reset(runtime,payload)
