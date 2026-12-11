"""Select the reviewed request-state adapter without broadening old specs."""
def reset(runtime,payload):
    from . import request_state_reset, qsa_state_reset
    context=runtime.runner.compilation_config.static_forward_context
    qsa_owner=False
    for owner in context.values():
        key=(type(owner).__module__,type(owner).__name__)
        if key in qsa_state_reset.QSA_OWNERS.values():
            qsa_owner=True
            break
    adapter=qsa_state_reset if qsa_owner else request_state_reset
    return adapter.reset(runtime,payload)
