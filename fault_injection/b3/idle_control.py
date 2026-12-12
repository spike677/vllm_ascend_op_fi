"""Owner changes run under the drained control gate, never in a model step."""


from contextlib import ExitStack


def idle(runtime):
    return runtime.owner is None and not runtime.quarantined


def passthrough(runtime):
    return (idle(runtime) and not runtime.measurement
            and runtime.foundation_protocol is None)


def local_step(runtime, execute, scheduler, *args, **kwargs):
    # Explicit measurement retains local row evidence. The controller joins
    # independent rank receipts after inference, never in the sampling loop.
    runtime.sequence += 1
    runtime.request_ids = list(scheduler.num_scheduled_tokens)
    observer = runtime.foundation_protocol
    if observer is not None:
        observer.append('execute_begin', scheduled=dict(scheduler.num_scheduled_tokens),
                        local_only=True, quarantined=runtime.quarantined)
    runtime.in_step = True
    try:
        with ExitStack() as stack:
            if observer is not None:
                for key in ('module', 'quant', 'parameter', 'logits', 'vision', 'rope',
                            'sampling', 'collective', 'attention', 'alias', 'kv_backend'):
                    monitor = getattr(runtime, key + '_contracts')
                    if monitor is not None:
                        stack.enter_context(monitor.scope(scheduler))
            value = execute(scheduler, *args, **kwargs)
    finally:
        runtime.in_step = False
    if observer is not None:
        observer.append('execute_end', local_only=True, quarantined=runtime.quarantined, failure=runtime.failure)
    return value
