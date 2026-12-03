"""Read-only real sampler trace; never installs a fault provider or relaxes one."""
import os


def control(worker, action):
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from fault_injection.sites.projection39 import tensors
    from fault_injection.sites.norm18_variance import storage_span
    runner = worker.model_runner
    if action == 'start':
        if hasattr(worker, '_sampler_read_diagnostic') or 'sample_tokens' in vars(runner):
            raise ValueError('SAMPLER_DIAGNOSTIC_ALREADY_OWNED')
        original = runner.sample_tokens
        rows = []

        def sample(*args, **kwargs):
            logits = runner.execute_model_state.logits
            key = logits.untyped_storage()._cdata
            row = dict(shape=list(logits.shape), stride=list(logits.stride()), dtype=str(logits.dtype),
                device=str(logits.device), source_span=storage_span(logits), operations=[], readers=[],
                max_num_logprobs=runner.input_batch.sampling_metadata.max_num_logprobs)

            class Observe(TorchDispatchMode):
                def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                    kwargs = kwargs or {}
                    schema = func._schema
                    if len(row['operations']) < 256: row['operations'].append(schema.name)
                    reads = []
                    for i, field in enumerate(schema.arguments):
                        for value in tensors(args[i] if i < len(args) else kwargs.get(field.name)):
                            if value.device == logits.device and value.untyped_storage()._cdata == key:
                                reads.append(dict(argument=field.name, span=storage_span(value),
                                    shape=list(value.shape), stride=list(value.stride()), dtype=str(value.dtype),
                                    is_write=field.alias_info is not None and field.alias_info.is_write))
                    result = func(*args, **kwargs)
                    if reads:
                        row['readers'].append(dict(operator=schema.name, arguments=reads,
                            alias_return=any(r.alias_info is not None for r in schema.returns),
                            mutable=schema.is_mutable))
                    return result

            with Observe(): result = original(*args, **kwargs)
            rows.append(row)
            return result

        runner.sample_tokens = sample
        worker._sampler_read_diagnostic = (sample, rows)
        return dict(rank=worker.rank, pid=os.getpid(), status='READ_ONLY_SAMPLER_TRACE_ARMED')
    if action == 'stop':
        wrapper, rows = worker._sampler_read_diagnostic
        if vars(runner).get('sample_tokens') is not wrapper:
            raise ValueError('SAMPLER_DIAGNOSTIC_OWNER_CHANGED')
        del runner.sample_tokens
        del worker._sampler_read_diagnostic
        return dict(rank=worker.rank, pid=os.getpid(), calls=rows, wrapper_removed=True)
    raise ValueError('SAMPLER_DIAGNOSTIC_ACTION_UNKNOWN')
