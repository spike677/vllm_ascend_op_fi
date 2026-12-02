"""Full hidden/logits recovery canary, extracted from the accepted trace path."""
import os
def observation_ids(top_ids, extra_ids, vocab_size):
    if (type(extra_ids) is not list or any(type(i) is not int or not 0<=i<vocab_size for i in extra_ids)):
        raise ValueError('TRACE_EXTRA_VOCAB_IDS_INVALID')
    return list(dict.fromkeys(list(top_ids)+extra_ids))

def trace(worker, action, options):
    import torch
    if action == 'trace_start':
        from fault_injection.sites.mla28 import fingerprint
        assert not hasattr(worker, '_row_trace_hooks')
        worker._row_trace = {'hidden': [], 'logits': []}
        worker._row_trace_phase = options['phase']
        request_rows = None
        if worker._row_trace_phase == 'normal' and options.get('hash_only') is not True:
            worker._row_reference_ids = []

        def observe(kind):

            def hook(mod, args, output):
                values = [output] if torch.is_tensor(output) else list(output) if isinstance(output, (list, tuple)) else []
                records = []
                for x in values:
                    if not torch.is_tensor(x):
                        continue
                    record = dict(shape=list(x.shape), dtype=str(x.dtype), sha256=fingerprint(x), finite=bool(torch.isfinite(x).all().item()))
                    if kind == 'logits' and options.get('hash_only') is not True and record['finite']:
                        assert x.ndim == 2 and x.shape[0] == 1, 'ROW38_LOGITS_REQUEST_ROW_UNPROVEN'
                        logits = x.detach().float().cpu()[0]
                        if worker._row_trace_phase == 'normal':
                            ids = observation_ids(torch.topk(logits, 20).indices.tolist(), options.get('extra_token_ids', []), logits.numel())
                            worker._row_reference_ids.append(ids)
                        else:
                            ids = worker._row_reference_ids[len(worker._row_trace[kind])]
                        lp = torch.log_softmax(logits, dim=-1)
                        record['fixed_token_logprobs'] = [dict(token_id=i, logprob=float(lp[i]), probability=float(lp[i].exp())) for i in ids]
                        record['probability_source'] = 'FULL_OBSERVED_LOGITS_CPU_FP32_LOG_SOFTMAX_BASELINE_TOP20_IDS'
                        if options.get('extra_token_ids'):
                            record['probability_source'] += '_AND_DECLARED_TARGET_IDS'
                    records.append(record)
                worker._row_trace[kind].append(records)
            return hook
        model = worker.model_runner.model
        from vllm.model_executor.layers.logits_processor import LogitsProcessor
        processors = [(n, m) for n, m in model.named_modules() if isinstance(m, LogitsProcessor)]
        assert len(processors) == 1, repr([(n, type(m).__name__) for n, m in processors])
        worker._row_trace_hooks = [model.register_forward_hook(observe('hidden')), processors[0][1].register_forward_hook(observe('logits'))]
        return dict(rank=worker.rank, pid=os.getpid(), logits_site=processors[0][0])
    if action == 'trace_stop':
        for h in worker._row_trace_hooks:
            h.remove()
        del worker._row_trace_hooks
        result = dict(worker._row_trace, rank=worker.rank, pid=os.getpid())
        del worker._row_trace
        return result
    raise ValueError('QWEN38_CANARY_ACTION_UNKNOWN')
