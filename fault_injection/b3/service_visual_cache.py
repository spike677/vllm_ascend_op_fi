"""Read-only proofs for local vision embeddings, separate from KV and processor caches."""
from collections import deque


_PENDING = '_pending_encoder_cache_copies'
_V1 = ('encoder_cache', 'tmp_encoder_cache', 'cpu_encoder_cache', 'cached', _PENDING)


def _check(test, code):
    if not test:
        raise ValueError("PATCH_CACHE_" + code)


def _counts(obj, keys):
    result = {}
    for key in keys:
        value = getattr(obj, key, None)
        kind = (list, deque) if key in ('freed', _PENDING) else dict
        _check(isinstance(value, kind), 'MISSING_' + key.upper())
        result[key] = len(value)
    return result


def local_only(config):
    # reset_encoder_cache may invoke a connector's reset on this stack.
    _check(getattr(config,'ec_transfer_config',None) is None, 'EXTERNAL_ENCODER')
    option = getattr(config,'ec_manager_config',None)
    if option is not None:
        _check(option.get_encoder_cache_manager_obj() is None, 'CUSTOM_MANAGER')


def scheduled(core):
    """Must be called under the controller's own drained pause."""
    from vllm.v1.core.encoder_cache_manager import EncoderCacheManager
    scheduler = core.scheduler
    pending = scheduler.get_request_counts()
    queue = getattr(core, 'batch_queue', False)
    # EngineCore uses None for a disabled queue only. Missing telemetry
    # cannot certify that asynchronous model results have all returned.
    width = getattr(core, 'batch_queue_size', None)
    idle = ((queue is None and type(width) is int and width == 1)
            or (isinstance(queue, (list, deque)) and not queue))
    _check(isinstance(pending, (tuple, list)) and len(pending) == 2
           and all(type(n) is int and n == 0 for n in pending)
           and core.is_scheduler_paused() is True and core.has_work() is False and idle
           and isinstance(getattr(scheduler,'requests',None), dict)
           and not scheduler.requests and scheduler.has_unfinished_requests() is False,
           'IN_FLIGHT')
    _check(getattr(scheduler,'ec_connector',False) is None, 'CONNECTOR')
    manager = scheduler.encoder_cache_manager
    _check(type(manager) is EncoderCacheManager and callable(getattr(core,'reset_encoder_cache',None))
           and callable(getattr(manager,'reset',None)), 'UNREVIEWED_MANAGER')
    keys = ['cached','num_embeds_by_hash','request_cached_ids','freeable','freed']
    if hasattr(manager,'request_hash_refs'):
        keys.append('request_hash_refs')
    sizes = (manager.cache_size,manager.num_free_slots,manager.num_freeable_slots)
    _check(all(type(n) is int and 0 <= n <= sizes[0] for n in sizes), 'CAPACITY')
    counts = _counts(manager,keys)
    _check(all(isinstance(refs, set) for refs in manager.cached.values()), 'READER_MAP')
    counts['reader_links'] = sum(len(refs) for refs in manager.cached.values())
    return dict(counts=counts,capacity=sizes[0],free=sizes[1],freeable=sizes[2])


def worker(runner, model):
    from .service_admission import runner_api
    _check(model in ('q4', 'v41', 'declared'), 'RUNNER')
    _check(callable(getattr(runner,'reset_encoder_cache',None)), 'NO_RUNNER_RESET')
    cache = getattr(runner, 'encoder_cache', None)
    api = runner_api(runner)
    if api == 'v2' or (api == 'unknown' and model == 'q4'):
        _check(not any(hasattr(runner, k) for k in _V1[1:]), 'MIXED_LAYOUT')
        # MRv2 deliberately creates no encoder on a text-only first stage.
        if model in ('declared','v41') and cache is None:
            # Some vLLM releases install a shared no-op connector even without
            # an encoder. Accept that exact loaded object, never an active EC.
            import sys
            ec = getattr(runner, 'ec_connector', None)
            module = sys.modules.get('vllm.v1.worker.gpu.ec_connector')
            _check(hasattr(runner, 'encoder_cache') and
                   getattr(runner, 'supports_mm_inputs', None) is False and
                   getattr(getattr(runner, 'model_config', None),
                           'supports_multimodal_inputs', None) is False and
                   getattr(runner, 'is_first_pp_rank', None) is True and
                   (ec is None or ec is getattr(module, 'NO_OP_EC_CONNECTOR', None)), 'TEXT_ENCODER')
            return dict(caches={'encoder_outputs': 0}, request_inputs=0, text_only=True)
        if model == 'v41':
            # This V2 path requires a real local, first-stage encoder. A
            # successful reset on a rank with encoder_cache=None is a no-op.
            _check(getattr(runner, 'supports_mm_inputs', None) is True, 'MM_INPUTS')
            _check(getattr(runner, 'is_first_pp_rank', None) is True, 'ENCODER_OWNER')
            _check(callable(getattr(cache, 'reset_encoder_cache', None)), 'NO_ENCODER_RESET')
        # mm_features holds unencoded request inputs. Keep it separate from
        # cached encoder outputs. Only the framework releases request records.
        state = _counts(cache,('encoder_outputs','mm_features'))
        return dict(caches={'encoder_outputs':state['encoder_outputs']},
                    request_inputs=state['mm_features'])
    _check((model == 'v41' or model == 'declared' and api == 'v1')
           and isinstance(cache, dict), 'RUNNER')
    return dict(caches=_counts(runner, _V1))


def verify_worker(encoder, runner, *, empty):
    """Check against the admitted runner, never select an ABI from the receipt."""
    _check(runner in ('v1', 'v2'), 'RUNNER')
    required = {'encoder_outputs'} if runner == 'v2' else set(_V1)
    caches = encoder.get('caches') if isinstance(encoder,dict) else None
    _check(isinstance(caches,dict) and caches.keys() == required
           and all(type(n) is int and n >= 0 for n in caches.values())
           and (not empty or not any(caches.values())), 'WORKER_STALE')
    if runner == 'v2':
        inputs = encoder.get('request_inputs')
        _check(type(inputs) is int and inputs == 0, 'REQUEST_INPUTS')
    else:
        _check('request_inputs' not in encoder and caches[_PENDING] == 0, 'WORKER_STALE')


def _verify(state, records, members, model, *, empty, runner):
    """Separate live request references from reusable, idle cache entries."""
    # The historical admission paths pin Q4/V2 and V4.1/V1. V4.1/V2
    # requires an independent, explicit deployment identity.
    if runner is None:
        runner = 'v2' if model == 'q4' else 'v1'
    _check(runner == 'v2' or (model == 'v41' and runner == 'v1'), 'RUNNER')
    keys = {'cached','num_embeds_by_hash','request_cached_ids','freeable','freed','reader_links'}
    readers = {'request_cached_ids','reader_links'}
    counts = state.get('counts') if isinstance(state, dict) else None
    if runner == 'v2' or (isinstance(counts, dict) and 'request_hash_refs' in counts):
        keys.add('request_hash_refs')
        readers.add('request_hash_refs')
    _check(model in ('q4','v41') and isinstance(counts, dict) and keys <= counts.keys()
           and all(type(n) is int and n >= 0 for n in counts.values())
           and all(type(state.get(k)) is int for k in ('capacity','free','freeable'))
           and 0 <= state['free'] <= state['freeable'] <= state['capacity'], 'SCHEDULER_STALE')
    _check(all(counts[k] == 0 for k in readers) and state['freeable'] == state['capacity'],
           'SCHEDULER_READERS')
    if empty:
        _check(not any(counts.values()) and state['free'] == state['capacity'], 'SCHEDULER_STALE')
    _check(members and len(records)==len(members)==len(set(members))
           and all(type(rank) is int and rank >= 0 for rank in members)
           and all(isinstance(r,dict) and type(r.get('rank')) is int for r in records)
           and [r['rank'] for r in records]==list(members), 'RANKS')
    for r in records:
        _check(r.get('ok') is True, 'WORKER_STALE')
        verify_worker(r.get('encoder'), runner, empty=empty)


def verify_drained(state, records, members, model, *, runner=None):
    """Require no request readers before switching or resetting a visual site."""
    _verify(state, records, members, model, empty=False, runner=runner)


def verify_empty(state, records, members, model, *, runner=None):
    """After native reset, require both the reader and cache proofs."""
    _verify(state, records, members, model, empty=True, runner=runner)


def release_local_encoder(runner):
    """Drop live encoder outputs on detach after drain. The coordinator also
    resets the scheduler, all prefix pools and the encoder before resuming.
    Leave request features and any connector-owned state to the framework.
    """
    cache = getattr(runner,'encoder_cache',None)
    outputs = getattr(cache,'encoder_outputs',cache)
    if isinstance(outputs,dict) and outputs:
        reset = getattr(runner,'reset_encoder_cache',None)
        if callable(reset):
            reset()
