"""Read-only proofs for local vision embeddings, separate from KV and processor caches."""


def _check(test, code):
    if not test:
        raise ValueError("PATCH_CACHE_" + code)


def _counts(obj, keys):
    return {key: len(getattr(obj,key)) for key in keys}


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
    pending = tuple(scheduler.get_request_counts())
    _check(len(pending) == 2 and all(type(n) is int and n == 0 for n in pending)
           and core.is_scheduler_paused() and not core.has_work() and not core.batch_queue
           and not scheduler.requests and not scheduler.has_unfinished_requests(),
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
    _check(callable(getattr(runner,'reset_encoder_cache',None)), 'NO_RUNNER_RESET')
    if model == 'q4':
        # mm_features holds unencoded request inputs. Keep it separate from
        # cached encoder outputs. Only the framework releases request records.
        state = _counts(runner.encoder_cache,('encoder_outputs','mm_features'))
        return dict(caches={'encoder_outputs':state['encoder_outputs']},
                    request_inputs=state['mm_features'])
    _check(model == 'v41', 'RUNNER')
    return dict(caches=_counts(runner,('encoder_cache','tmp_encoder_cache','cpu_encoder_cache',
                                       'cached','_pending_encoder_cache_copies')))


def _verify(state, records, members, model, *, empty):
    """Separate live request references from reusable, idle cache entries."""
    keys = {'cached','num_embeds_by_hash','request_cached_ids','freeable','freed','reader_links'}
    readers = {'request_cached_ids','reader_links'}
    if model == 'q4':
        keys.add('request_hash_refs')
        readers.add('request_hash_refs')
    counts = state.get('counts') if isinstance(state, dict) else None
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
    required = ({'encoder_outputs'} if model=='q4' else
                {'encoder_cache','tmp_encoder_cache','cpu_encoder_cache','cached',
                 '_pending_encoder_cache_copies'})
    for r in records:
        encoder = r.get('encoder')
        caches = encoder.get('caches') if isinstance(encoder,dict) else None
        _check(r.get('ok') is True and isinstance(caches,dict) and caches.keys()==required
               and all(type(n) is int and n >= 0 for n in caches.values())
               and (not empty or not any(caches.values())), 'WORKER_STALE')
        if model == 'q4':
            # Native reset clears encoder_outputs but leaves mm_features alone.
            # Only the runner may finish or discard the owning request.
            inputs = encoder.get('request_inputs')
            _check(type(inputs) is int and inputs == 0, 'REQUEST_INPUTS')


def verify_drained(state, records, members, model):
    """Require no request readers before switching or resetting a visual site."""
    _verify(state, records, members, model, empty=False)


def verify_empty(state, records, members, model):
    """After native reset, require both the reader and cache proofs."""
    _verify(state, records, members, model, empty=True)
