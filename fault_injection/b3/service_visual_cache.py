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
    _check(core.is_scheduler_paused() and not core.has_work() and not core.batch_queue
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
    return dict(counts=_counts(manager,keys),capacity=sizes[0],free=sizes[1],freeable=sizes[2])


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


def verify_empty(state, records, members, model):
    """Call after native invalidation. A successful RPC alone is insufficient."""
    keys = {'cached','num_embeds_by_hash','request_cached_ids','freeable','freed'}
    if model == 'q4':
        keys.add('request_hash_refs')
    _check(model in ('q4','v41') and keys <= state['counts'].keys()
           and all(type(n) is int and n==0 for n in state['counts'].values())
           and type(state['capacity']) is int and state['capacity']>=0
           and state['capacity']==state['free']==state['freeable'], 'SCHEDULER_STALE')
    _check(members and len(records)==len(members)==len(set(members)) and
           [r['rank'] for r in records]==list(members), 'RANKS')
    required = ({'encoder_outputs'} if model=='q4' else
                {'encoder_cache','tmp_encoder_cache','cpu_encoder_cache','cached',
                 '_pending_encoder_cache_copies'})
    for r in records:
        counts = r['encoder']['caches']
        _check(r['ok'] is True and counts.keys()==required
               and all(type(n) is int and n==0 for n in counts.values()), 'WORKER_STALE')
