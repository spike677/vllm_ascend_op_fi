"""Q4 EngineCore extension. Control operations run on the scheduler thread."""
from .service_transition_evidence import complete


def _state(core):
    scheduler = core.scheduler
    pool = scheduler.kv_cache_manager.block_pool
    hashes = pool.cached_block_hash_to_block
    counts = list(scheduler.get_request_counts())
    # 0.32 stores colliding blocks inside the value. Q4 has a separate map.
    if hasattr(core, 'pause_generation'):
        duplicates = len(hashes._dup_ids)
    else:
        duplicates = sum(isinstance(v, dict) for v in hashes._cache.values())
    return dict(has_work=core.has_work(), batch_queue=len(core.batch_queue or ()),
                active_sequences=sum(counts), scheduler_counts=counts,
                requests=len(scheduler.requests), paused=core.is_scheduler_paused(),
                reusable_old_blocks=len(hashes._cache), duplicates=duplicates,
                aliases=len(pool.cached_block_hashes_by_block),
                live_old_readers=pool.num_gpu_blocks-pool.get_num_free_blocks()-1)


def service_boundary(self, action, token):
    """Acquisition and the foreign pause test must be a single engine operation."""
    if action == 'identity':
        from .service_native import plugin_ready
        from .service_install import installed_files
        return dict(plugin=plugin_ready(), sha256=installed_files()['sha256'])
    held = getattr(self, '_dcat_pause', None)
    if action == 'acquire':
        if held or self.is_scheduler_paused():
            return False
        self._dcat_pause = token
        if hasattr(self, 'pause_generation'):
            return self.pause_generation(mode='wait', clear_cache=False)
        return self.pause_scheduler(mode='wait', clear_cache=False)
    if not token or held != token or not self.is_scheduler_paused() or (hasattr(self, 'pause_generation') and not self.reject_new_requests):
        raise RuntimeError('SERVICE_PAUSE_LOST')
    if action == 'inspect':
        return _state(self)
    if action == 'encoder_inspect':
        from fault_injection.b3.service_visual_cache import scheduled
        return scheduled(self)
    if action == 'release':
        state = _state(self)
        if state['has_work'] or state['requests'] or state['batch_queue'] or state['active_sequences']:
            raise RuntimeError('SERVICE_BUSY')
        self.resume_scheduler()
        self._dcat_pause = None
        return not self.is_scheduler_paused()
    raise ValueError('SERVICE_ACTION')


def install():
    from vllm.v1.engine.core import EngineCoreProc
    if getattr(EngineCoreProc, 'dcat_service_boundary', service_boundary) is not service_boundary:
        raise RuntimeError('SERVICE_CONFLICT')
    EngineCoreProc.dcat_service_boundary = service_boundary


async def boundary(engine, op, token):
    return await engine.engine_core.call_utility_async('dcat_service_boundary', op, token)


async def fence(engine, gate, ctx, token, stage, ranks):
    state = await boundary(engine, 'inspect', token)
    if state['requests'] or state['active_sequences'] or state['has_work'] or state['batch_queue']:
        raise RuntimeError('SERVICE_SCHEDULER_BUSY')
    evidence = dict(state, **ctx.stamp(), mode='wait', stage=stage, exclusive_control=True,
                    admission_closed=gate.closing and not gate.inflight, pause_acquired=True,
                    wait_complete=True, async_results=engine.get_num_unfinished_requests())
    if ctx.invalidate and stage in ('applied', 'rolled_back'):
        ok = await engine.reset_prefix_cache(reset_running_requests=False, reset_connector=False)
        post = await boundary(engine, 'inspect', token)
        if post['duplicates'] or post['aliases'] or post['has_work'] or post['requests']:
            raise RuntimeError('SERVICE_CACHE_STILL_LIVE')
        evidence['prefix_reset'] = dict(post, success=ok, reset_running_requests=False,
                                        reset_external=False)
    proof = complete(ctx, evidence, ranks, stage=stage)
    return dict(engine=evidence, workers=ranks, proof=proof)
