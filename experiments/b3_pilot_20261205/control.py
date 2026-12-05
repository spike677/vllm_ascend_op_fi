"""Serial pilot ingress and TP-consistent control; no catalogue generation."""
import asyncio
import hashlib
import json
import time
from .recipes import recipe


def install_engine_kv_barrier():
    """Opt-in process-local wrapper; existing source-pinned release protocol."""
    import os
    if os.environ.get('DCAT_B3_KV_ENGINE') != '1':
        return
    from functools import wraps
    from vllm.v1.engine.core import EngineCore
    from demoncat.runtime.vllm_ascend.worker_extension.persistent_kv_release import KVReleaseBarrier
    original = EngineCore.step
    if getattr(original, '_b3_kv_barrier', False):
        return

    class Barrier(KVReleaseBarrier):
        def before_execute(self, output):
            self.step_counts = dict(output.num_scheduled_tokens)
            return super().before_execute(output)

    @wraps(original)
    def step(engine, *args, **kwargs):
        if not hasattr(engine, '_b3_kv_barrier'):
            selected, layers, sizes = [], [], {}
            for i, group in enumerate(engine.scheduler.kv_cache_config.kv_cache_groups):
                spec = group.kv_cache_spec
                specs = list(spec.kv_cache_specs.values()) if type(spec).__name__ == 'UniformTypeKVCacheSpecs' else [spec]
                if specs and all(type(s).__name__ == 'FullAttentionSpec' for s in specs):
                    if len({s.block_size for s in specs}) != 1:
                        raise ValueError('B3_KV_GROUP_BLOCK_SIZE_MISMATCH')
                    selected.append(i);layers.extend(group.layer_names);sizes[i] = specs[0].block_size
            if len(selected) != 1:
                raise ValueError('B3_KV_SINGLE_FULL_ATTENTION_GROUP_REQUIRED')
            gid = selected[0]
            def notify(action, payload):
                count = barrier.step_counts[payload['request_id']] if action == 'before_execute' else 0
                request = engine.scheduler.requests.get(payload['request_id'])
                end = request.num_computed_tokens if request is not None else 0
                enriched = dict(payload, full_attention_layers=layers, group_id=gid,
                    allocation_block_size=sizes[gid], token_start=end-count, token_count=count)
                return engine.model_executor.collective_rpc('demoncat_b3_page', timeout=120, args=(action,enriched))
            barrier = Barrier(engine,notify=notify,world_size=engine.vllm_config.parallel_config.tensor_parallel_size,
                              group_ids=tuple(selected))
            barrier.install();engine._b3_kv_barrier=barrier
        return original(engine,*args,**kwargs)
    step._b3_kv_barrier=True
    EngineCore.step=step


def checked(rows):
    if not isinstance(rows, list) or sorted(r.get('rank', -1) for r in rows) != [0, 1]:
        raise RuntimeError('B3_CONTROL_RANK_SET')
    return all(r.get('ok') is True for r in rows)


class PilotControl:
    def __init__(self, rpc, pause, resume):
        self.rpc, self.pause, self.resume = rpc, pause, resume
        self.lock = asyncio.Lock()
        self.active = None
        self.owner = None
        self.generation = 0
        self.quarantined = False
        self.owned_pause = False
        self.baselines = set()
        self.catalogue = None
        self.configure_seconds = None

    async def bootstrap(self):
        if self.catalogue is None:
            start = time.monotonic()
            rows = await self.rpc('bootstrap', {})
            if not checked(rows):
                raise RuntimeError('B3_BATCH_CONFIGURE_FAILED')
            self.catalogue = rows
            self.configure_seconds = time.monotonic() - start
        return dict(exit_code=0, ranks=self.catalogue,
                    configure_seconds=self.configure_seconds, configured_once=True)

    async def command(self, action, payload):
        async with self.lock:
            start = time.monotonic()
            if action in ('bootstrap', 'list'):
                return await self.bootstrap()
            if action == 'inspect':
                await self.bootstrap()
                name = payload.get('name')
                rows = []
                for response in self.catalogue:
                    value = response['value']['recipes'].get(name)
                    rows.append(dict(rank=response['rank'], ok=value is not None,
                                     value=value, code=None if value is not None else 'B3_UNKNOWN_RECIPE'))
                return dict(exit_code=0 if checked(rows) else 4, ranks=rows,
                            elapsed_seconds=time.monotonic()-start, source='BOOTSTRAP_CACHE')
            if action not in ('enable', 'clean'):
                rows = await self.rpc(action, payload)
                return dict(exit_code=0 if checked(rows) else 4, ranks=rows,
                            elapsed_seconds=time.monotonic() - start)
            if self.quarantined:
                return dict(exit_code=5, code='B3_SERVICE_ISOLATED_RESTART_REQUIRED', recovery_required=True)
            if action == 'enable':
                if self.active is not None:
                    return dict(exit_code=4, code='B3_ALREADY_ENABLED', state_unchanged=True, service_healthy=True)
                try:
                    definition, digest = recipe(payload['name'])
                except (ValueError, KeyError) as exc:
                    return dict(exit_code=4, code=str(exc), state_unchanged=True, service_healthy=True)
                self.generation += 1
                owner = payload.get('owner', 'b3-pilot')
                request = dict(name=payload['name'], owner=owner, generation=self.generation)
            else:
                if self.active is None:
                    return dict(exit_code=4, code='B3_NOT_ENABLED', state_unchanged=True, service_healthy=True)
                definition, digest = self.active
                owner = self.owner
                request = dict(owner=owner, generation=self.generation)
            persistent = definition['kind'] in ('weight', 'kv')
            try:
                if persistent:
                    await self.pause()  # Refuses someone else's existing pause.
                    self.owned_pause = True
                rows = await self.rpc(action, request)
                good = checked(rows)
                if not good and action == 'enable':
                    rollback = await self.rpc('rollback_if_owner', request)
                    if not checked(rollback) or any(r['value'].get('recovery_required') for r in rollback):
                        raise RuntimeError('B3_PARTIAL_ENABLE_ROLLBACK_UNPROVEN')
                elif not good:
                    raise RuntimeError('B3_CLEAN_UNPROVEN')
                if self.owned_pause:
                    await self.resume()
                    self.owned_pause = False
                if good:
                    self.active, self.owner = ((definition, digest), owner) if action == 'enable' else (None, None)
                return dict(exit_code=0 if good else 4, ranks=rows,
                            elapsed_seconds=time.monotonic() - start,
                            service_healthy=True, scheduler_paused=False)
            except Exception as exc:
                self.quarantined = True
                # The API stops admitting traffic AND every reachable Worker
                # blocks its next execute_model. Keep an owned pause in place.
                try:
                    await self.rpc('quarantine', dict(reason=str(exc)))
                except Exception:
                    pass
                return dict(exit_code=5, code=str(exc), recovery_required=True,
                            scheduler_paused=self.owned_pause, next_action='restart_dedicated_service',
                            elapsed_seconds=time.monotonic() - start)

    def nonfinite(self, body, evidence, status, *, request_id, baseline_key):
        if not checked(evidence) or not checked(status):
            raise RuntimeError('B3_RESULT_EVIDENCE_INCOMPLETE')
        ranks = []
        for response in evidence:
            rank = response['rank']
            requests = response['value']['requests']
            selected = [steps for rid, steps in requests.items() if rid.startswith('cmpl-' + request_id)]
            if len(selected) != 1:
                raise RuntimeError('B3_RESULT_REQUEST_JOIN_UNPROVEN')
            steps = selected[0]
            row = dict(rank=rank, request_id=request_id,
                       **{k: sum(s[k] for s in steps) for k in ('nan', 'posinf', 'neginf')})
            row['evidence_sha256'] = hashlib.sha256(json.dumps(response, sort_keys=True).encode()).hexdigest()
            ranks.append(row)
        found = sum(r[k] for r in ranks for k in ('nan', 'posinf', 'neginf'))
        if not found:
            json.dumps(body, allow_nan=False)
            if self.active is None:
                self.baselines.add(baseline_key)
            return body
        if self.active is None or baseline_key not in self.baselines:
            raise RuntimeError('B3_NONFINITE_ATTRIBUTION_UNPROVEN')
        if any(not any(t['applied'] > 0 for t in r['value']['targets']) for r in status):
            raise RuntimeError('B3_NONFINITE_INJECTION_NOT_OBSERVED')
        return dict(object='dcatpfi.fault_result', status='NONFINITE_RESULT', request_id=request_id,
                    choices=[], fault=dict(code='INJECTED_NONFINITE_LOGITS', injection_attribution='PROVEN',
                    recipe_sha256=self.active[1], ranks=ranks))
