"""Fixed Worker model boundaries around an existing persistent provider.

No tensor transform, failure-injection switch, or operator replay lives here.
The legacy provider still owns installation, leases, restoration and cleanup.
"""
import json
from copy import deepcopy

from .persistent_step_guard import PersistentStepGuard
from .serving_context import require


def tp_exchange(worker):
    import torch.distributed as dist
    from vllm.distributed.parallel_state import get_tp_group
    group = get_tp_group()
    require(group.rank_in_group == worker.rank and group.ranks == list(range(group.world_size)),
            'PERSISTENT_STEP_TP_GROUP_IDENTITY_REQUIRED')
    require(dist.get_world_size(group.cpu_group) == group.world_size,
            'PERSISTENT_STEP_CPU_GROUP_REQUIRED')
    def exchange(row):
        result = [None] * group.world_size
        dist.all_gather_object(result, row, group=group.cpu_group)
        return result
    return list(range(group.world_size)), exchange


class WorkerBoundaryProvider:
    persistent_protocol_version = 2

    def __init__(self, provider, *, ranks, exchange, fence):
        self.provider = provider
        self.region_kind = provider.region_kind
        self.ranks, self.exchange, self.fence = list(ranks), exchange, fence
        self.guard = None
        self.wrapper = None
        self.runner = provider.runner
        self.original = None
        self.provider_execute = None
        self.scope = None
        self.in_step = False
        self.suspended_states=[]
        self.injected_ids=set()
        if hasattr(provider,'context'):
            context=dict(provider.context);deployment_boundary=context['boundary']
            def boundary():
                base=deployment_boundary()
                if not self.in_step:return base
                require(provider.inside==0 and self.guard is not None and self.guard.identities is not None,
                        'PERSISTENT_COMMON_MODEL_BOUNDARY_UNPROVEN')
                self.fence()
                # Exclusion here is the current TP computation, not an HTTP
                # traffic claim. All ranks arrived at the fixed exchange and
                # no rank starts its next computation until recovery completes.
                return dict(base,accepting=False,inflight=0,device_readers_complete=True,
                            drain_scope='TP_MODEL_STEP',step_sequence=self.guard.sequence)
            context['boundary']=boundary;provider.context=context
        if self.region_kind == 'persistent_kv':
            def owner_observation():
                worker = provider.worker
                notice = getattr(worker, '_v2_page_notices', {}).get(provider.current_request)
                require(type(notice) is dict and notice['request_id'] == provider.current_request,
                        'KV_STEP_ACTUAL_REQUEST_NOTICE_REQUIRED')
                require(getattr(worker, '_v2_page_tickets', {}).get(provider.current_request)
                        == notice['request_generation'], 'KV_STEP_PAGE_GENERATION_CHANGED')
                require(sorted(notice['full_attention_layers']) == sorted(n for n,_ in provider.sites),
                        'KV_ENGINE_LAYER_MAPPING_CHANGED')
                return notice
            provider.owner_observation = owner_observation

    def __getattr__(self, name):
        return getattr(self.provider, name)

    def _observe(self):
        state = self.provider.query(**self.scope)
        for row in state.get('readers',[]):
            if type(row)is dict and type(row.get('request_id'))is str:self.injected_ids.add(row['request_id'])
        for row in state.get('events',[]):
            if type(row)is dict and row.get('applied') and type(row.get('request_id'))is str:self.injected_ids.add(row['request_id'])
        failure = state.get('model_failure', {}).get('failure') or state.get('failure')
        return dict(failure=failure, snapshot_bytes=len(json.dumps([state,self.suspended_states], separators=(',', ':')).encode()))

    def _restore_kv(self):
        p = self.provider
        entries = list(p.regions.entries.values())
        p.regions.restore_after_step(**self.scope, requests=dict(getattr(p.worker, '_v2_page_tickets', {})))
        # Keep the existing adapter's per-call evidence, without impersonating a
        # before_free event. The page ticket remains live until the real free.
        for entry in entries:
            if 'before_sha256' in entry:
                from fault_injection.sites.mla28 import fingerprint
                restored = fingerprint(entry['tensor'])
                require(restored == entry['before_sha256'], 'KV_REGION_RESTORE_SHA_MISMATCH')
                entry['event']['restored_sha256'] = restored
        for call in getattr(p, 'call_events', []):
            keys = set(call.get('regions', []))
            if keys and not keys.intersection(p.regions.entries):
                call['restored'] = 1
        p.slot_by_name = {}

    def _recover(self):
        p = self.provider
        require(self.in_step and p.inside == 0, 'PERSISTENT_COMPLETED_MODEL_BOUNDARY_REQUIRED')
        self.fence()
        if self.region_kind == 'persistent_kv':
            self._restore_kv()
        # Remove only our outer wrapper so the existing close sees exactly the
        # method it installed. A foreign replacement is never overwritten.
        require(vars(self.runner).get('execute_model') is self.wrapper,
                'PERSISTENT_STEP_WRAPPER_OWNER_CHANGED')
        if self.provider_execute is None:del self.runner.execute_model
        else:self.runner.execute_model = self.provider_execute
        try:
            state = p.dispatch('clean', {}, **self.scope)
        except Exception:
            if vars(self.runner).get('execute_model') in (self.provider_execute, None):
                self.runner.execute_model = self.wrapper
            raise
        require('execute_model' not in vars(self.runner), 'PERSISTENT_STANDARD_CLEAN_HOOK_REMAINS')
        self.provider_execute=None
        self.fence()
        proof = state.get('recovery', {})
        zero = (state.get('enabled') is False and state.get('registered') is False
                and all(state.get(k) == 0 for k in ('leases', 'persistent_leases', 'owned_hooks', 'inflight')))
        return dict(drained=True, bytes_restored=proof.get('bytes_restored') is True,
                    resources_zero=zero and proof.get('resources_zero') is True)

    def _install(self):
        p = self.provider
        self.provider_execute = vars(self.runner).get('execute_model')
        require(callable(self.provider_execute), 'PERSISTENT_PROVIDER_MODEL_WRAPPER_REQUIRED')
        self.guard = PersistentStepGuard(rank=p.worker.rank, ranks=self.ranks,
            **self.scope, exchange=self.exchange, recover=self._recover, observe=self._observe,resume=self._resume)
        def execute(scheduler, *args, **kwargs):
            ids = list(scheduler.num_scheduled_tokens)
            self.in_step = True
            try:
                active = self.guard.boundary('before', ids)
                # Temporary clean removed all provider hooks. Keep only the
                # coordinator until a new serial request can safely re-arm.
                if self.guard.paused and 'execute_model' not in vars(self.runner):
                    self.runner.execute_model=self.wrapper
                callback = self.provider_execute if active else self.original
                try:
                    result = callback(scheduler, *args, **kwargs)
                except BaseException as exc:
                    # Without a real model result there is no legal fallback.
                    # Do not add a collective on this rank-only error path.
                    self.guard.unrecoverable(ids, exc)
                    raise
                self.fence()
                self.guard.boundary('after', ids)
                return result
            except BaseException:
                # Another rank may have failed recovery after local clean.
                # Keep inference closed on this rank too, until explicit clean.
                if self.guard.recovery_required and 'execute_model' not in vars(self.runner):
                    self.runner.execute_model = self.wrapper
                raise
            finally:
                self.in_step = False
        self.wrapper = execute
        self.runner.execute_model = execute

    def _resume(self):
        require(self.in_step and self.provider.inside==0,'PERSISTENT_COMPLETED_MODEL_BOUNDARY_REQUIRED')
        require(vars(self.runner).get('execute_model') is self.wrapper,'PERSISTENT_STEP_WRAPPER_OWNER_CHANGED')
        self.suspended_states.append(deepcopy(self.provider.query(**self.scope)))
        del self.runner.execute_model
        self.provider_execute=None
        try:
            for action in ('register','check','enable'):
                self.provider.dispatch(action,{},**self.scope)
            self.provider_execute=vars(self.runner).get('execute_model')
            require(callable(self.provider_execute),'PERSISTENT_PROVIDER_MODEL_WRAPPER_REQUIRED')
            return True
        finally:
            # Preserve an installed provider wrapper for normal cleanup even
            # when enable failed partway through installation.
            current=vars(self.runner).get('execute_model')
            if callable(current):self.provider_execute=current
            self.runner.execute_model=self.wrapper

    def dispatch(self, action, settings, *, owner, generation):
        scope = dict(owner=owner, generation=generation)
        if self.scope is not None:
            require(scope == self.scope, 'PERSISTENT_STEP_SCOPE_CHANGED')
        if action == 'prepare':
            self.scope = scope
        if action == 'enable':
            require('execute_model' not in vars(self.runner), 'PERSISTENT_STEP_RUNNER_ALREADY_OWNED')
            self.original = self.runner.execute_model
        if action in ('disable', 'unregister', 'clean', 'abort', 'recover') and self.wrapper is not None:
            current = vars(self.runner).get('execute_model')
            if current is self.wrapper:
                if self.provider.enabled:
                    self.runner.execute_model = self.provider_execute
                else:
                    del self.runner.execute_model
            else:
                require(current is None, 'PERSISTENT_STEP_WRAPPER_OWNER_CHANGED')
        result = self.provider.dispatch(action, settings, **scope)
        if action == 'enable':
            self._install()
        return self._decorate(result)

    def _decorate(self, result):
        if self.guard is not None:
            result['worker_boundary'] = self.guard.snapshot()
            result['recovery_required'] = self.guard.recovery_required
            result['affected_request_ids'] = self.guard.snapshot()['affected_request_ids']
            result['suspended_segments']=deepcopy(self.suspended_states)
            result['injected_request_count']=len(self.injected_ids)
        return result

    def query(self, *, owner, generation):
        require(dict(owner=owner, generation=generation) == self.scope, 'PERSISTENT_STEP_SCOPE_CHANGED')
        return self._decorate(self.provider.query(owner=owner, generation=generation))


def wrap(provider):
    import torch
    ranks, exchange = tp_exchange(provider.worker)
    return WorkerBoundaryProvider(provider, ranks=ranks, exchange=exchange,
                                  fence=lambda: torch.npu.current_stream().synchronize())
