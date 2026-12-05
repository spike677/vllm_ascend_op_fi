"""Trusted v2 host facade; uses the existing all-rank Runtime lifecycle.

No v1 ProductClient or binding mutation. The deployment owns the HTTP ingress
and real backend drain. Device fences and byte evidence come from Workers.
This facade does not grant registration or install a provider from user input.
"""
from copy import deepcopy
from contextlib import contextmanager
from .external_persistent_runtime import PersistentFaultConfig
from .persistent_ingress import PersistentIngress
from .product_host import ProductClient, released_resources
from .serving_context import require


class PersistentProductClient(ProductClient):
    def __init__(self,executor,config,*,operator,ingress,run_canary,
                 canary_request,control_boundary,timeout=120):
        require(type(config) is PersistentFaultConfig and type(ingress) is PersistentIngress,
                'EXTERNAL_V2_TRUSTED_CONFIG_AND_INGRESS_REQUIRED')
        require(callable(control_boundary),'EXTERNAL_V2_WORKER_BOUNDARY_REQUIRED')
        super().__init__(executor,config,profile=config.mechanism,operator=operator,
                         run_canary=run_canary,drain=lambda:None,timeout=timeout)
        self.ingress=ingress;self.canary_request=deepcopy(canary_request)
        self.control_boundary=control_boundary
        self.model_failure=None;self._failure_identities=None;self._settling_model_failure=False

    def _pause(self):
        snapshot=self.ingress.pause_and_drain(self.identity.owner,timeout=self.timeout)
        # This is a trusted deployment callback, not a flag supplied by a user.
        # Each Worker must verify its own idle runner and complete its stream.
        rows=self.control_boundary(self.identity.owner,snapshot)
        require(type(rows) is list and len(rows)==len(self.members)
                and sorted(r.get('rank',-1) for r in rows)==list(range(len(self.members)))
                and all(r.get('device_readers_complete') is True and r.get('inflight')==0
                        and r.get('owner')==self.identity.owner for r in rows),
                'EXTERNAL_V2_ALL_RANK_DRAIN_UNPROVEN')
        return rows

    def _canary(self):
        with self.ingress.canary_request(self.identity.owner,self.canary_request):
            result=self.run_canary()
        self._pause()
        require(type(result) is list and len(result)==len(self.members),
                'EXTERNAL_V2_CANARY_ALL_RANKS_REQUIRED')
        rows=sorted(result,key=lambda r:r.get('rank',-1))
        require([r.get('rank') for r in rows]==list(range(len(self.members)))
                and all(r.get('all_finite') is True and isinstance(r.get('output'),dict)
                        and r['output'] for r in rows),'EXTERNAL_V2_CANARY_EVIDENCE_REQUIRED')
        return deepcopy(rows)

    def capabilities(self):
        if not self.clients:self.attach()
        # Read Worker-produced identity, not host-inferred qualification.
        rows=self.host._broadcast('demoncat_capabilities')
        require(len(rows)==len(self.members),'EXTERNAL_V2_CAPABILITY_RANKS_REQUIRED')
        result=[]
        for member in self.members:
            matches=[r for r in rows if r.get('status')=='CAPABILITIES' and r.get('worker')==member]
            require(len(matches)==1,'EXTERNAL_V2_CAPABILITY_WORKER_MISMATCH')
            providers=[p for p in matches[0].get('providers',[]) if p.get('mechanism')==self.config.mechanism and p.get('implementation_version')=='2']
            require(len(providers)==1 and isinstance(providers[0].get('product_capability'),dict),'EXTERNAL_V2_PRODUCT_CAPABILITY_UNREVIEWED')
            result.append(deepcopy(providers[0]['product_capability']))
        return result

    def enable(self,scope=None):
        with self._lock:
            require(not (self.model_failure or {}).get('recovery_required'),
                    'PRODUCT_RECOVERY_REQUIRED_ENABLE_REFUSED')
            require(scope in (None,{}, {'mode':'all'}),'EXTERNAL_V2_ALL_REQUESTS_ONLY')
            require(self.clients and not self.bound,'PRODUCT_NEW_ATTACHMENT_REQUIRED')
            if self.recovery and not self.recovery.get('enable_rollback'):
                self._renew_restored_cycle()
            if self.recovery and self.recovery.get('enable_rollback'):
                self._renew_rolled_back_prepare()
            from .persistent_cli_capabilities import NAMES
            # The generic v2 lifecycle also serves unqualified research providers.
            # Only the explicit product catalog advertises formal admission.
            capabilities=self.capabilities() if self.config.mechanism in NAMES else []
            from .recovery_policy import from_ranks,AUTO
            self.recovery_protocol=from_ranks(capabilities) if capabilities else AUTO
            self.registration=None
            if any(r.get('mode')=='PRODUCT_REGISTERED' for r in capabilities):
                ids={r.get('admission_record_sha256') for r in capabilities}
                require(all(r.get('mode')=='PRODUCT_REGISTERED' and (r.get('product_qualified') is True
                    or r.get('environment_status')=='UNVERIFIED_ENVIRONMENT'
                    and r.get('environment_admission',{}).get('technical',{}).get('applicable') is True)
                    for r in capabilities) and len(ids)==1 and None not in ids,
                    'PRODUCT_REGISTRATION_RANK_GROUP_MISMATCH')
                self.registration=ids.pop()
            from .environment_admission import all_rank_environment
            self._environment_admission=all_rank_environment(capabilities)
            self.bound=True
            try:
                self._pause()
                if self.recovery_protocol==AUTO:
                    previous=None
                    for unused in range(6):
                        current=self._canary()
                        if current==previous:break
                        previous=current
                    else:raise RuntimeError('PRODUCT_CANARY_UNSTABLE_IN_SIX')
                    self.baseline=current;self.canary_evidence=dict(before=current,after=None)
                for action in ('prepare','register','check','enable'):self._all(action)
                # Reopen only after every rank committed. No conditional hit
                # invokes a collective; this is the common host control boundary.
                self._failure_identities=None;self.model_failure=None;self.worker_stop=None
                self.enabled=True;self.ingress.resume(self.identity.owner)
                return self.status()
            except Exception:
                self._enable_failure_pending=True
                self._rollback_enable()
                raise

    def _renew_rolled_back_prepare(self):
        """A rejected prepare is one-shot; reuse only the proven released owner."""
        from .host import HostAdapter, WorkerFaultClient
        require(not self.enabled and not self.bound and not self._enable_failure_pending
                and self.recovery.get('resources_zero') is True,
                'PRODUCT_PREVIOUS_CYCLE_RECOVERY_REQUIRED')
        rows=(self.cleanup_evidence or {}).get('enable_rollback',[])
        require(len(rows)==len(self.members) and all(
            r.get('status') in ('DETACHED','NOT_ATTACHED') and r.get('ownership_retained') is False
            for r in rows),'PRODUCT_PREVIOUS_CYCLE_RECOVERY_REQUIRED')
        for client in self.clients:
            state=client.snapshot()
            require(state.get('attachment') is None and state.get('ownership_retained') is False,
                    'PRODUCT_PREVIOUS_CYCLE_OWNERSHIP_RETAINED')
        members=sorted([r['worker'] for r in self.host.discover_workers()],key=lambda r:r['rank'])
        require(members==self.members,'PRODUCT_REOPEN_WORKER_IDENTITY_CHANGED')
        self.clients=[WorkerFaultClient(HostAdapter(self.executor,
            select_worker=lambda c,rows,m=member:m,timeout=self.timeout),self.config,
            _group_identity=self.identity,receipt_mode='latest') for member in self.members]
        self.recovery=None

    def _rollback_enable(self):
        self._pause();rows=[]
        for client in self.clients:
            try:
                state=client.snapshot()
                rows.append(client.detach() if state['attachment'] is not None or state['ownership_retained']
                            else dict(status='NOT_ATTACHED',ownership_retained=False))
            except Exception as error:rows.append(dict(status='CLEANUP_FAILED',reason=str(error)))
        self.cleanup_evidence=dict(enable_rollback=rows)
        require(all(r.get('status') in ('DETACHED','NOT_ATTACHED') and r.get('ownership_retained') is False
                    for r in rows),'EXTERNAL_V2_RECOVERY_REQUIRED_INGRESS_REMAINS_CLOSED')
        self.ingress.release(self.identity.owner)
        self.enabled=self.bound=self._enable_failure_pending=False
        self.recovery=dict(resources_zero=True,enable_rollback=True,canary_exact=None,restored=False)

    def status(self):
        with self._lock:
            try:return self._model_status()
            except Exception as error:
                if not self.enabled or self._settling_model_failure:raise
                # An uncorrelated/missing rank is not a recoverable proof. Close
                # the real ingress before reporting C; keep the first error.
                if self.model_failure is None:
                    self.model_failure=dict(item_status='FAILED',recovery_required=True,
                        classification='C',error=repr(error),ranks=[])
                try:self._pause()
                except Exception as drain_error:
                    self.model_failure.setdefault('drain_error',repr(drain_error))
                return dict(enabled=self.enabled,ranks=[],recovery=deepcopy(self.recovery),
                    model_failure=deepcopy(self.model_failure),readiness=self.readiness(),
                    ingress=self.ingress.snapshot(),product_qualified=False)

    def _model_status(self):
        from .persistent_failure import observed_states,settle
        rows=self._all('query') if self.enabled else []
        from .recovery_policy import MEASURED
        if rows and self.recovery_protocol==MEASURED:
            from .persistent_worker_status import settlement
            stopped=settlement(rows,self.members)
            for unused in range(2):
                if stopped is None or stopped.get('classification')!='PENDING':break
                rows=self._all('query');stopped=settlement(rows,self.members)
            if stopped is not None:
                self.worker_stop=stopped
                if stopped['item_status']=='FAILED':self.model_failure=stopped
                if stopped['recovery_required'] is False:self.enabled=False
                elif stopped['recovery_required'] is True:
                    self.model_failure=stopped
                    self._pause()
        if rows and self.recovery_protocol!=MEASURED and not self._settling_model_failure and not (self.model_failure or {}).get('recovery_required'):
            states=observed_states(rows,self.members)
            if states:
                identities={s['rank']:(s['owner'],s['generation']) for s in states}
                if self._failure_identities is None:
                    require(not any(s['failure'] for s in states),'FAILURE_BASELINE_IDENTITY_NOT_PINNED')
                    self._failure_identities=identities
                require(identities==self._failure_identities,'FAILURE_CONTROL_PROVIDER_IDENTITY_CHANGED')
                if any(s['failure'] for s in states):
                    with self._lock:settle(self,states)
        result = dict(enabled=self.enabled,ranks=rows,recovery=deepcopy(self.recovery),
                    canary=deepcopy(self.canary_evidence),cleanup=deepcopy(self.cleanup_evidence),
                    ingress=self.ingress.snapshot(),model_failure=deepcopy(self.model_failure),
                    readiness=self.readiness(),product_qualified=self.registration is not None,registration_sha256=self.registration)
        from .environment_admission import status_fields
        result.update(status_fields(self))
        return result

    def readiness(self):
        unsafe=(self.model_failure or {}).get('recovery_required') is True
        accepting=self.ingress.snapshot()['accepting']
        return dict(ready=accepting and not unsafe,recovery_required=unsafe,
                    http_status=200 if accepting and not unsafe else 503)

    @contextmanager
    def request(self, request):
        """Trusted serial ingress around submission through response completion.

        Poll only at the common host boundary, outside the active request gate:
        recovery must not wait for the very request that invokes it. Deployment
        must expose this ingress, rather than the private backend, to users.
        """
        with self._lock:
            require(not (self.model_failure or {}).get('recovery_required'),
                    'PRODUCT_RECOVERY_REQUIRED_INFERENCE_REFUSED')
            self.status()
            require(self.readiness()['ready'],'PRODUCT_RECOVERY_REQUIRED_INFERENCE_REFUSED')
            previous_failure=self.model_failure
            submitted=False
            try:
                with self.ingress.request(request):
                    submitted=True
                    yield
            except BaseException as error:
                if not submitted:
                    # Range/admission refusal occurred before backend dispatch.
                    # It is a control-plane refusal, not a model failure.
                    raise
                try:self.status()
                except Exception as control_error:
                    if callable(getattr(error,'add_note',None)):
                        error.add_note('Failure control boundary: '+repr(control_error))
                # A disconnected/failed backend request is not evidence that
                # the engine finished reading. Unless standard recovery has
                # already proved B, quarantine this ingress before rethrowing.
                proved=self.model_failure is not previous_failure and (
                    (self.model_failure or {}).get('item_status')=='FAILED') and (
                    self.model_failure.get('recovery_required') is False
                    and (self.recovery or {}).get('restored') is True)
                if not proved:
                    if not (self.model_failure or {}).get('recovery_required'):
                        self.model_failure=dict(item_status='FAILED',recovery_required=True,
                            classification='C',error=repr(error),ranks=[])
                    try:self._pause()
                    except Exception as drain_error:
                        self.model_failure.setdefault('drain_error',repr(drain_error))
                raise
            else:
                # The context manager above has removed the request token.
                # All-rank recovery can now drain the actual backend safely.
                self.status()

    def disable(self):
        with self._lock:
            if self.enabled and not self._settling_model_failure:
                self.status()
                if self.model_failure is not None:
                    from .recovery_policy import MEASURED
                    # Worker byte restoration does not release the host's
                    # Runtime attachment. Complete the existing disable /
                    # unregister / detach sequence after proven step recovery.
                    if self.recovery_protocol!=MEASURED or self.model_failure.get('recovery_required') is not False:
                        return self.status()
            if self._enable_failure_pending:
                self._rollback_enable();return self.status()
            require(self.bound,'PRODUCT_NEW_ATTACHMENT_REQUIRED')
            self._pause()
            # Any exception retains the closed ingress and existing ownership.
            stopped=self._all('disable');self.enabled=False
            states=[r['response']['provider_state'] for r in stopped]
            require(all(s.get('recovery',{}).get('bytes_restored') is True for s in states),
                    'EXTERNAL_V2_BYTES_NOT_RESTORED')
            self.cleanup_evidence=dict(disable=stopped,unregister=self._all('unregister'),detach=self._all('detach'))
            self._finish_recovery()
            require(self.recovery['restored'],'PRODUCT_RECOVERY_NOT_PROVEN')
            return self.status()

    def _finish_recovery(self):
        from .recovery_policy import AUTO,MEASURED
        same=None
        if self.recovery_protocol==AUTO:
            actual=self._canary();self.canary_evidence['after']=actual
            same=actual==self.baseline
        zero=released_resources(self.cleanup_evidence)
        self.recovery=dict(bytes_restored=True,resources_zero=zero,canary_exact=same,
            restored=zero and (self.recovery_protocol==MEASURED or same is True),
            recovery_protocol=self.recovery_protocol,measurement_required_for_registration=self.recovery_protocol==MEASURED)

    def detach(self):
        with self._lock:
            require(not (self.model_failure or {}).get('recovery_required'),
                    'PRODUCT_RECOVERY_REQUIRED_INGRESS_REMAINS_CLOSED')
            require(not self.enabled and self.recovery and self.recovery.get('restored') is True,
                    'PRODUCT_CONFIRMED_RECOVERY_REQUIRED')
            self.ingress.release(self.identity.owner);self.bound=False
            return dict(status='PRODUCT_DETACHED',recovery=deepcopy(self.recovery))
