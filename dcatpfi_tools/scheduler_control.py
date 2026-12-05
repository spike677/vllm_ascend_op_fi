"""Control-only vLLM pause/wait boundary; inference goes directly to vLLM.

Uses the installed 0.26 pause API. Never aborts requests or clears caches, and
never resumes a pause acquired by somebody else. No proxy traffic counters are
used to claim the real engine is drained.
"""
import threading


class DeploymentControlRefused(ValueError):
    """Preserve rank replies; no inference from formatted exception strings."""
    def __init__(self,action,rows,tp):
        import json
        super().__init__('DEPLOYMENT_CONTROL_REFUSED:'+json.dumps(rows))
        self.action=action;self.rows=rows
        valid=(type(rows)is list and all(type(r)is dict for r in rows)
               and sorted(r.get('rank',-1) for r in rows)==list(range(tp)))
        # select() calls idle(): lease, tenant, binding and KV ownership checks
        # precede the observer guard. Success also carries these zero counters.
        self.prewrite_idle_proven=bool(action=='select' and valid and all(
            (r.get('status')=='REFUSED' and r.get('reason')=='SUITE_PREVIOUS_OBSERVER_OR_WRAPPER_REMAINS')
            or all(type(r.get(k))is int and r[k]==0 for k in ('leases','owners','bindings','wrappers')) for r in rows))


class SchedulerControl:
    def __init__(self, executor):
        self.executor=executor
        self.lock=threading.RLock()
        self.owned=False
        self.uncertain=False
        self.events=[]

    def _paused(self):
        reply=self.executor.get('/is_paused')
        if type(reply)is not dict or type(reply.get('is_paused'))is not bool:
            raise RuntimeError('VLLM_SCHEDULER_STATE_UNPROVEN')
        return reply['is_paused']

    def _pause(self):
        if self.owned:
            if not self._paused():raise RuntimeError('VLLM_OWNED_PAUSE_LOST')
            return
        if self.uncertain:raise RuntimeError('VLLM_PAUSE_RESULT_UNCERTAIN_CHECK_SERVICE')
        if self._paused():raise ValueError('VLLM_ALREADY_PAUSED_BY_OTHER_CONTROLLER')
        self.uncertain=True
        reply=self.executor.post('/pause?mode=wait&clear_cache=false',{})
        if reply.get('status')!='paused' or not self._paused():
            raise RuntimeError('VLLM_PAUSE_DRAIN_UNPROVEN')
        self.owned=True;self.uncertain=False
        self.events.append(dict(action='pause',mode='wait',clear_cache=False))

    def _resume(self):
        if not self.owned or not self._paused():raise RuntimeError('VLLM_RESUME_OWNERSHIP_UNPROVEN')
        reply=self.executor.post('/resume',{})
        if reply.get('status')!='resumed' or self._paused():raise RuntimeError('VLLM_RESUME_UNPROVEN')
        self.owned=False
        self.events.append(dict(action='resume'))

    def unchanged_refusal(self, error, *, verified=True):
        """A rejected preflight/duplicate never enters the mutating callback."""
        try:
            paused=self._paused()
            return dict(schema='demoncat.product.cli.v1',exit_code=4,error=str(error),
                        state_unchanged=True,service_healthy=verified and not paused,
                        scheduler_paused=paused,control_stage='BEFORE_MUTATING_CALLBACK')
        except Exception as failure:
            return dict(schema='demoncat.product.cli.v1',exit_code=5,error=str(error),
                        state_unchanged=True,service_healthy=False,pause_uncertain=True,
                        recovery_required=True,scheduler_error=str(failure))

    def dispatch(self, action, callback, *, safe_refusal, preflight=None):
        if action not in ('enable','disable'):return callback()
        with self.lock:
            # Selection changes only the inactive target context. Refusing it
            # must not acquire a scheduler pause or enter provider lifecycle.
            if preflight is not None:
                try:preflight()
                except Exception as exc:return self.unchanged_refusal(exc,verified=getattr(exc,'prewrite_idle_proven',False))
            result=None
            try:
                self._pause()
                result=callback()
            except ValueError as exc:
                result=dict(schema='demoncat.product.cli.v1',exit_code=4,error=str(exc))
            except Exception as exc:
                result=dict(schema='demoncat.product.cli.v1',exit_code=5,error=str(exc),recovery_required=True)
            code=result.get('exit_code')
            proof=False
            if self.owned and not self.uncertain:
                try:
                    proof=True if code==0 else safe_refusal()
                    if proof:
                        self._resume()
                        result=dict(result,scheduler_paused=False,service_healthy=True)
                        if code:
                            result['recovery_required']=False
                            if isinstance(proof,dict):
                                result['scheduler_recovery_proof']=proof
                                result['state_unchanged']=proof.get('state_unchanged') is True
                        return result
                except Exception as exc:
                    result=dict(result,exit_code=5,first_control_error=result.get('error'),
                                scheduler_error=str(exc),recovery_required=True)
            # An uncertain pause/unknown rank is not a completed restoration.
            try:paused=self._paused()
            except Exception:paused=None
            return dict(result,scheduler_paused=paused,pause_uncertain=self.uncertain or paused is None,
                        service_healthy=False,recovery_required=paused is not False or self.uncertain)
