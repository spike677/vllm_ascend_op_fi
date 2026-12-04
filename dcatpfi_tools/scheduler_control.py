"""Control-only vLLM pause/wait boundary; inference goes directly to vLLM.

Uses the installed 0.26 pause API. Never aborts requests or clears caches, and
never resumes a pause acquired by somebody else. No proxy traffic counters are
used to claim the real engine is drained.
"""
import threading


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

    def dispatch(self, action, callback, *, safe_refusal):
        if action not in ('enable','disable'):return callback()
        with self.lock:
            try:
                self._pause()
                result=callback()
                code=result.get('exit_code')
                if code==0 or code==4 and safe_refusal():
                    self._resume()
                else:
                    result=dict(result,scheduler_paused=True)
                return result
            except ValueError as exc:
                return dict(schema='demoncat.product.cli.v1',exit_code=4,error=str(exc),
                            scheduler_paused=self.owned)
            except Exception as exc:
                return dict(schema='demoncat.product.cli.v1',exit_code=5,error=str(exc),
                            scheduler_paused=self.owned,pause_uncertain=self.uncertain,
                            recovery_required=True)
