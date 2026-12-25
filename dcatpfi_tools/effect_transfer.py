"""Read-only observation of the existing Runner transfer lifecycle."""
import inspect
import hashlib
from .effect_distribution import require


def _label(x):
    if x is None:
        return None
    return type(x).__name__


def _loaded(connector,depth=0):
    child=getattr(connector,'connector_worker',None)
    out=dict(connector=_label(connector),worker=_label(child))
    # Record what the engine actually constructed. Do not infer Pull/Push
    # or a remote hit from a role or an enabled feature.
    if depth<2:
        nested=getattr(connector,'_connectors',None)
        if isinstance(nested,(tuple,list)):
            out['children']=[_loaded(item,depth+1) for item in nested]
    return out


def _config(cfg):
    def info(item,key,default=None):
        return item.get(key,default) if isinstance(item,dict) else getattr(item,key,default)
    args=info(cfg,'kv_connector_extra_config') or {}
    if not isinstance(args,dict):
        args={}
    # Never serialize connector kwargs, endpoints, identifiers or credentials.
    fields=('use_layerwise','enable_lookup','save_decode_cache','consumer_is_to_load',
            'consumer_is_to_put','load_async','need_truncate','use_gva')
    out={'connector':info(cfg,'kv_connector'),'role':info(cfg,'kv_role')}
    out.update({k:args[k] for k in fields if type(args.get(k)) is bool})
    if str(args.get('backend','')).lower()=='mooncake':
        out['backend']='mooncake'
    if out['connector'] in ('MultiConnector','AscendMultiConnector'):
        out['children']=[_config(c) for c in args.get('connectors',())]
    return out


class Transfers:
    """Track native completion without polling on behalf of the engine."""
    def __init__(self,hook,cfg):
        self.hook=hook
        self.config=_config(cfg)
        self.adapter=a=getattr(hook.runner,'kv_connector',None)
        self.connector=getattr(a,'kv_connector',None)
        self.open=False
        self.deferred=False
        self.completed=0
        self.errors=0
        self.sent=self.received=self.failed=0
        self.receivers={}
        self.unlisted=0
        self.collect_native=callable(getattr(a,'_get_transfer_results',None))
        self.in_poll=0
        # No half-installed observers. If this ABI cannot expose a matched
        # start/end pair, leave its methods untouched and report unknown.
        self.observed=False
        self.missing='connector'
        if a is None or self.connector is None:
            return
        self.missing='forward_boundary'
        if not (hasattr(a,'__dict__') and
                all(callable(getattr(a,key,None)) for key in ('pre_forward','post_forward'))):
            return
        try:
            self.post_sig=inspect.signature(a.post_forward)
        except (TypeError,ValueError):
            return
        defer='defer_finalize' in self.post_sig.parameters
        if defer and not callable(getattr(a,'finalize_step',None)):
            self.missing='finalize_step'
            return
        self.observed=True
        self.missing=None
        # Newer adapters drain native results into a queue even outside a
        # forward. Observe their one existing read, never perform a second one.
        if self.collect_native:
            hook.observe(a,'_get_transfer_results',self.collect)
        hook.observe(a,'pre_forward',self.start)
        hook.observe(a,'post_forward',self.post)
        if defer:
            hook.observe(a,'finalize_step',self.finish)

    def same(self):
        if not self.observed:
            return True
        return (getattr(self.hook.runner,'kv_connector',None) is self.adapter and
                getattr(self.adapter,'kv_connector',None) is self.connector)

    def busy(self):
        if not self.observed:
            return None
        a=self.adapter
        return (self.open or self.deferred or self.in_poll>0 or getattr(a,'_pending_load_kwargs',None) is not None
                or bool(getattr(a,'_has_pending_transfers',False))
                or bool(getattr(a,'_held_results',()))
                or getattr(a,'_last_taken',0)<getattr(a,'_last_taker',0))

    def check_idle(self):
        if not self.observed:
            return
        require(self.same(),'EFFECT_CONNECTOR_DRIFT')
        require(getattr(self.adapter,'_poll_error',None) is None,'EFFECT_TRANSFER_ERROR')
        require(not self.busy(),'EFFECT_TRANSFER_PENDING')

    def report(self):
        return dict(config=self.config,adapter=_label(self.adapter),worker=_label(self.connector),
                    lifecycle='observed' if self.observed and self.completed else 'unverified',
                    missing=self.missing,finalized_steps=self.completed,deferred=self.deferred,
                    pending=self.busy(),errors=self.errors,
                    finished_receiving=self.received,finished_sending=self.sent,
                    failed_receiving=self.failed,
                    loaded=_loaded(self.connector),completion_ids=dict(self.receivers),
                    unlisted_completions=self.unlisted,remote_read_verified=False)

    def record(self,result):
        received=getattr(result,'finished_recving',None) or ()
        self.received+=len(received)
        self.sent+=len(getattr(result,'finished_sending',None) or ())
        self.failed+=len(getattr(result,'failed_recving',None) or ())
        for name in received:
            if not isinstance(name,str):
                self.unlisted+=1
                continue
            key=hashlib.sha256(name.encode()).hexdigest()[:24]
            if key not in self.receivers and len(self.receivers)>=16:
                self.unlisted+=1
            else:
                self.receivers[key]=self.receivers.get(key,0)+1

    def collect(self,base,*args,**kwargs):
        with self.hook.lock:
            self.in_poll+=1
        try:
            result=base(*args,**kwargs)
            with self.hook.lock:
                try:
                    self.record(result)
                except Exception:
                    self.errors+=1
                    # The diagnostic payload does not control sampling.
            return result
        finally:
            with self.hook.lock:
                self.in_poll-=1

    def start(self,base,*args,**kwargs):
        with self.hook.lock:
            if self.hook.bound():
                self.open=True
        return base(*args,**kwargs)

    def post(self,base,*args,**kwargs):
        result=base(*args,**kwargs)
        with self.hook.lock:
            if not self.open:
                return result
            try:
                defer=self.post_sig.bind(*args,**kwargs).arguments.get('defer_finalize',False)
                if defer:
                    self.deferred=True
                elif result is not None:
                    self.completed+=1
            except Exception:
                # We cannot prove this call released the adapter.
                self.errors+=1
                self.hook.reason='EFFECT_TRANSFER_OBSERVATION'
                return result
            self.open=False
            if not self.collect_native:
                try:
                    self.record(result)
                except Exception:
                    self.errors+=1
        return result

    def finish(self,base,*args,**kwargs):
        result=base(*args,**kwargs)
        with self.hook.lock:
            if self.deferred:
                self.deferred=False
                self.completed+=1
        return result
