"""One instance-level hook pair, two native sampling contexts."""
import functools
from dataclasses import replace
import hashlib
import threading
from collections import Counter

from .effect_distribution import Distribution, HISTORY, FINITE, NAMES, Row, require
from . import effect_target
from .effects.rows import _host, _v1, _v2
from .effects.runtime import RuntimeBridge


def _with_stops(row,params,eos,width,generated):
    # The runner owns the resolved stop set. Protect its columns throughout,
    # and only consider active termination after the native minimum length.
    direct=set(getattr(params,'stop_token_ids',None) or ())
    all_ids=set(getattr(params,'all_stop_token_ids',None) or ())
    configured={i for i in (getattr(params,'eos_token_id',None),) if i is not None}
    reserved=direct|all_ids|configured|set(eos)
    require(all(type(k) is int and k>=0 for k in reserved),'EFFECT_STOP_ID')
    reserved={k for k in reserved if k<width}
    active=direct & reserved if getattr(params,'ignore_eos',False) else reserved
    minimum=getattr(params,'min_tokens',0) or 0
    require(type(minimum) is int and minimum>=0,'EFFECT_MIN_TOKENS')
    limit=getattr(params,'max_tokens',None)
    left=max(0,limit-generated) if type(limit) is int and limit>=0 else None
    return replace(row, reserved=tuple(sorted(reserved)),
                   termination=tuple(sorted(active)) if generated>=minimum else (),
                   temperature=getattr(params,'temperature',None), remaining=left,
                   repetition_penalty=getattr(params,'repetition_penalty',1.))


def _wrap(callback, base):
    @functools.wraps(base)
    def wrapper(*args, **kwargs):
        return callback(base, *args, **kwargs)
    return wrapper


class Sampling:
    """Wrap the existing object. Callback errors never retry native sampling."""
    factory=Distribution

    def __init__(self,runner,tokenizer,width,eos,seed,name,level,cache=None,*,spec=None,scope='generation',reasoning=None):
        self.runtime = runtime = RuntimeBridge(runner, finite=name in FINITE or spec is not None, spec=spec)
        self.runner, self.sampler, self.seed = runner, runtime.sampler, seed
        self.kind, self.target, self.steps = runtime.kind, runtime.target, runtime.steps
        require(scope!='body' or self.target,'EFFECT_BODY_UNAVAILABLE')
        opts={'scope':scope,'reasoning':reasoning} if name in FINITE else {}
        self.algorithm = self.factory(self.kind,name,level,tokenizer,width,eos,cache,**opts)
        self.active_sampler=self.sampler
        self.lock = threading.RLock()
        self.local = threading.local()
        self.tail = {}
        self.counts = Counter()
        self.reason = None
        self.pending = 0
        self.stopped = False
        self.transfer = None
        self.hooks = []
        self.methods = [(runtime.step, self._frame),
                        (runtime.score, self._target_call if self.target else self._sample)]
        if self.kind == 'MRv2':
            self.methods.append((runtime.add, self._on_add))
        if self.steps:
            self.methods.append((runtime.verify, self._verification))
        if self.target and runtime.sharder is not None:
            self.methods.append((runtime.shard, self._shard))

        self.stop_slots={}
        self.follow={}
        self.han=name==NAMES[2]
        self.guard=self._request_guard
        self.axis=hashlib.sha256()
        self.positions=effect_target.Positions() if self.target else None
        self.max_local=0

    def _failure(self,exc):
        code=str(exc)
        self.reason = self.reason or (code if code.startswith('EFFECT_') else type(exc).__name__)

    def resume_pair(self,slot,owner,row):
        """A local return is provisional until the native next input agrees."""
        pending=self.follow.pop(slot,None)
        if not pending or row is None or not row.can_score or not row.tail:
            return row
        lifetime,key,position,expected,retry=pending
        if (lifetime is owner and key==row.request and row.position==position and
                tuple(row.tail[-len(expected):])==expected):
            return replace(row,retry=retry,follow=None if retry else expected[-1])
        return row

    def remember_pair(self,slot,owner,kept):
        """One provisional action after the last native return, never a draft suffix."""
        self.follow.pop(slot,None)
        if owner is None or not kept:
            return
        missed=False
        for row,token,mark in kept:
            if (row is None or not row.can_score or token in row.reserved or
                    token not in self.algorithm.usable):
                missed=False
                continue
            prefix=token in self.algorithm.pairs
            if (prefix or token in self.algorithm.rare or
                    (row.tail and (row.tail[-1],token) in self.algorithm.rare)):
                missed=False
            elif mark and mark[0]:
                # No retry chain. A failed follow-up may only try a whole
                # character, and only from a subsequent complete boundary.
                missed=not row.retry
        row,token,mark=kept[-1]
        if row is None or not row.can_score or row.remaining is None or row.remaining<2:
            return
        start=(token in self.algorithm.pairs and mark and token in mark[7:] and
               not (row.tail and row.tail[-1] in self.algorithm.pairs))
        if start or (missed and self.algorithm.pool_ids):
            self.follow[slot]=(owner,row.request,row.position+1,(*row.tail,token)[-HISTORY:],not start)

    def _shard(self,base,*args,**kw):
        result=base(*args,**kw)
        frame=getattr(self.local,'frame',None)
        if frame is not None and not self.reason:
            try:
                global_batch=frame['batch']
                names=dict(zip(map(int,global_batch.idx_mapping_np),global_batch.req_ids,strict=True))
                local=tuple(map(int,result[0].idx_mapping_np))
                require(frame['local'] is None and len(set(local))==len(local)
                        and tuple(names[k] for k in local)==tuple(result[0].req_ids),'EFFECT_SHARD')
                if self.steps:
                    effect_target.shard_owner(self,global_batch,local)
                    if hasattr(result[0],'cu_num_logits_np'):
                        effect_target.spans(result[0], self.steps, adaptive=self.runtime.adaptive,
                                            global_spans=frame['spans'])
                    frame['needs_verify']=any(frame['spans'][s]>1 for s in local)
                frame['local']=local
            except Exception as exc:
                self._failure(exc)
        return result

    def _verification(self,base,*args,**kw):
        # A chunk can include ordinary rows as well as proposal rows.
        # Do not wrap the draft sampler or change the native verification result.
        frame=getattr(self.local,'frame',None)
        if frame is None or self.reason:
            return base(*args,**kw)
        try:
            require(frame['local'] is not None and frame.get('verification') is None,
                    'EFFECT_VERIFY_CONTEXT')
            frame['verification']=self.runtime.verify.bind(*args,**kw).arguments
            frame['applied']=False
        except Exception as exc:
            self._failure(exc)
            return base(*args,**kw)
        try:
            result=base(*args,**kw)
            if not frame['applied']:
                self._failure(ValueError('EFFECT_VERIFY_BYPASSED'))
            elif not (isinstance(result,tuple) and len(result)==3
                      and result[0] is frame.get('processed')):
                self._failure(ValueError('EFFECT_VERIFY_RESULT'))
            return result
        finally:
            frame.pop('verification',None)
            frame.pop('processed',None)

    def _target_call(self,base,*args,**kw):
        frame=getattr(self.local,'frame',None)
        if frame is None or self.reason:
            return base(*args,**kw)
        try:
            call=self.runtime.score.bind(*args,**kw)
            params=call.arguments
            if not len(params['idx_mapping_np']) and params['logits'].shape[0]==0:
                require(frame['local']==(), 'EFFECT_EMPTY_CHUNK')
                rows,groups=[],[]
            else:
                rows,groups=effect_target.expand(self,frame['batch'],params,frame['seen'])
            touched={g[0] for g in groups}
            require(frame['local'] is not None and touched<=set(frame['local']), 'EFFECT_SHARD')
            marks={}
            copy,_,_=self.algorithm.apply(params['logits'],rows,detail=marks)
            if rows:
                frame['blocks'].append((rows,groups,marks))
            frame['seen'].update(touched)
            params['logits']=copy
        except Exception as exc:
            self._failure(exc)
            return base(*args,**kw)
        processed=base(*call.args,**call.kwargs)
        if 'verification' in frame:
            frame['processed']=processed
        return processed

    def _target_frame(self,base,batch,args,kw):
        try:
            drafts=int(batch.num_draft_tokens)
            if drafts and not self.steps:
                self.counts['unsupported_draft']+=1
                self._failure(ValueError('EFFECT_DECODING_MODE'))
            slots=tuple(map(int,batch.idx_mapping_np))
            require(len(set(slots))==len(slots)==len(batch.req_ids),'EFFECT_OWNER')
            spans=(effect_target.spans(batch,self.steps,adaptive=self.runtime.adaptive)
                   if self.steps else dict.fromkeys(slots,1))
            # Every TP replica observes committed history before local ownership changes.
            history=effect_target.committed(self,batch,slots) if not self.reason else None
            self.local.frame=dict(batch=batch,blocks=[],seen=set(),spans=spans,committed=history,
                                  needs_verify=any(w>1 for w in spans.values()),
                                  local=slots if self.runtime.sharder is None else None)
        except Exception as exc:
            self._failure(exc)
            self.local.frame=None
        result=base(*args,**kw)
        if not self.reason:
            try:
                frame=self.local.frame
                if self.follow:
                    # Do not carry a ticket through migration to a different TP owner.
                    for slot in set(slots).difference(frame['local'] or ()):
                        self.follow.pop(slot,None)
                if frame['blocks']:
                    effect_target.reconcile(self,batch,frame['blocks'],result)
                elif frame['local']==():
                    self.counts['empty_shard']+=1
                else:
                    self.counts['no_sample_call']+=1
                    self._failure(ValueError('EFFECT_TARGET_BYPASSED'))
            except Exception as exc:
                self._failure(exc)
        return result

    def _on_add(self,base,*args,**kwargs):
        # Keep at most one entry per runner slot. Only requests registered
        # during this session can be paired with their sampling parameters.
        result=base(*args,**kwargs)
        with self.lock:
            if not self.stopped and self.bound():
                try:
                    a=self.runtime.add.bind(*args,**kwargs).arguments
                    slot=int(a['req_idx'])
                    owner=self.runtime.req_states.index_to_req_id[slot]
                    # Do not retain complete request objects after they finish.
                    from types import SimpleNamespace
                    p=a['sampling_params']
                    self.follow.pop(slot,None)
                    if self.target:
                        self.algorithm.channels.forget(slot)
                        self.positions.register(owner)
                    self.stop_slots[slot]=(owner,SimpleNamespace(
                        temperature=getattr(p,'temperature',None),max_tokens=getattr(p,'max_tokens',None),
                        repetition_penalty=getattr(p,'repetition_penalty',1.),
                        stop_token_ids=tuple(getattr(p,'stop_token_ids',None) or ()),
                        all_stop_token_ids=tuple(getattr(p,'all_stop_token_ids',None) or ()),
                        eos_token_id=getattr(p,'eos_token_id',None),
                        ignore_eos=getattr(p,'ignore_eos',False),min_tokens=getattr(p,'min_tokens',0)))
                except Exception:
                    self.reason='EFFECT_STOP_OWNER'
        return result

    def _request_guard(self,row,source,generated):
        if self.kind=='MRv2':
            entry=self.stop_slots.get(source)
            source=entry[1] if entry and entry[0]==row.request else None
        if source is None:
            self.counts['unknown_stop_policy']+=1
            return None
        return _with_stops(row,source,self.algorithm.eos,self.algorithm.width,generated)

    def record_rows(self,rows):
        # A bounded digest distinguishes replicated sampling from local
        # shards without retaining request IDs or transferring logits.
        valid=[r for r in rows if r is not None]
        if not valid:
            return
        self.max_local=max(self.max_local,len(valid))
        modes=set()
        for r in valid:
            mode=('unknown' if r.temperature is None else
                  'greedy' if r.temperature==0 else 'random')
            modes.add(mode)
            self.counts[mode+'_rows']+=1
            self.axis.update(repr((r.request,r.position,r.seed,mode)).encode()+b'\n')
        if {'greedy','random'}<=modes:
            self.counts['mixed_calls']+=1

    def sampling_report(self):
        observed='incompatible' if self.reason else (
            'observed' if self.counts['verify_requests'] else 'unverified')
        return dict(axis_sha256=self.axis.hexdigest(),max_local_rows=self.max_local,
                    **({'verification':observed,'draft_method':self.runtime.draft_method,
                        'draft_cache_sharded':self.runtime.mapped, 'verification_mode':self.runtime.mode,
                        'adaptive_verification':self.runtime.adaptive}
                       if self.steps else {}),
                    batch_sharder=self.runtime.sharder is not None,
                    target='apply_sampling_params' if self.target else 'sample',
                    **({'positions':self.positions.report(), 'channel_policy':self.algorithm.channels.describe()} if self.positions else {}),
                    draft_steps=self.steps,counts_at='runner_return' if self.target else 'decision')

    def bound(self):
        return (len(self.hooks) == len(self.methods) and self.runtime.same(self.active_sampler)
                and (self.transfer is None or self.transfer.same())
                and all(method.owns(wrapper) for method, wrapper in self.hooks))

    def _frame(self,base,*args,**kw):
        with self.lock:
            # A frame admitted before the fence can finish as a unit.
            # New frames, including ones during deferred KV completion,
            # remain entirely native. The transfer observer stays attached.
            bound = not self.stopped and self.bound()
            if bound:
                self.pending+=1
        if not bound:
            return base(*args,**kw)
        prior = getattr(self.local,'frame',None)
        try:
            values = self.runtime.step.bind(*args,**kw)
            values.apply_defaults()
            a = values.arguments
            batch = a.get('input_batch')
            if self.target:
                if prior is not None:
                    self._failure(ValueError('EFFECT_NESTED_TARGET'))
                    self.local.frame=None
                    return base(*args,**kw)
                return self._target_frame(base,batch,args,kw)
            draft = (getattr(batch,'num_draft_tokens',None)!=0 if self.kind=='MRv2'
                     else a.get('spec_decode_metadata') is not None)
            self.local.frame = [batch,False] if not draft and prior is None else None
            if draft:
                self.counts['unsupported_draft']+=1
                self.tail.clear()
            result = base(*args,**kw)
            if not draft and self.local.frame and not self.local.frame[1]:
                self.counts['no_sample_call']+=1
                self.tail.clear()
            return result
        finally:
            self.local.frame=prior
            with self.lock:
                self.pending-=1

    def _sample(self,base,*args,**kw):
        frame = getattr(self.local,'frame',None)
        if frame is None or frame[1] or self.reason:
            return base(*args,**kw)
        frame[1] = True
        try:
            values = self.runtime.score.bind(*args,**kw)
            values.apply_defaults()
            a = values.arguments
            rows = (_v2(self.sampler,frame[0],a,self.seed,self.guard) if self.kind=='MRv2'
                    else _v1(self.runner,a['sampling_metadata'],self.tail,self.seed,self.guard,
                             getattr(self.algorithm,'history',HISTORY)))
            active = sum(r is not None for r in rows)
            marks=None
            if self.han:
                marks={}
                self.follow={key:v for key,v in self.follow.items() if key in self.runtime.requests}
                rows=[None if row is None else self.resume_pair(
                    row.request,self.runtime.requests[row.request],row) for row in rows]
                out,changed,words=self.algorithm.apply(a['logits'],rows,detail=marks)
            else:
                out,changed,words=self.algorithm.apply(a['logits'],rows)
            a['logits']=out
            if self.guard:
                self.counts['end_guard']=self.algorithm.end_skips
        except Exception as exc:
            label = str(exc)
            self.reason=label if label.startswith('EFFECT_') else type(exc).__name__
            self.tail.clear()
            return base(*args,**kw)
        # This call is deliberately outside the adaptation try/except.
        result = base(*values.args,**values.kwargs)
        with self.lock:
            if marks is not None:
                try:
                    native=result[0] if isinstance(result,tuple) else result
                    require(tuple(native.shape) in ((len(rows),),(len(rows),1)), 'EFFECT_SAMPLE_RESULT')
                    for i,(row,token) in enumerate(zip(rows,_host(native.reshape(-1)),strict=True)):
                        if row is not None:
                            self.remember_pair(row.request,self.runtime.requests[row.request],
                                               [(row,token,marks.get(i))])
                except Exception as exc:
                    self.follow.clear()
                    self._failure(exc)
            self.record_rows(rows)
            self.counts.update(calls=1,eligible=active,skipped=len(rows)-active,
                                unchanged=active-changed,changed=changed,changed_scores=words)
        return result

    def attach(self):
        with self.lock:
            require(not self.hooks and self.runtime.same(self.sampler),'EFFECT_OWNER')
            if self.transfer:
                self.transfer.check_idle()
            try:
                for method, callback in self.methods:
                    require(method.original(), 'EFFECT_METHOD')
                    wrapper = self.active_sampler if callback is None else _wrap(callback, method.base)
                    setattr(method.owner, method.key, wrapper)
                    self.hooks.append((method, wrapper))
                require(self.bound(),'EFFECT_INSTALL')
            except Exception:
                self.detach()
                raise

    def detach(self):
        with self.lock:
            require(not self.pending,'EFFECT_BUSY')
            if self.transfer and self.hooks:
                self.transfer.check_idle()
            owner=self.active_sampler if len(self.hooks)==len(self.methods) else self.sampler
            require(self.runner.sampler is owner and all(
                method.owns(wrapper) for method, wrapper in self.hooks), 'EFFECT_OWNER')
            while self.hooks:
                self.hooks[-1][0].restore()
                self.hooks.pop()
            if self.target:
                self.algorithm.channels.clear()
            self.follow.clear()
            self.stop_slots.clear()
            self.tail.clear()
