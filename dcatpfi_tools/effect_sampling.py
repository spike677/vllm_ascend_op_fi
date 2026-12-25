"""One instance-level hook pair, two native sampling contexts."""
import functools
from dataclasses import replace
import hashlib
import inspect
import threading
from collections import Counter

from .effect_distribution import Distribution, HISTORY, FINITE, NAMES, Row, require
from . import effect_target

_MISSING = object()


def _host(t):
    return t.detach().cpu().tolist() if hasattr(t,'detach') else list(t)


def _state(t):
    return t.gpu if hasattr(t,'gpu') else t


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
                   temperature=getattr(params,'temperature',None), remaining=left)


def _v2(sampler, batch, params, seed, guard=None):
    import torch
    state = sampler.req_states
    raw_slots = params['idx_mapping_np']
    slots = [int(i) for i in raw_slots]
    n = len(slots)
    if not n:
        return []
    require(len(set(slots))==n and min(slots)>=0, 'EFFECT_SLOT')
    # The sampler may see only a local shard of the runner's requests.
    mapping = dict(zip(map(int,batch.idx_mapping_np),batch.req_ids,strict=True))
    require(len(mapping)==len(batch.req_ids)==len(set(batch.req_ids)), 'EFFECT_OWNER')
    keys = [state.index_to_req_id.get(k) for k in slots]
    require(all(isinstance(x,str) and mapping.get(i)==x and state.req_id_to_index.get(x)==i
                for x,i in zip(keys,slots)), 'EFFECT_OWNER')
    expanded = params['expanded_idx_mapping']
    tokens = _state(state.all_token_ids)
    require(tokens.ndim==2 and max(slots)<tokens.shape[0] and tokens.shape[1]>0,
            'EFFECT_SLOT')
    # Never index device memory with an unvalidated expanded or padding slot.
    idx = torch.tensor(slots,dtype=torch.long,device=expanded.device)
    pos = params['pos']
    local = params['expanded_local_pos']
    require(idx.shape==expanded.shape==params['idx_mapping'].shape==pos.shape==local.shape==(n,), 'EFFECT_EXPANDED')
    prompt,prefill,end = (_state(getattr(state,k))[idx].long()
                          for k in ('prompt_len','prefill_len','total_len'))
    # Only gather the short suffix. No full sequence or vocabulary copy to host.
    offsets = end[:,None] + torch.arange(-HISTORY,0,device=idx.device)
    known = (offsets >= prompt[:,None]) & (offsets >= 0)
    suffix = tokens[idx[:,None],offsets.clamp(0,tokens.shape[1]-1)].long()
    suffix = torch.where(known,suffix,-1)
    context = torch.cat((torch.stack((expanded,params['idx_mapping'],pos,local,prompt,prefill,end),1),
                         suffix),1).tolist()
    rows = []
    settings = getattr(sampler,'sampling_states',None)
    for i,(a,b,p,sub,start,ready,stop,*tail) in enumerate(context):
        require(a==b==slots[i] and 0<=start<=ready<=stop<=tokens.shape[1], 'EFFECT_STATE')
        if sub!=0 or p+1<ready:
            rows.append(None)
            continue
        require(p+1==stop, 'EFFECT_POSITION')
        size = min(HISTORY,stop-start)
        valid = tuple(tail[-size:]) if size else ()
        require(all(t>=0 for t in valid),'EFFECT_HISTORY')
        given = getattr(settings,'seeds_set',None)
        salt = int(settings.seeds.np[a]) if given is not None and given[a] else seed
        row=Row(keys[i],int(p),salt,valid)
        rows.append(row if guard is None else guard(row,a,stop-start))
    return rows


def _v1(runner, metadata, prior, seed, guard=None, history=HISTORY):
    batch = runner.input_batch
    ids = batch.req_ids
    require(metadata is batch.sampling_metadata and len(set(ids))==len(ids),'EFFECT_BATCH')
    holder = getattr(metadata,'thinking_budget_state_holder',None)
    tracked = holder is not None and holder.has_tracked_requests()
    # sync_batch tracks even a zero or exhausted budget. Resolve by the
    # current request, never by a slot retained across a scheduler reorder.
    requests=[runner.requests[key] for key in ids]
    budgets=[getattr(getattr(r,'sampling_params',None),'thinking_token_budget',_MISSING)
             for r in requests]
    controlled={i for i,value in enumerate(budgets)
                if value is not None and (tracked or value is not _MISSING)}
    if tracked and not any(v is not None and v is not _MISSING for v in budgets):
        # Inconsistent or unknown ownership. Do not guess the controlled row.
        prior.clear()
        return [None]*len(ids)
    discarded = runner.num_discarded_requests
    skip = set(map(int,runner.discard_request_indices.np[:discarded]))
    require(len(skip)==discarded and all(0<=i<len(ids) for i in skip),'EFFECT_DISCARD')
    skip.update(controlled)
    tails = metadata.output_token_ids or batch.req_output_token_ids
    require(len(tails)==len(ids), 'EFFECT_HISTORY')
    old = getattr(batch,'prev_req_id_to_index',None) or {}
    tokens = getattr(batch,'prev_sampled_token_ids',None)
    previous = {}
    needed = [(key,old[key]) for i,key in enumerate(ids)
              if i not in skip and tails[i] and tails[i][-1]==-1 and key in old
              and tokens is not None and 0<=old[key]<len(tokens)]
    if needed:
        keyset,indices = zip(*needed)
        require(len(set(indices))==len(indices), 'EFFECT_OLD_SLOT')
        previous = dict(zip(keyset,_host(tokens[list(indices),0]),strict=True))
    rows,latest = [],{}
    for i,key in enumerate(ids):
        if i in skip:
            rows.append(None)
            continue
        request = requests[i]
        full = tails[i]
        words = list(full[-history:])
        async_tail = words and words[-1]==-1
        if async_tail:
            words[-1] = previous.get(key,-1)
        suffix = []
        for word in reversed(words):
            if word<0:
                break
            suffix.append(int(word))
        tail = tuple(reversed(suffix))
        item = prior.get(key)
        if async_tail and tail and item and item[0] is request and item[1]+1==len(full):
            # A partial host refresh may expose several committed words.
            # Extend only when the overlapping suffix actually agrees.
            joined = (*item[2],tail[-1])[-history:]
            if joined[-len(tail):]==tail:
                tail = joined
        if tail:
            latest[key]=(request,len(full),tail)
        param = getattr(request,'sampling_params',None)
        explicit = getattr(param,'seed',None)
        row=Row(key,len(full),seed if explicit is None else int(explicit),tail)
        rows.append(row if guard is None else guard(row,param,len(full)))
    prior.clear()
    prior.update(latest)
    return rows


def interface(runner, *, finite=False):
    sampler = runner.sampler
    # Finite MRv2 edits use the target processor. The draft verifier can
    # bypass sampler.sample entirely. Require the two methods actually used.
    if (finite and hasattr(sampler,'req_states') and callable(getattr(runner,'sample',None))
            and callable(getattr(sampler,'apply_sampling_params',None))):
        require('input_batch' in inspect.signature(runner.sample).parameters,
                'EFFECT_V2_INTERFACE')
        return 'MRv2','sample'
    require(callable(getattr(sampler,'sample',None)), 'EFFECT_NO_VISIBLE_SAMPLER')
    signature = inspect.signature(sampler.sample)
    names = signature.parameters
    if 'expanded_idx_mapping' in names:
        required={'logits','expanded_idx_mapping','idx_mapping','idx_mapping_np','pos','expanded_local_pos'}
        require(required<=names.keys() and 'input_batch' in inspect.signature(runner.sample).parameters
                and hasattr(sampler,'req_states'), 'EFFECT_V2_INTERFACE')
        return 'MRv2','sample'
    require(callable(getattr(runner,'_sample',None))
            and {'logits','sampling_metadata'}<=names.keys()
            and 'spec_decode_metadata' in inspect.signature(runner._sample).parameters
            and hasattr(runner,'input_batch'),'EFFECT_SAMPLER_INTERFACE')
    return 'MRv1','_sample'


class Sampling:
    """Wrap the existing object. Callback errors never retry native sampling."""
    factory=Distribution

    def __init__(self,runner,tokenizer,width,eos,seed,name,level,cache=None,*,spec=None,scope='generation'):
        self.runner,self.sampler,self.seed = runner,runner.sampler,seed
        self.kind,self.entry = interface(runner,finite=name in FINITE)
        require(getattr(self.sampler,'trace_replay_state',None) is None,'EFFECT_REPLAY')
        # MRv2 passes decode_query_len (including the ordinary token) as
        # sampler.num_speculative_tokens. It is not the number of draft steps.
        self.target = self.kind=='MRv2' and name in FINITE
        require(spec is None or self.target,'EFFECT_DECODING_MODE')
        self.steps = effect_target.mode(runner,self.sampler,spec)
        self.reject = getattr(runner,'rejection_sampler',None)
        self.assistant = getattr(runner,'speculator',None)
        self.draft_cache = getattr(self.assistant,'draft_logits',None)
        method = getattr(spec,'method',None)
        self.draft_method = method if isinstance(method,str) else None
        self.sharder = getattr(runner,'batch_sharder',None)
        inner = 'apply_sampling_params' if self.target else 'sample'
        if self.target:
            apply = getattr(self.sampler,inner,None)
            require(callable(apply) and {'logits','expanded_idx_mapping','idx_mapping',
                    'idx_mapping_np','pos','input_ids','expanded_local_pos'}
                    <=inspect.signature(apply).parameters.keys(),'EFFECT_TARGET_INTERFACE')
        require(scope=='generation' or self.target,'EFFECT_BODY_UNAVAILABLE')
        opts={'scope':scope} if self.target else {}
        self.algorithm = self.factory(self.kind,name,level,tokenizer,width,eos,cache,**opts)
        self.active_sampler=self.sampler
        self.callbacks=[self._frame,self._target_call if self.target else self._sample]
        self.lock = threading.RLock()
        self.local = threading.local()
        self.tail = {}
        self.counts = Counter()
        self.reason = None
        self.pending = 0
        self.stopped = False
        self.transfer = None
        self.hooks = []
        self.methods = [(obj,key,getattr(obj,key),vars(obj).get(key,_MISSING))
                        for obj,key in ((runner,self.entry),(self.sampler,inner))]
        self.step_sig,self.sample_sig = (inspect.signature(v[2]) for v in self.methods)

        self.stop_slots={}
        self.follow={}
        self.han=name==NAMES[2]
        self.guard=self._request_guard
        self.axis=hashlib.sha256()
        self.positions=effect_target.Positions() if self.target else None
        self.max_local=0
        if self.kind=='MRv2':
            add=getattr(self.sampler,'add_request',None)
            require(callable(add),'EFFECT_REQUEST_INTERFACE')
            self.add_sig=inspect.signature(add)
            require({'req_idx','sampling_params'}<=self.add_sig.parameters.keys(),
                    'EFFECT_REQUEST_INTERFACE')
            self.methods.append((self.sampler,'add_request',add,
                                 vars(self.sampler).get('add_request',_MISSING)))
            self.callbacks.append(self._on_add)
        if self.steps:
            self.verify_sig=inspect.signature(self.reject._verify)
            self.observe(self.reject,'_verify',self._verification)
        if self.target and self.sharder is not None:
            self.observe(self.sharder,'shard_sampler_inputs',self._shard)

    def observe(self,obj,name,callback):
        original = getattr(obj,name,None)
        require(callable(original),'EFFECT_BOUNDARY')
        self.methods.append((obj,name,original,vars(obj).get(name,_MISSING)))
        self.callbacks.append(callback)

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
                        require(effect_target.spans(result[0],self.steps)==
                                {s:frame['spans'][s] for s in local},'EFFECT_SHARD')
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
            frame['verification']=self.verify_sig.bind(*args,**kw).arguments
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
            call=self.sample_sig.bind(*args,**kw)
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
            spans=effect_target.spans(batch,self.steps) if self.steps else {}
            self.local.frame=dict(batch=batch,blocks=[],seen=set(),spans=spans,
                                  needs_verify=bool(drafts),
                                  local=slots if self.sharder is None else None)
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
                    a=self.add_sig.bind(*args,**kwargs).arguments
                    slot=int(a['req_idx'])
                    owner=self.sampler.req_states.index_to_req_id[slot]
                    # Do not retain complete request objects after they finish.
                    from types import SimpleNamespace
                    p=a['sampling_params']
                    self.follow.pop(slot,None)
                    if self.target:
                        self.algorithm.channels.forget(slot)
                        self.positions.register(owner)
                    self.stop_slots[slot]=(owner,SimpleNamespace(
                        temperature=getattr(p,'temperature',None),max_tokens=getattr(p,'max_tokens',None),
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
                    **({'verification':observed,'draft_method':self.draft_method,
                        'draft_cache_sharded':getattr(self.draft_cache,'row_mapping',None) is not None}
                       if self.steps else {}),
                    batch_sharder=self.sharder is not None,
                    target='apply_sampling_params' if self.target else 'sample',
                    **({'positions':self.positions.report(), 'channel_policy':self.algorithm.channels.describe()} if self.positions else {}),
                    draft_steps=self.steps,counts_at='runner_return' if self.target else 'decision')

    def bound(self):
        return (self.runner.sampler is self.active_sampler and len(self.hooks)==len(self.methods) and
                (self.transfer is None or self.transfer.same()) and
                (not self.target or getattr(self.runner,'batch_sharder',None) is self.sharder) and
                (not self.steps or (getattr(self.runner,'rejection_sampler',None) is self.reject
                                    and self.reject.sampler is self.sampler
                                    and getattr(self.runner,'speculator',None) is self.assistant
                                    and getattr(self.assistant,'draft_logits',None) is self.draft_cache)) and
                all(getattr(obj,k,None) is wrapper for obj,k,_,_,wrapper in self.hooks))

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
            values = self.step_sig.bind(*args,**kw)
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
            values = self.sample_sig.bind(*args,**kw)
            values.apply_defaults()
            a = values.arguments
            rows = (_v2(self.sampler,frame[0],a,self.seed,self.guard) if self.kind=='MRv2'
                    else _v1(self.runner,a['sampling_metadata'],self.tail,self.seed,self.guard,
                             getattr(self.algorithm,'history',HISTORY)))
            active = sum(r is not None for r in rows)
            marks=None
            if self.han:
                marks={}
                self.follow={key:v for key,v in self.follow.items() if key in self.runner.requests}
                rows=[None if row is None else self.resume_pair(
                    row.request,self.runner.requests[row.request],row) for row in rows]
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
                            self.remember_pair(row.request,self.runner.requests[row.request],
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
            require(not self.hooks and self.runner.sampler is self.sampler,'EFFECT_OWNER')
            if self.transfer:
                self.transfer.check_idle()
            try:
                for (obj,k,base,saved),callback in zip(self.methods,self.callbacks,strict=True):
                    require(vars(obj).get(k,_MISSING) is saved and getattr(obj,k)==base,'EFFECT_METHOD')
                    def bind(fn,method):
                        @functools.wraps(method)
                        def wrapper(*a,**kw):
                            return fn(method,*a,**kw)
                        return wrapper
                    wrapper=self.active_sampler if callback is None else bind(callback,base)
                    setattr(obj,k,wrapper)
                    self.hooks.append((obj,k,base,saved,wrapper))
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
                getattr(obj,k,None) is w for obj,k,_,_,w in self.hooks),'EFFECT_OWNER')
            while self.hooks:
                obj,k,base,saved,_=self.hooks[-1]
                if saved is _MISSING:
                    delattr(obj,k)
                else:
                    setattr(obj,k,saved)
                require(vars(obj).get(k,_MISSING) is saved and getattr(obj,k)==base,'EFFECT_RESTORE')
                self.hooks.pop()
            if self.target:
                self.algorithm.channels.memo.clear()
            self.follow.clear()
            self.stop_slots.clear()
            self.tail.clear()
