"""One instance-level hook pair, two native sampling contexts."""
import functools
import hashlib
import inspect
import threading
from collections import Counter

from .effect_distribution import Distribution, HISTORY, NAMES, Row, require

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
    return Row(row.request,row.position,row.seed,row.tail,tuple(sorted(reserved)),
               tuple(sorted(active)) if generated>=minimum else (),
               getattr(params,'temperature',None))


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


def _v1(runner, metadata, prior, seed, guard=None):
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
        words = list(full[-HISTORY:])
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
            joined = (*item[2],tail[-1])[-HISTORY:]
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


def interface(runner):
    sampler = runner.sampler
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

    def __init__(self,runner,tokenizer,width,eos,seed,name,level,cache=None):
        self.runner,self.sampler,self.seed = runner,runner.sampler,seed
        self.kind,self.entry = interface(runner)
        require(getattr(self.sampler,'trace_replay_state',None) is None,'EFFECT_REPLAY')
        # MRv2 passes decode_query_len (including the ordinary token) as
        # sampler.num_speculative_tokens. It is not the number of draft steps.
        require(not getattr(runner,'num_speculative_steps',0)
                and getattr(runner,'decode_query_len',1)==1, 'EFFECT_DECODING_MODE')
        self.algorithm = self.factory(self.kind,name,level,tokenizer,width,eos,cache)
        self.active_sampler=self.sampler
        self.callbacks=[self._frame,self._sample]
        self.lock = threading.RLock()
        self.local = threading.local()
        self.tail = {}
        self.counts = Counter()
        self.reason = None
        self.pending = 0
        self.hooks = []
        self.methods = [(obj,key,getattr(obj,key),vars(obj).get(key,_MISSING))
                        for obj,key in ((runner,self.entry),(self.sampler,'sample'))]
        self.step_sig,self.sample_sig = (inspect.signature(v[2]) for v in self.methods)

        self.stop_slots={}
        self.guard=self._request_guard
        self.axis=hashlib.sha256()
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

    def _on_add(self,base,*args,**kwargs):
        # Keep at most one entry per runner slot. Only requests registered
        # during this session can be paired with their sampling parameters.
        result=base(*args,**kwargs)
        with self.lock:
            if self.bound():
                try:
                    a=self.add_sig.bind(*args,**kwargs).arguments
                    slot=int(a['req_idx'])
                    owner=self.sampler.req_states.index_to_req_id[slot]
                    # Do not retain complete request objects after they finish.
                    from types import SimpleNamespace
                    p=a['sampling_params']
                    self.stop_slots[slot]=(owner,SimpleNamespace(
                        temperature=getattr(p,'temperature',None),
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
        return dict(axis_sha256=self.axis.hexdigest(),max_local_rows=self.max_local,
                    batch_sharder=getattr(self.runner,'batch_sharder',None) is not None)

    def bound(self):
        return (self.runner.sampler is self.active_sampler and len(self.hooks)==len(self.methods) and
                all(getattr(obj,k,None) is wrapper for obj,k,_,_,wrapper in self.hooks))

    def _frame(self,base,*args,**kw):
        with self.lock:
            bound = self.bound()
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
                    else _v1(self.runner,a['sampling_metadata'],self.tail,self.seed,self.guard))
            active = sum(r is not None for r in rows)
            out,changed,words = self.algorithm.apply(a['logits'],rows)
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
            self.record_rows(rows)
            self.counts.update(calls=1,eligible=active,skipped=len(rows)-active,
                                unchanged=active-changed,changed=changed,changed_scores=words)
        return result

    def attach(self):
        with self.lock:
            require(not self.hooks and self.runner.sampler is self.sampler,'EFFECT_OWNER')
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
            self.stop_slots.clear()
            self.tail.clear()
