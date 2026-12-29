"""Read the native MRv1 batch and MRv2 request slots without retaining tensors."""
from ..effect_distribution import HISTORY, Row, require

_MISSING = object()


def _host(t):
    return t.detach().cpu().tolist() if hasattr(t,'detach') else list(t)


def _state(t):
    return t.gpu if hasattr(t,'gpu') else t


def committed_rows(state, slots, reqs, width, window, channels=None):
    """Read at most two committed windows and one bounded prompt suffix per request."""
    import torch
    if not slots:
        return {}
    ids = _state(state.all_token_ids)
    require(ids.ndim==2 and min(slots)>=0 and max(slots)<ids.shape[0] and ids.shape[1]>0,
            'EFFECT_SLOT')
    for slot in slots:
        name = reqs.get(slot)
        require(isinstance(name,str) and state.index_to_req_id.get(slot)==name
                and state.req_id_to_index.get(name)==slot, 'EFFECT_OWNER')
    idx = torch.tensor(slots,dtype=torch.long,device=ids.device)
    prompt,pre,end = (_state(getattr(state,k))[idx].long()
                      for k in ('prompt_len','prefill_len','total_len'))

    def suffix(at,size):
        pos = at[:,None]+torch.arange(-size,0,device=idx.device)
        return ids[idx[:,None],pos.clamp(0,ids.shape[1]-1)].long()

    fields = [torch.stack((prompt,pre,end),1)]
    if channels is not None:
        fields.append(suffix(prompt,window))
    fields.append(suffix(end,window*(2 if channels is not None else 1)))
    rows = {}
    for slot,(start,ready,stop,*data) in zip(slots,torch.cat(fields,1).tolist(),strict=True):
        require(0<=start<=ready<=stop<=ids.shape[1],'EFFECT_STATE')
        generated = stop-start
        cursor = None
        if channels is not None:
            prompt_tail = tuple(data[max(0,window-start):window])
            history = tuple(data[window+max(0,2*window-generated):])
            if all(0<=t<width for t in history):
                cursor = channels.advance(reqs[slot],start,prompt_tail,generated,history)
            else:
                cursor = (None,'unknown')
        tail = tuple(data[-min(window,generated):]) if generated else ()
        rows[slot] = start,ready,stop,tail,cursor,ids.shape[1]
    return rows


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
