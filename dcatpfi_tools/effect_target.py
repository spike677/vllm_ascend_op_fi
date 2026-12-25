"""MRv2 target-score rows. Proposals never become persistent history here."""
from collections import Counter
from dataclasses import replace

from .effect_channels import CHANNELS, WINDOW
from .effect_distribution import Row, require
from .effects.rows import committed_rows


def _widths(offsets, n, steps, error):
    import operator
    try:
        values = tuple(map(operator.index, offsets))
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(error) from exc
    widths = tuple(b-a for a,b in zip(values,values[1:]))
    require(len(values)==n+1 and values[0]==0 and all(1<=w<=steps+1 for w in widths),error)
    return widths


def spans(batch, steps, *, adaptive=False, global_spans=None):
    """Check the schedule once, then use admitted widths throughout this frame."""
    import operator
    import torch
    slots = tuple(map(operator.index,batch.idx_mapping_np))
    n = len(slots)
    require(len(set(slots))==len(batch.req_ids)==n and all(s>=0 for s in slots)
            and len(set(batch.req_ids))==n, 'EFFECT_OWNER')
    cpu = _widths(batch.cu_num_logits_np,n,steps,'EFFECT_SAMPLE_OFFSETS')
    actual = cpu
    if adaptive:
        cu = getattr(batch,'cu_num_logits',None)
        require(torch.is_tensor(cu) and cu.shape==(n+1,) and cu.dtype in (torch.int32,torch.int64),
                'EFFECT_ADAPTIVE_OFFSETS')
        actual = _widths(cu.tolist(),n,steps,'EFFECT_ADAPTIVE_OFFSETS')
        require(all(w<=limit for w,limit in zip(actual,cpu)),'EFFECT_ADAPTIVE_OFFSETS')
    drafts = operator.index(batch.num_draft_tokens)
    require(drafts==sum(actual)-n or (adaptive and drafts==sum(cpu)-n),
            'EFFECT_SAMPLE_OFFSETS')
    scheduled = getattr(batch,'num_draft_tokens_per_req',None)
    if scheduled is not None:
        limits = tuple(operator.index(k)+1 for k in scheduled)
        # The native sharder can rewrite the host offsets after admission.
        # A zero global budget also resets the host offsets to arange.
        compact = adaptive and (global_spans is not None or not drafts) and cpu==actual
        require(limits==cpu or (compact and len(limits)==n and all(
            w<=limit<=steps+1 for w,limit in zip(cpu,limits))), 'EFFECT_DRAFT_SCHEDULE')
    result = dict(zip(slots,actual,strict=True))
    if global_spans is not None:
        require(all(global_spans.get(k)==w for k,w in result.items()),'EFFECT_SHARD')
    return result


def shard_owner(hook, batch, local):
    """Use the same live owner map as the native sharder, including idle ranks."""
    cache=hook.runtime.draft_cache
    if getattr(cache,'row_mapping',None) is None:
        return
    shard=hook.runtime.sharder
    require(shard.draft_logits is cache,'EFFECT_DRAFT_CACHE_LAYOUT')
    owners,_=cache.owners_of(batch.idx_mapping_np)
    require(all(0<=owner<shard.tp_size for owner in owners) and
            tuple(int(slot) for slot,owner in zip(batch.idx_mapping_np,owners,strict=True)
                  if owner==shard.tp_rank)==local,'EFFECT_DRAFT_OWNER')


def verification(hook, frame, params):
    """Match the exact main-model arguments, before changing any score."""
    verify=frame.get('verification')
    if verify is None:
        require(not frame['needs_verify'], 'EFFECT_VERIFY_BYPASSED')
        return None
    require(not frame['applied'] and all(verify[key] is params[key] for key in
            ('logits','pos','idx_mapping','idx_mapping_np','expanded_idx_mapping','expanded_local_pos'))
            and verify['draft_sampled'] is params['input_ids'], 'EFFECT_VERIFY_TARGET')
    cache=verify['draft_logits']
    require(cache is hook.runtime.draft_cache,'EFFECT_DRAFT_OWNER')
    import torch
    source=cache if torch.is_tensor(cache) else getattr(cache,'values',None)
    if torch.is_tensor(source):
        require(source.untyped_storage().data_ptr()!=params['logits'].untyped_storage().data_ptr(),
                'EFFECT_DRAFT_ALIAS')
    slots=tuple(map(int,params['idx_mapping_np']))
    ends=[0]
    for slot in slots:
        ends.append(ends[-1]+frame['spans'][slot])
    cu=verify['cu_num_logits']
    require(torch.is_tensor(cu) and cu.dtype in (torch.int32,torch.int64)
            and cu.tolist()==ends,'EFFECT_VERIFY_OFFSETS')
    frame['applied']=True
    return verify.get('verify_draft_sampled')


def committed(hook, batch, slots):
    channels = hook.algorithm.channels
    if not channels.framed:
        return None
    reqs = dict(zip(slots,batch.req_ids,strict=True))
    return committed_rows(hook.runtime.req_states,slots,reqs,hook.algorithm.width,WINDOW,channels)


def expand(hook, batch, args, seen):
    """Use the processor's actual local requests and rows, never a TP rank formula."""
    import torch
    slots = list(map(int,args['idx_mapping_np']))
    n = len(slots)
    size = args['logits'].shape[0]
    require(0 < n <= size <= n*(hook.steps+1)
            and len(set(slots)) == n and min(slots) >= 0, 'EFFECT_SLOT')
    require(not seen.intersection(slots), 'EFFECT_DUPLICATE_CHUNK')
    reqs = dict(zip(map(int,batch.idx_mapping_np),batch.req_ids,strict=True))
    require(len(reqs)==len(batch.req_ids)==len(set(batch.req_ids)), 'EFFECT_OWNER')
    frame=hook.local.frame
    context=frame['committed']
    if context is None:
        context=committed_rows(hook.runtime.req_states,slots,reqs,hook.algorithm.width,WINDOW)
    require(all(k in context for k in slots),'EFFECT_OWNER')
    require(args['idx_mapping'].shape==(n,), 'EFFECT_EXPANDED')
    columns = [args[k] for k in ('expanded_idx_mapping','expanded_local_pos','pos','input_ids')]
    require(all(x.shape==(size,) for x in columns), 'EFFECT_EXPANDED')
    effective=verification(hook,frame,args) if hook.steps else None
    if effective is not None and effective is not columns[-1]:
        require(effective.shape==(size,), 'EFFECT_DRAFT_MASK')
        columns.append(effective)
    axis = torch.stack(columns,1).tolist()
    require(args['idx_mapping'].tolist()==slots,'EFFECT_STATE')
    settings = hook.runtime.sampling_states
    seeds_set = getattr(settings,'seeds_set',None)
    rows, groups = [], []
    for slot in slots:
        start,ready,stop,tail,cursor,capacity=context[slot]
        first = len(rows)
        require(first<size and axis[first][0]==slot, 'EFFECT_EXPANDED')
        p = axis[first][2]
        partial = p+1<ready
        require(p>=0 and (partial or p+1==stop), 'EFFECT_POSITION')
        seed = int(settings.seeds.np[slot]) if seeds_set is not None and seeds_set[slot] else hook.seed
        generated = stop-start
        require(partial or all(0<=t<hook.algorithm.width for t in tail), 'EFFECT_HISTORY')
        channels=hook.algorithm.channels
        blocked = partial
        proposals = []
        while len(rows)<size and axis[len(rows)][0]==slot:
            offset = len(rows)-first
            _,local,position,token,*masked = axis[len(rows)]
            if masked:
                require(masked[0]==token or masked[0]==-1,'EFFECT_DRAFT_MASK')
                token=masked[0]
            require(local==offset and position==p+offset and offset<=hook.steps, 'EFFECT_AXIS')
            if offset:
                # Only the conditional prefix of THIS verification can see
                # proposals. The next step reads native request state anew.
                blocked = blocked or token<0 or p<ready
                if not blocked:
                    require(token<hook.algorithm.width, 'EFFECT_DRAFT_ID')
                    tail = (*tail,token)[-WINDOW:]
                proposals.append(-1 if blocked else token)
            row = Row(reqs[slot],position,seed,tail)
            guarded=None if blocked else hook.guard(row,slot,generated+offset)
            row=channels.project(guarded,cursor,generated+offset,offset)
            if hook.han:
                if not offset:
                    row=hook.resume_pair(slot,hook.stop_slots.get(slot),row)
                if row is not None:
                    # Only use a two-token start with a known second decode position.
                    remaining=None if row.remaining is None else min(
                        row.remaining,max(0,capacity-stop-offset))
                    row=replace(row,proposed=bool(offset),remaining=remaining)
            rows.append(row)
        require(frame['spans'].get(slot)==len(rows)-first,'EFFECT_SAMPLE_OFFSETS')
        if hook.steps:
            cache=hook.runtime.draft_cache
            if proposals and proposals[0]>=0 and getattr(cache,'row_mapping',None) is not None:
                at=int(cache.row_mapping[slot])
                require(0<=at<len(cache.inverse_row_mapping)
                        and int(cache.inverse_row_mapping[at])==slot,'EFFECT_DRAFT_STALE')
        groups.append((slot,first,len(rows),partial,proposals))
    require(len(rows)==size, 'EFFECT_EXPANDED')
    return rows,groups


# Bounded flags and predicted channel per returned position, no vocabulary
# values, request text, proposed IDs or discarded suffixes are retained.
class Positions:
    LIMIT = 16
    WIDTH = 512

    def __init__(self):
        self.samples = {}
        self.channels = {}
        self.reused = set()
        self.replayed = self.conflicts = self.omitted = 0

    def register(self, owner):
        import hashlib
        key=hashlib.sha256(owner.encode()).hexdigest()[:24]
        if key in self.samples:
            # Re-admission and slot reuse cannot create a second lifetime
            # under the first request's trace.
            self.reused.add(key)

    def add(self, events):
        import hashlib
        digests = {}
        for row, flags, leader in events:
            if row.request not in digests:
                digests[row.request] = hashlib.sha256(row.request.encode()).hexdigest()[:24]
            key = digests[row.request]
            # Absolute OUTPUT index, one past the causal input. The same
            # request can be rescheduled or move slots after preemption.
            at = row.position + 1
            if key in self.reused:
                self.omitted+=1
                continue
            if key not in self.samples:
                if len(self.samples) >= self.LIMIT:
                    self.omitted += 1
                    continue
                self.samples[key]=(at,bytearray())
                self.channels[key]=bytearray()
            start, buf = self.samples[key]
            offset = at-start
            if not 0<=offset<self.WIDTH:
                self.omitted += 1
                continue
            if offset >= len(buf):
                self.channels[key].extend(bytes(offset+1-len(buf)))
                buf.extend(bytes(offset+1-len(buf)))
            channel=1+CHANNELS.index(row.channel) | (int(row.can_score)<<3) | leader
            if buf[offset]:
                self.replayed += 1
                self.conflicts += int(buf[offset]!=flags or self.channels[key][offset]!=channel)
            else:
                buf[offset] = flags
                self.channels[key][offset]=channel

    def report(self):
        return dict(format='returned-v1',replayed=self.replayed,conflicts=self.conflicts,
                    omitted=self.omitted,channel_format='prefix-v1',reused=sorted(self.reused),
                    requests={
                        key:dict(first=start,bits=buf.hex(),rows=sum(bool(x) for x in buf),
                                 channel_bits=self.channels[key].hex(),
                                 channels={name:sum((f&7)==i for f in self.channels[key])
                                           for i,name in enumerate(CHANNELS,1)},
                                 already_leading=sum(bool(f&16) for f in self.channels[key]),
                                 original_tie=sum(bool(f&32) for f in self.channels[key]),
                                 changed=sum(x&1 for x in buf),
                                 overtook=sum(bool(x&2) for x in buf),
                                 selected=sum(bool(x&4) for x in buf),
                                 verified=sum(bool(x&8) for x in buf))
                        for key,(start,buf) in self.samples.items()})


def reconcile(hook, batch, blocks, result):
    """Account only the sampled prefix after TP gather. API stops can trim it further."""
    output, counts, rejects = result
    words = output.sampled_token_ids
    slots = list(map(int,batch.idx_mapping_np))
    n = len(slots)
    require(words.ndim==2 and words.shape[0]==n and counts.shape==rejects.shape==(n,),
            'EFFECT_SAMPLE_RESULT')
    returned = dict(zip(slots,zip(counts.tolist(),rejects.tolist(),words.tolist(),strict=True),strict=True))
    spans = hook.local.frame['spans']
    local = {g[0] for _,groups,_ in blocks for g in groups}
    expected = hook.local.frame['local']
    require(expected is not None and set(expected)==local,'EFFECT_MISSING_CHUNK')
    delta = Counter(calls=len(blocks))
    active,events = [],[]
    pending=[]
    for rows,groups,marks in blocks:
        for slot,first,end,partial,drafts in groups:
            count,rejected,tokens = returned[slot]
            width = end-first
            require(spans[slot]==width, 'EFFECT_SAMPLE_OFFSETS')
            if partial:
                require(count==rejected==0, 'EFFECT_PREFILL_COUNT')
                delta['skipped']+=width
                delta['partial_requests']+=1
                continue
            require(1<=count<=min(width,len(tokens)) and rejected>=0 and count+rejected==width
                    and all(0<=t<hook.algorithm.width for t in tokens[:count])
                    and tokens[:count-1]==drafts[:count-1], 'EFFECT_SAMPLE_PREFIX')
            valid = sum(t>=0 for t in drafts)
            require(count-1<=valid,'EFFECT_PLACEHOLDER')
            delta['placeholder_slots']+=len(drafts)-valid
            delta['proposal_rows']+=valid
            if valid:
                delta['verify_requests']+=1
                delta['accepted_drafts']+=count-1
                outcome='bonus' if rejected==0 else 'correction' if count<=valid else 'placeholder_end'
                delta[outcome]+=1
                delta['rejected_suffix']+=valid-(count-1)
            else:
                delta['ordinary_requests']+=1
            for j in range(width):
                row = rows[first+j]
                mark = marks.get(first+j)
                changed = mark[0] if mark else 0
                if j>=count:
                    delta['unreturned_changed']+=int(bool(changed))
                    continue
                require(not j or drafts[j-1]>=0, 'EFFECT_PLACEHOLDER')
                if row is None:
                    delta['skipped']+=1
                    continue
                active.append(row)
                delta['eligible']+=1
                delta['changed' if changed else 'unchanged']+=1
                delta['changed_scores']+=changed
                leader=0
                delta['prefix_'+row.channel]+=1
                delta['score_eligible' if row.can_score else 'channel_skipped']+=1
                flags=128 | int(bool(changed))
                if valid:
                    flags |= 8
                    if j<count-1:
                        flags |= 16
                    elif rejected==0:
                        flags |= 32
                    elif count<=valid:
                        flags |= 64
                    if changed:
                        delta['verified_prefix_changed']+=1
                if mark:
                    delta['degenerate']+=mark[1]
                    delta['end_guard']+=mark[2]
                    if changed and len(mark)>3:
                        bucket=('zero','within_half_cap','within_cap','above_cap')[mark[3]]
                        delta['gap_'+bucket]+=1
                        delta['overtook_leader']+=mark[4]
                        delta['already_leading']+=mark[5]
                        delta['original_tie']+=mark[6]
                        leader=(mark[5]<<4)|(mark[6]<<5)
                        selected=int(tokens[j] in mark[7:])
                        delta['raised_token_sampled']+=selected
                        if hook.han and changed and row.retry:
                            delta['han_retry_changed']+=1
                            delta['han_retry_sampled']+=selected
                        if hook.han and selected:
                            if row.tail and row.tail[-1] in hook.algorithm.pairs:
                                delta['han_suffix_sampled']+=1
                            elif tokens[j] in hook.algorithm.pairs:
                                delta['han_prefix_sampled']+=1
                            else:
                                delta['han_single_sampled']+=1
                        flags |= (mark[4]<<1) | (selected<<2)
                if row.channel=='body':
                    delta['body_prefix_changed']+=int(bool(changed))
                    delta['body_prefix_selected']+=int(bool(flags&4))
                events.append((row,flags,leader))
            if hook.han:
                # Consume real accepted drafts and the native correction/bonus only.
                kept=[(rows[first+j],tokens[j],marks.get(first+j)) for j in range(count)]
                pending.append((slot,hook.stop_slots.get(slot),kept))
    with hook.lock:
        for entry in pending:
            hook.remember_pair(*entry)
        hook.positions.add(events)
        hook.record_rows(active)
        hook.counts.update(delta)
