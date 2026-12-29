"""Check one Muse TP4 control cycle and sanitized, independently recorded request facts.

This offline cross-check does not acquire engine or remote transport evidence.
"""
import json
from pathlib import Path
import re
import sys


def check(condition,code):
    if not condition:
        raise ValueError(code)


def natural(v):
    return type(v) is int and v>=0


def label(v):
    return type(v) is str and bool(v.strip())


_CHANNELS=('unknown','reasoning','body','tool')


def _prefix(detail,data,policy):
    meta=bytes.fromhex(detail['channel_bits'])
    check(len(meta)==len(data) and all(bool(v)==bool(b) for v,b in zip(meta,data)),
          'PREFIX_LENGTH')
    check(detail['channels']=={name:sum((v&7)==i for v in meta)
                               for i,name in enumerate(_CHANNELS,1)}
          and detail['already_leading']==sum(bool(v&16) for v in meta)
          and detail['original_tie']==sum(bool(v&32) for v in meta),'PREFIX_COUNTERS')
    eligible={'confirmed_body':(3,), 'unclassified_native':(1,), 'auto':(1,3)}[policy]
    for v,flag in zip(meta,data):
        if flag:
            check(1<=v&7<=4 and not v&192 and v&48!=48 and
                  (not v&48 or flag&1) and (not flag&1 or v&8)
                  and (not v&8 or (v&7) in eligible),
                  'PREFIX_POLICY')
    return meta


def _counts(events,indices,meta):
    out=dict(rows=len(indices))
    for k,bit in (('changed',1),('overtook',2),('selected',4),('verified',8)):
        out[k]=sum(bool(events[n]&bit) for n in indices)
    if meta:
        out.update(already_leading=sum(bool(meta[n]&16) for n in indices),
                   original_tie=sum(bool(meta[n]&32) for n in indices),
                   allowed=sum(bool(meta[n]&8) for n in indices))
    return out


def _stages(events,meta,first,count):
    order=sorted(events)
    kept=list(range(first,first+count))
    def describe(indices):
        out=_counts(events,indices,meta)
        if meta:
            out['prefix']={s:_counts(events,[n for n in indices if meta[n]&7==i],meta)
                           for i,s in enumerate(_CHANNELS,1)}
        return out
    return dict(runner=describe(order),committed=describe(kept),
                trimmed=len(order)-len(kept),prefix_confirmed=bool(meta))


def _events(receipt,tp):
    meta={}
    policy=receipt['workers'][0]['sampling'].get('channel_policy')
    if policy is not None:
        check(policy['policy'] in ('unclassified_native','confirmed_body','auto'),'CHANNEL_POLICY')
    owners={}
    requests={}
    issues=set()
    sharded=receipt['workers'][0]['sampling']['batch_sharder']
    counters={}
    for w in receipt['workers']:
        sampling=w['sampling']
        check(sampling['counts_at']=='runner_return','SAMPLING_MODE')
        pos=sampling['positions']
        check(sampling.get('channel_policy')==policy and
              pos.get('channel_format')==('prefix-v1' if policy else None),'CHANNEL_VERSION')
        if pos.get('reused'):
            issues.add('ATTEMPT_REPLAY')
        check(pos['format']=='returned-v1' and all(natural(pos[k]) for k in
              ('omitted','conflicts','replayed')) and pos['conflicts']<=pos['replayed'],'PARTIAL_DETAIL')
        counters[w['rank']]={k:pos[k] for k in ('omitted','conflicts','replayed')}
        # returned-v1 stores one bit set per position. A replay count has no
        # per-attempt provenance, so it cannot identify the winning occurrence.
        if pos['replayed']:
            issues.add('ATTEMPT_REPLAY')
        if pos['omitted'] or pos['conflicts']:
            issues.add('PARTIAL_DETAIL')
        totals=0
        for req,detail in pos['requests'].items():
            check(re.fullmatch('[a-f0-9]{24}',req) and natural(detail['first']),'REQUEST_KEY')
            events=requests.setdefault(req,{})
            data=bytes.fromhex(detail['bits'])
            counts=dict(rows=sum(bool(x) for x in data),changed=sum(x&1 for x in data),
                        overtook=sum(bool(x&2) for x in data),selected=sum(bool(x&4) for x in data),
                        verified=sum(bool(x&8) for x in data))
            check(0<len(data)<=512 and data[0] and all(natural(detail[k]) and detail[k]==v
                  for k,v in counts.items()),'POSITION_ROWS')
            if policy:
                dst=meta.setdefault(req,{})
                for n,v in enumerate(_prefix(detail,data,policy['policy']),detail['first']):
                    if v:
                        check(dst.setdefault(n,v)==v,'PREFIX_TP_CONFLICT')
            totals+=counts['rows']
            for n,flag in enumerate(data,detail['first']):
                if not flag:
                    continue
                check(flag&128 and (flag&1 or not flag&6) and (flag&8 or not flag&112)
                      and (flag&112) in (0,16,32,64) and events.setdefault(n,flag)==flag,'TP_CONFLICT')
                owners.setdefault((req,n),set()).add(w['rank'])
        check(totals+pos['replayed']+pos['omitted']==w['counters'].get('eligible',0),'COUNTS')
    bad={req for (req,n),team in owners.items()
         if not (len(team)==1 if sharded else team==set(tp))}
    return requests,owners,bad,sharded,counters,issues,meta


def _scope(a,boots,key):
    s=a.get('scope')
    if type(s) is not dict or not (s.get('instance')==boots and s.get('request')==a['request']
            and s.get('generation')==key and s.get('role')=='target'
            and all(natural(s.get(k)) for k in ('lifetime','attempt','residence','slot'))):
        return None
    return s


def _calls(a,scope,events,owners,receipt,steps):
    """Return the actual target verification sequence for each returned position."""
    trace=a.get('sampling')
    engine=a['engine']
    if not (scope and type(trace) is dict and label(trace.get('source_ref'))
            and trace.get('receipt')==receipt and trace.get('scope')==engine.get('scope')==scope
            and natural(engine.get('scheduled')) and engine['committed']<=engine['scheduled']<=len(events)):
        return {},'ATTEMPT_UNCONFIRMED'
    cursor=engine['first']
    sequence=-1
    positions={}
    for call in trace['calls']:
        n,d,k=call['returned'],call['drafts'],call['rejected']
        if not (all(natural(v) for v in (n,d,k,call['sequence'],call['first']))
                and call['sequence']>sequence and call['replay'] is False
                and call['first']==cursor and 0<n<=d+1<=steps+1 and n+k==d+1):
            return {},'CALL_AXIS'
        sequence=call['sequence']
        for i in range(n):
            flag=events.get(cursor,0)
            kind=16 if i<n-1 else 64 if k else 32
            expected=(kind | 8) if d else 0
            team=owners.get((a['request'],cursor),set())
            if not flag or flag&120!=expected:
                return {},'DRAFT_PREFIX'
            if (not all(natural(v) for v in call['members']) or len(call['members'])!=len(team)
                    or set(call['members'])!=team):
                return {},'CALL_OWNER'
            positions[cursor]=sequence
            cursor+=1
    if len(positions)!=len(events):
        return {},'RETURN_AXIS'
    return positions,None


def _block(block,domain):
    # Allocation generation is physical, independent of an injection or request.
    check(type(block) is list and len(block)==5 and block[0]==domain and
          natural(block[1]) and label(block[2]) and label(block[3]) and natural(block[4]),'BLOCK_ID')
    return tuple(block)


def _transfer(cache,remote):
    """Read original SDK results before any success/status normalization."""
    desc=remote['descriptors']
    keys=[_block(d['block'],cache['domain']) for d in desc]
    raw=remote['raw_results']
    if not desc or len(desc)!=len(raw) or len(set(keys))!=len(keys):
        return set(keys),'RESULT_COUNT'
    if not label(cache.get('sdk_ref')) or cache.get('return_unit') not in ('bytes','status'):
        return set(keys),'SDK_UNCONFIRMED'
    bad=set()
    for b,d,v in zip(keys,desc,raw,strict=True):
        count=d['expected_bytes']
        check(natural(count) and count>0,'DESCRIPTOR_SIZE')
        if cache['return_unit']=='bytes':
            ok=type(v) is int and v==count
        else:
            ok=(type(v) is int and natural(cache.get('success_status')) and v==cache['success_status']
                and type(d.get('read_bytes')) is int and d['read_bytes']==count and label(d.get('length_ref')))
        if not ok:
            bad.add(b)
    return bad,'READ_LENGTH' if bad else None


def _cache_review(facts,instance,workers):
    """Collect invalidations before evaluating any reference, independent of order."""
    cache=facts.get('cache')
    invalid=set()
    failures={}
    if not cache:
        return None,invalid,failures
    if not (facts.get('schema')=='effect-joint.2' and cache.get('instance')==instance
            and cache.get('generation')==facts['generation'] and cache.get('connector')==facts['connector']
            and cache.get('role')==facts['role'] and cache.get('mode') in ('sync','async')):
        return None,invalid,failures
    domain=cache['domain']
    check(label(domain) and label(cache['source_ref']) and cache['lanes'] and
          all(type(x) is list and len(x)==2 and all(map(label,x)) for x in cache['lanes'])
          and len(set(map(tuple,cache['lanes'])))==len(cache['lanes']),'CACHE_DOMAIN')
    invalid.update(_block(b,domain) for b in cache['invalidated'])
    for a in facts['attempts']:
        r=a.get('remote')
        if not r:
            continue
        invalid.update(_block(b,domain) for b in r.get('invalidated',[]))
        if cache['mode']=='async':
            # A role can have idle TP members. Match the expected receivers,
            # not just the first finished_recving in the batch.
            received=r.get('receivers')
            observed={w['rank']:w['transfer']['completion_ids'].get(a['request'],0) for w in workers}
            if not (type(received) is list and received and all(map(natural,received))
                    and len(set(received))==len(received) and set(received)=={
                        rank for rank,n in observed.items() if n==1}
                    and all(natural(n) and n<=1 for n in observed.values())
                    and all(w['transfer']['unlisted_completions']==0 for w in workers)):
                failures[a['request']]='COMPLETION_UNCONFIRMED'
        if 'descriptors' not in r or 'raw_results' not in r:
            failures[a['request']]='RAW_READ_UNCONFIRMED'
            continue
        bad,error=_transfer(cache,r)
        invalid.update(bad)
        if error:
            failures[a['request']]=error
    return cache,invalid,failures


def _read(a,scope,cache,invalid,failures):
    """Only a retained external prefix, covered by every required reader lane."""
    r=a.get('remote')
    e=a['engine']
    if not r or r['completed'] is not True or not r['tokens']:
        return 0,'NO_REMOTE_PREFIX'
    if not cache or not scope or r.get('scope')!=scope or e.get('scope')!=scope:
        return 0,'READ_SCOPE_UNCONFIRMED'
    if a['request'] in failures:
        return 0,failures[a['request']]
    if not (cache.get('transport') in ('store','pull','push') and
            r.get('transport')==cache['transport'] and r.get('pending')==0 and
            type(r.get('pending')) is int and r.get('failed') is False):
        return 0,'TRANSFER_UNCONFIRMED'
    if cache['transport']!='store':
        peer=r.get('peer',{})
        if not (label(r.get('transfer_id')) and peer.get('transfer_id')==r['transfer_id']
                and peer.get('scope')==scope and label(peer.get('source_ref'))
                and peer.get('completed') is True and peer.get('bytes')==
                [d['expected_bytes'] for d in r['descriptors']]):
            return 0,'PEER_UNCONFIRMED'
    start,end=e.get('local_prefix'),e.get('used_end')
    if not (natural(start) and natural(end) and start<end<e['first'] and
            natural(r.get('completed_seq')) and type(e.get('recomputed')) is list):
        return 0,'USAGE_UNCONFIRMED'
    lanes={tuple(k):[] for k in cache['lanes']}
    for d in r['descriptors']:
        b=_block(d['block'],cache['domain'])
        left,right=d['span']
        check(natural(left) and natural(right) and left<right and b[2:4] in lanes,'READ_RANGE')
        if b in invalid:
            if left<end and right>start:
                return 0,'INVALIDATED_BLOCK'
            continue
        lanes[b[2:4]].append((left,right))
    for spans in lanes.values():
        cursor=start
        for left,right in sorted(spans):
            if left<=cursor:
                cursor=max(cursor,right)
        if cursor<end:
            return 0,'READ_GAP'
    # A computed token count can include local work on a shared block.
    # Intersect recomputations with the observed prefix, subtract overlaps once.
    intervals=[]
    for left,right in e['recomputed']:
        check(natural(left) and natural(right) and left<right,'RECOMPUTE_RANGE')
        if left<end and right>start:
            intervals.append((max(start,left),min(end,right)))
    cursor=start
    retained=end-start
    for left,right in sorted(intervals):
        retained-=max(0,right-max(cursor,left))
        cursor=max(cursor,right)
    if not retained or retained!=r['tokens']:
        return 0,'RECOMPUTE_OR_LENGTH'
    return retained,None


def merge(receipts, facts):
    # Historical records attest the five-step Muse deployment. Other limits
    # need an independent launch reference, never a value inferred from a reply.
    steps=5
    if 'verification' in facts:
        route=facts['verification']
        check(type(route) is dict and label(route.get('source_ref'))
              and natural(route.get('num_speculative_tokens')) and route['num_speculative_tokens']>0,
              'VERIFICATION_SOURCE')
        steps=route['num_speculative_tokens']
    tp=facts['ordered_tp']
    check(type(tp) is list and len(tp)==4 and len(set(tp))==4 and all(map(natural,tp)),'TP_ROSTER')
    boots={}
    axis={}
    seen=set()
    check(len(receipts)==4,'CONTROL_COUNT')
    key=receipts[0]['generation']
    check(key==facts['generation'] and re.fullmatch('[a-f0-9]{32}',key),'GENERATION')
    shard_mode=receipts[1]['workers'][0]['sampling']['batch_sharder']
    check(type(shard_mode) is bool,'SAMPLING_MODE')
    for i,op in enumerate(receipts):
        phase='active' if i<2 else 'clean'
        check(op['confirmation']=='all_groups' and op['phase']==phase and
              op['generation']==key and op['effect']==facts['effect'] and op['level']==facts['level'] and
              op['command'] in (('inject','enable'),('query','status'),('clean','disable'),('query','status'))[i]
              and label(op['receipt']) and op['receipt'] not in seen,'CONTROL')
        seen.add(op['receipt'])
        check(i not in (1,3) or op['same_operation'] is True,'OPERATION')
        check(len(op['workers'])==4 and {w['rank'] for w in op['workers']}==set(tp),'WORKERS')
        for w in op['workers']:
            k=w['rank']
            check(w['tp']==tp and set(w['world'])==set(tp) and w['dp']==[k] and w['engine']==0
                  and w['model']==facts['alias'] and w['boot']==boots.setdefault(k,w['boot'])
                  and w['ok'] is True and w['runner']=='MRv2' and not w['sampling_error']
                  and w['receipt']==op['receipt'] and w['phase']==phase
                  and all(w[n]==op[n] for n in ('generation','effect','level')),'IDENTITY')
            check(w['attached'] is (i<2) and w['pending']==0 and w['stopped'] is (i>=2),'IN_FLIGHT')
            sample=w['sampling']
            check(sample['target']=='apply_sampling_params' and natural(sample['draft_steps'])
                  and sample['draft_steps']==steps,'DRAFT_ROUTE')
            if 'verification' in facts:
                check(sample.get('verification')==('observed' if w['counters'].get('verify_requests')
                                                   else 'unverified'),'VERIFICATION_STATUS')
            check(sample['batch_sharder'] is shard_mode,'MIXED_SAMPLING')
            transfer=w['transfer']
            check(transfer['config']['connector']==facts['connector'] and
                  transfer['config']['role']==facts['role'] and transfer['worker']
                  and not transfer['pending'] and not transfer['errors'] and
                  not transfer['failed_receiving'],'TRANSFER')
            if i:
                check(transfer['lifecycle']=='observed','TRANSFER_UNOBSERVED')
                check(axis.setdefault(k,(sample,w['counters']))==(sample,w['counters']),'LATE_ACTIVITY')
    requests,owners,bad,sharded,counters,issues,meta=_events(receipts[1],tp)
    check(requests and set(requests)=={f['request'] for f in facts['attempts']}
          and len(requests)==len(facts['attempts']),'TRIAL_ROSTER')
    ordered=[boots[k] for k in tp]
    check(all(map(label,ordered)) and len(set(ordered))==len(ordered),'TP_BOOT')
    cache,invalid,failures=_cache_review(facts,ordered,receipts[1]['workers'])
    summary=[]
    for attempt in facts['attempts']:
        rid=attempt['request']
        events=requests[rid]
        engine=attempt['engine']
        remote=attempt.get('remote')
        first,count=engine['first'],engine['committed']
        check(engine['request']==rid and type(count) is int and count>=0 and type(first) is int
              and first>=0 and count<=len(events) and label(engine['source_ref'])
              and type(attempt['body_length']) is int and attempt['body_length']>=0
              and attempt['finish_reason'],'COMMIT_SOURCE')
        check(all(n in events for n in range(first,first+count)),'COMMIT_AXIS')
        kept=[events[n] for n in range(first,first+count)]
        if remote is not None:
            check(remote['request']==rid and remote['generation']==key and label(remote['source_ref'])
                  and type(remote['tokens']) is int and remote['tokens']>=0,'REMOTE_SOURCE')
        read=bool(remote and remote['completed'] is True and remote['tokens']>0)
        scope=_scope(attempt,ordered,key)
        calls,missing=_calls(attempt,scope,events,owners,receipts[1]['receipt'],steps)
        retained,reason=_read(attempt,scope,cache,invalid,failures)
        gaps=set(issues)
        if rid in bad:
            gaps.add('DUPLICATE_SHARD' if sharded else 'MISSING_REPLICA')
        if missing:
            gaps.add(missing)
        if reason:
            gaps.add(reason)
        # Preserve the original numeric view of a legacy returned prefix.
        # Never promote an uncorrelated prefix into committed/visible counts.
        legacy='schema' not in facts and not any(k in attempt for k in ('scope','sampling'))
        counted=not issues and rid not in bad and (not missing or legacy)
        def count_bit(bit):
            if not counted:
                return None
            return sum(bool(x&bit) for x in kept)
        candidates=[n for n in range(first,first+count) if events[n]&9==9]
        if not candidates:
            gaps.add('NO_COMMITTED_VERIFIED_CHANGE')
        joined=[] if gaps else [n for n in candidates if calls[n]>remote['completed_seq']]
        if not joined and not gaps:
            gaps.add('TRANSFER_ORDER')
        summary.append(dict(request=rid,returned=len(events),committed=count,
             counts_at=('unconfirmed' if not counted else
                        'returned_prefix_only' if missing else 'committed'),
             stages=None if not counted or missing else _stages(events,meta.get(rid),first,count),
             remote_completion_supplied=read,verified=count_bit(8),
             changed=count_bit(1),overtook=count_bit(2),selected=count_bit(4),
             accepted=count_bit(16),bonus=count_bit(32),corrected=count_bit(64),
             finish_reason=attempt['finish_reason'],body_length=attempt['body_length'],
             retained_remote_tokens=retained,unconfirmed=sorted(gaps),
             joint_positions=joined,joint=bool(joined)))
    return dict(check='offline_consistency_only',trials=summary,
                mode='sharded' if sharded else 'replicated',position_counts=counters,
                worker_totals={w['rank']:w['counters'] for w in receipts[1]['workers']},
                joint_requests=sum(x['joint'] for x in summary),qualified=False)


def main(paths):
    check(len(paths)==5,'expected inject.json active.json clean.json after.json facts.json')
    items=[json.loads(Path(p).read_text(encoding='utf-8-sig')) for p in paths]
    result=merge(items[:4],items[4])
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0 if result['joint_requests'] else 3


if __name__=='__main__':
    try:
        sys.exit(main(sys.argv[1:]))
    except (KeyError,TypeError,ValueError,OSError,IndexError) as exc:
        sys.exit('UNVERIFIED '+str(exc))
