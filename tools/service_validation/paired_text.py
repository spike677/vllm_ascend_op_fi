"""Run and audit private Qwen4 text cycles in recorded TP order."""
import hashlib
import json
from collections import defaultdict

from . import dedicated_effects as effects, visual_cases as cases
from .dedicated_review import require, check_members, switch
from .paired_q4 import audit,grant_bytes,verify_grant
from .paired_samples import Samples,growth,schedule_budget


def natural(x):
    return type(x) is int and x>=0


def digest(x):
    return type(x) is str and len(x)==64 and all(k in '0123456789abcdef' for k in x)


def _position_limit(spec,model_len,site):
    """Only prepared text RoPE reads the table. Each bound layer must be addressable."""
    if spec.role.key!='rotary':
        return None
    limits=[] if model_len is None else [model_len]
    if site is not None:
        from fault_injection.b3.service_text_replica import operands
        limits.extend(item['shape'][0] for item in operands(site))
    require(all(natural(n) and n for n in limits),'TEXT_POSITION_CAPACITY')
    return min(limits,default=None)


def _mapping(spec,step,position_limit=None):
    """Recompute the sampled donors independently of the device mapping."""
    if spec.role.key!='rotary':
        require('mapped' not in step,'NORM_HAS_DONOR')
        return {}
    found={}
    for key,n,pairs in zip(step['requests'],step['counts'],step['mapped'],strict=True):
        require(pairs and all(natural(p) and natural(d) for p,d in pairs),'TEXT_POSITIONS')
        left=pairs[0][0]
        right=left+n-1
        require(position_limit is None or right<position_limit,'TEXT_POSITION_RANGE')
        coords={left,right}
        if spec.mode=='position_clip':
            edge=spec.gain
            coords.update(i for i in (edge-1,edge,edge+1) if left<=i<=right)
            expected=[[i,min(edge-1,i)] for i in sorted(coords)]
        else:
            expected=[[i,max(i-spec.gain,0)] for i in sorted(coords)]
        require(pairs==expected,'TEXT_DONOR')
        found[key]=pairs
    return found


def _eligible(spec,pairs):
    # Only rows whose donor differs can change. Equal table values remain valid.
    first=spec.gain if spec.mode=='position_clip' else 1
    return max(0,pairs[-1][0]+1-max(first,pairs[0][0]))


def _clip_witnesses(spec,r,old,capacity,limit,position_limit=None):
    """A first boundary read can survive prefix exhaustion, never a whole wave."""
    points=r.get('points',[])
    prior=old.get('points',[]) if old else []
    steps=r['replica_axis']['steps']
    found=[]
    for i,point in enumerate(points):
        w=point.get('first_clip')
        before=prior[i].get('first_clip') if prior else None
        require(not before or w==before,'TEXT_CLIP_DRIFT')
        if w is None:
            found.append(None)
            continue
        k,n,key,slot=w['step'],w['count'],w['request'],w['slot']
        pairs=w['pairs']
        require(spec.mode=='position_clip' and natural(k) and 0<k<=point['reads']<=r['steps']
                and (not old or before or k>old['steps']) and digest(key)
                and natural(n) and 0<n<=limit and natural(slot) and slot<capacity,
                'TEXT_CLIP_WITNESS')
        _mapping(spec,dict(requests=[key],counts=[n],mapped=[pairs]),position_limit)
        require([spec.gain,spec.gain-1] in pairs,'TEXT_CLIP_BOUNDARY')
        require(not any(p==spec.gain for t in steps[:k-1] for row in t['mapped'] for p,_ in row),
                'TEXT_CLIP_PREFIX')
        if k<=len(steps):
            s=steps[k-1]
            require((key,slot,n,pairs) in zip(s['requests'],s['slots'],s['counts'],s['mapped']),
                    'TEXT_CLIP_PREFIX')
        found.append(w)
    require(not any(found) or all(w==found[0] for w in found),'TEXT_CLIP_SITE')
    return found


def _joint(plan,paths,spec,indices):
    require(paths and spec.role.key=='norm','TEXT_JOINT_SCOPE')
    points=[plan,*plan.get('additional',[])]
    require(len(points)==len(paths) and all(p['hot'] and p['projection']['joint'] and
            (p['projection']['shared_prepare'] or p['projection']['fused_weights'])
            for k,p in enumerate(points) if k in indices),'TEXT_JOINT_SCOPE')


def _text_tail(samples,paths,spec,plan,stats,fresh,recent,limit):
    calls,readers,padding,hits,missing=stats
    r,old=samples.report,samples.prior
    hidden=samples.hidden
    points=r['points']
    require(len(points)==len(fresh) and (not old or
            [p['site'] for p in old['points']]==[p['site'] for p in points]),'TEXT_TAIL_SITES')
    delta=[]
    excluded=[]
    for i,point in enumerate(points):
        before=old['points'][i] if old else {}
        skip=point.get('joint_excluded',0)
        omitted=growth(growth(skip,before.get('joint_excluded',0)),recent[i])
        changed=growth(growth(point['changed_rows'],before.get('changed_rows',0)),fresh[i])
        require(natural(point['reads']) and point['reads']+skip==samples.total
                and omitted<=hidden and changed<=(hidden-omitted)*limit,'TEXT_TAIL_POINT')
        if omitted:
            _joint(plan,paths,spec,[i])
        delta.append(changed)
        excluded.append(omitted)
        fresh[i]+=changed
        recent[i]+=omitted
    dropped=samples.extra('missing',missing)
    attempts,changed_calls=samples.counters(calls,hits)
    gap_reads=samples.extra('readers',readers)
    gap_pad=samples.extra('padding',padding)
    require(r.get('joint_steps',0)==r.get('joint_excluded',0)==sum(p.get('joint_excluded',0) for p in points)
            and dropped<=min(excluded) and hidden-dropped<=attempts==hidden*len(points)-sum(excluded)
            and attempts<=gap_reads<=attempts*samples.capacity and gap_pad<=attempts*limit
            and sum(bool(v) for v in delta)<=changed_calls<=sum(
                min(v,hidden-k) for v,k in zip(delta,excluded,strict=True)),'TEXT_TAIL_COUNTS')
    return dropped,tuple(excluded),gap_reads,gap_pad


def summarize(owners,identities,name,reports,previous=None,*,sites=None):
    from fault_injection.b3.service_catalogue import TEXT_CONTRACTS
    owners.verify_identities(identities)
    spec=TEXT_CONTRACTS[name]
    require(tuple(reports)==owners.members and (previous is None or tuple(previous)==owners.members),
            'TEXT_MEMBER_ORDER')
    width=len(owners.tp[0])
    runtime=identities[0]['runtime']
    capacity=runtime['capacity']
    budget=schedule_budget(identities,reports)
    model_len=runtime.get('max_model_len')
    require(width in (1,2) and natural(capacity) and capacity>0 and
            all(x['runtime']['capacity']==capacity and x['runtime'].get('max_model_len')==model_len
                for x in identities),'TEXT_CAPACITY')
    seen=set()
    groups=[]
    for e,team in enumerate(owners.tp):
        layout=None
        changes=[]
        changed_sites=[]
        excluded_sites=[]
        observed={}
        for rank in team:
            r=reports[rank]
            a=r['replica_axis']
            steps=a['steps']
            require(a['engine']==e and natural(a['engine']) and natural(a['omitted'])
                    and natural(a['dummy']) and natural(a['no_forward'])
                    and r['reader']==spec.role.reader('q4') and r['role']==spec.role.key
                    and r['mode']==spec.mode and r['gain']==spec.gain and r['pins']>0 and not r['idle']
                    and r['first_failure'] is None and r['fused_steps']==r['rejected']==0 and natural(r['missing'])
                    and r['persistent_writes']==0 and r['steps']==len(steps)+a['omitted'],'TEXT_READER')
            prior=previous[rank]['replica_axis'] if previous else None
            start=len(prior['steps']) if prior else 0
            if prior:
                require(steps[:start]==prior['steps'] and a['dummy']>=prior['dummy']
                        and a['no_forward']>=prior['no_forward'],'TEXT_STEP_HISTORY')
            samples=Samples(r,previous[rank] if previous else None,capacity,None)
            site=sites[str(rank)] if sites else None
            plan=site['dispatch'] if site else {}
            position_limit=_position_limit(spec,model_len,site)
            paths=plan.get('paths')
            if paths is not None:
                require(paths and [p['site'] for p in r['points']]==paths and
                        natural(r.get('joint_steps')),'TEXT_READER_SITES')
            count=len(paths) if paths else 1
            totals=[0]*count
            fresh=[0]*count
            blocked=[0]*count
            recent=[0]*count
            calls=readers=padding=hits=missing=0
            axis=[]
            entries=defaultdict(list)
            for i,step in enumerate(steps):
                if i==start and samples.omitted:
                    calls=readers=padding=hits=missing=0
                slots,keys,counts=step['slots'],step['requests'],step['counts']
                n=len(keys)
                require(0<n==len(set(slots))==len(slots)==len(set(keys))==len(counts)<=capacity and
                        all(natural(s) and s<capacity for s in slots) and all(map(digest,keys)) and
                        all(natural(c) and c for c in counts),'TEXT_REQUEST_AXIS')
                valid=sum(counts)
                physical=step['physical']
                changed=step['changed_rows']
                require(natural(physical) and physical>=valid and natural(changed)
                        and natural(step['changed']),'TEXT_PADDING')
                skipped=step.get('joint_excluded',[])
                require(type(skipped) is list and all(natural(k) and k<count for k in skipped)
                        and skipped==sorted(set(skipped)), 'TEXT_JOINT_SCOPE')
                if skipped:
                    _joint(plan,paths,spec,skipped)
                    for k in skipped:
                        blocked[k]+=1
                        if i>=start:
                            recent[k]+=1
                visible=[k for k in range(count) if k not in skipped]
                if not visible:
                    missing+=1
                edges=step.get('edges',[[0,step['changed'],changed]] if count==1 and visible else [])
                require(len(edges)==len(visible) and all(natural(j) and j==k and natural(nval)
                        and natural(nrow) and nrow<=valid and nrow<=nval and bool(nrow)==bool(nval)
                        for k,(j,nval,nrow) in zip(visible,edges,strict=True))
                        and changed==sum(edge[2] for edge in edges)
                        and step['changed']==sum(edge[1] for edge in edges),'TEXT_PADDING')
                for j,_,nrow in edges:
                    totals[j]+=nrow
                    if i>=start:
                        fresh[j]+=nrow
                    hits+=int(nrow>0)
                pairs=_mapping(spec,step,position_limit)
                if pairs:
                    possible=sum(_eligible(spec,p) for p in pairs.values())
                    require(all(nrow<=possible for _,_,nrow in edges),'TEXT_CHANGED_DOMAIN')
                if i>=start:
                    for k,c in zip(keys,counts):
                        entries[k].append((c,pairs.get(k,[])))
                axis.append((keys,counts,slots,physical,pairs,skipped))
                calls+=len(visible)
                readers+=n*len(visible)
                padding+=(physical-valid)*len(visible)
            tail=None
            if samples.omitted:
                stats=(calls,readers,padding,hits,missing) if start<len(steps) else (0,)*5
                tail=_text_tail(samples,paths,spec,plan,stats,fresh,recent,budget or 8192)
            else:
                require(r['missing']==missing and natural(r.get('joint_excluded',0))
                        and r.get('joint_steps',0)==r.get('joint_excluded',0)==sum(blocked),'TEXT_JOINT_TOTAL')
                if paths:
                    require(all(p['reads']==len(steps)-skip and p['changed_rows']==t
                                and natural(p.get('joint_excluded',0)) and p.get('joint_excluded',0)==skip
                                for p,t,skip in zip(r['points'],totals,blocked,strict=True)),'TEXT_READER_TOTAL')
                require(r['attempts']==dict(attempts=calls,consumed=calls,hits=hits,
                        skips=calls-hits,failed=0) and r['readers']==readers and r['padding']==padding,
                        'TEXT_COUNTERS')
            clips=_clip_witnesses(spec,r,samples.prior,capacity,budget or 8192,position_limit)
            logical=(axis,start,r['membership_sha256'],samples.signature,tail,clips)
            if layout is not None:
                require(layout==logical,'TEXT_TP_REPLICA')
            else:
                layout=logical
                observed=entries
            changes.append(sum(fresh))
            if count>1 or (paths and spec.role.key=='norm' and 'joint_excluded' in r):
                changed_sites.append(fresh)
                excluded_sites.append(recent)
        keys={key for s in steps for key in s['requests']}
        require(seen.isdisjoint(keys),'TEXT_CROSS_ENGINE_REQUEST')
        seen.update(keys)
        past={key for s in steps[:start] for key in s['requests']}
        require(past.isdisjoint(observed),'TEXT_WAVE_OVERLAP')
        boundary=[]
        eligible=0
        lengths=[]
        for records in observed.values():
            lengths.append(sum(n for n,_ in records))
            points=[]
            last=None
            for count,positions in records:
                if positions:
                    require(last is None or last+1==positions[0][0],'TEXT_POSITION_GAP')
                    last=positions[-1][0]
                    if spec.mode=='position_clip':
                        eligible+=_eligible(spec,positions)
                    points.extend(p for p,d in positions)
            if spec.mode=='position_clip' and {spec.gain-1,spec.gain,spec.gain+1}<=set(points):
                boundary.append(spec.gain)
        groups.append(dict(engine=e,members=list(team),unique=len(observed),scheduled=sorted(lengths),
                           batches=[len(s['counts']) for s in steps[start:]],changed_by_shard=changes,
                           boundary_reads=len(boundary),changed_and_read=all(n>0 for n in changes),
                           dummy=a['dummy'],empty=a['no_forward'],**samples.evidence()))
        if spec.mode=='position_clip':
            groups[-1]['clip_eligible']=eligible
            if any(clips):
                groups[-1]['first_clip_by_site']=[
                    dict(site=p['site'],**w) for p,w in zip(r['points'],clips,strict=True)]
        if changed_sites:
            groups[-1].update(sites=paths,reads_by_shard_and_site=changed_sites)
            if any(any(row) for row in excluded_sites):
                groups[-1]['joint_excluded_by_shard_and_site']=excluded_sites
    return groups


def _adapter(name):
    from fault_injection.b3 import service_text_replica as text
    if name in text.NAMES:
        return text
    from fault_injection.b3 import service_cache_replica as cache
    if name in cache.NAMES:
        return cache
    from fault_injection.b3 import service_local_roles as roles
    if name in roles.NAMES:
        return roles
    from fault_injection.b3 import service_head_replica as head
    if name in head.NAMES:
        return head
    from fault_injection.b3 import service_tp_replica as tp
    if name in tp.NAMES:
        return tp
    from fault_injection.b3 import service_attention_replica as attention
    require(name in attention.NAMES,'TEXT_TASK')
    return attention


def length_for(name):
    from fault_injection.b3.service_cache_replica import NAMES
    return 8 if name in NAMES else 4


def _wave(owners,ids,name,reports,previous,sites):
    from fault_injection.b3.service_head_replica import NAMES as HEAD
    if name in HEAD:
        from .paired_head import summarize as head_summary
        return head_summary(owners,ids,name,reports,previous,sites)
    from fault_injection.b3.service_tp_replica import NAMES as SUM
    if name in SUM:
        from .paired_tp import summarize as sum_summary
        return sum_summary(owners,ids,name,reports,previous,sites)
    from fault_injection.b3.service_attention_replica import NAMES as ATTENTION
    if name in ATTENTION:
        from .paired_attention import summarize as attention_summary
        return attention_summary(owners,ids,name,reports,previous,sites)
    if length_for(name)==8:
        from .paired_cache import summarize as cache_summary
        return cache_summary(owners,ids,name,reports,previous,sites)
    from fault_injection.b3.service_text_replica import NAMES
    if name not in NAMES:
        from .paired_roles import summarize as local_summary
        return local_summary(owners,ids,name,reports,previous,sites)
    return summarize(owners,ids,name,reports,previous,sites=sites)


def discovery(apis,owners,name):
    verify_sites=_adapter(name).verify_sites
    view,=apis
    ids=view['identity']
    check_members(view['sites'],owners.members,owners.boots,worker=True)
    rows=[s['sites'][name] for s in view['sites']]
    require(all(s.get('candidate_only') is True and s['reason']=='DP2_READ_ONLY' and 'permit' not in s
                for s in rows),'TEXT_DISCOVERY')
    verify_sites(rows,owners,ids,name)
    return rows


def bindings(apis,owners,name,permit,*,wire=None):
    rows=discovery(apis,owners,name)
    targets={str(r):s['witness'] for r,s in zip(owners.members,rows)}
    require(permit['targets'][name]==targets and permit['boots']==dict(
                zip(map(str,owners.members),owners.boots,strict=True)),'TEXT_GRANT')
    verify_grant(permit,wire,'TEXT_GRANT')
    return {str(s['rank']):s for s in rows}


def listing(record,view,name,sites,permit,*,mode='list',active=None,combined=None):
    from fault_injection.b3.service_catalogue import CONTRACTS
    spec=CONTRACTS[name]
    consumer=spec.role.reader('q4')
    if combined is not None and spec.mode!='previous_scale':
        expert=combined['expert']
        names={*expert['w13'],expert['w2']}
        if combined['qsa']:
            names.add(consumer)
        consumer=','.join(sorted(names))
    require(record['exit_code']==0 and record['active_key']==active and not record['inflight']
            and not record.get('status_unknown') and not record.get('recovery_required')
            and record['identity']==view['identity'] and record['service']==view['frontend']['run']
            and record['command']['verb']==mode and record['qualification_granted'] is False,
            'TEXT_CLI_IDENTITY')
    check_members(record['ranks'],view['members'],[x['boot'] for x in view['identity']])
    if mode!='query':
        target=record['sites'][name]
        require(target['discovery']==sites and target['permit']==permit['sha256'],'TEXT_CLI_BINDING')
    for row in record['ranks']:
        entry=row['value']
        if mode=='list':
            entry=entry['recipes'][name]
        if mode!='query':
            require(entry['supported'] is True,'TEXT_UNAVAILABLE')
        recipe=entry['recipe']
        if combined is not None:
            require(recipe.get('reader_bindings')==combined
                    and recipe.get('uncovered')==combined['missing']
                    and recipe.get('execution_scope')==('bound_shared_scale_edges' if spec.mode=='previous_scale'
                                                        else 'bound_borrowed_inputs' if spec.mode=='previous'
                                                        else 'bound_visible_producers'),
                    'PAIRED_COMBINED_READERS')
        require(recipe['mode']==spec.mode and recipe['name']==name and recipe['gain']==spec.gain
                and recipe['semantic_version']==spec.version and recipe['role']==spec.role.key
                and recipe['consumer']==consumer
                and recipe['scope']==sites[str(row['rank'])]['site'],'TEXT_CLI_RECIPE')


def payload(index,field,length=4,variant=None):
    from .paired_q4 import SERVED
    item=cases.text_request(index,length=length,variant=variant)
    if field:
        item['model']=SERVED
    return item


def bodies(name,field):
    return {i:json.dumps(payload(i,field,length_for(name),name),sort_keys=True).encode()
            for ids in cases.text_waves(name) for i in ids}


def _answers(doc,label,name,index,field):
    from .ep_wave_control import triple
    length=length_for(name)
    sample=cases.text_waves(name)[index]
    phases=('paired-base-'+str(index) if index else 'base','wave-'+str(index),
            'paired-restored-'+str(index) if index else 'restored')
    responses=[]
    ids=[]
    lengths=[]
    for phase in phases:
        rows=doc(label+'-'+phase)
        require([s['index'] for s in rows]==sample,'TEXT_INPUTS')
        batch=[]
        for i,s in zip(sample,rows):
            a=s['response']
            require(a['model']==payload(i,field)['model'] and a['object']=='chat.completion'
                    and a['usage']['completion_tokens']==length and cases.choice(a,length)==(
                    s['tokens'],s['text'],s['reasoning']),'TEXT_DELIVERY')
            ids.append(a['id'])
            parsed=effects.parse_request(a,payload(i,field,length,name),i,s['input_sha256'],sorted_body=True,length=length)
            require(s['tokens']==parsed['tokens'] and natural(parsed['cached']),'TEXT_RESPONSE')
            if phase==phases[1]:
                lengths.append(len(a['prompt_token_ids'])-parsed['cached']+len(parsed['tokens'])-1)
            batch.append(parsed)
        responses.append(batch)
    pairs=[triple(x) for x in zip(*responses)]
    return pairs,ids,sorted(lengths)


def _layered_cache(name,sites):
    from fault_injection.b3 import service_cache_replica as cache
    if name not in cache.NAMES or not sites:
        return False
    spec=cache.CONTRACTS[name]
    adapter=cache.adapter_for(spec.role)
    return all(s.get('method')==adapter.__name__ and s.get('role')==spec.role.key and
               s['dispatch'].get('name')==name and s['dispatch'].get('mode')==spec.mode and
               s['dispatch'].get('version')==spec.version and
               s['dispatch'].get('reader')==spec.role.reader('q4') for s in sites.values())


def _scheduled_layers(name,sites):
    # Only these decoder adapters run _Scheduled.execute. The sampler never
    # invokes its zero-token and empty-map guards.
    from fault_injection.b3.service_catalogue import GATE_NAME,MLP_NAME,DESTINATION_NAME,MASS_NAME
    if not sites or name not in (GATE_NAME,MLP_NAME,DESTINATION_NAME,MASS_NAME):
        return False
    from fault_injection.b3 import service_local_roles as local
    spec=local.CONTRACTS[name]
    if name in (DESTINATION_NAME,MASS_NAME):
        from fault_injection.b3 import service_attention_replica as attention
        adapter,point=((attention.DestinationLayers,attention.Q4Destination) if name==DESTINATION_NAME
                       else (attention.ReplayLayers,attention.Q4Replay))
        if not (issubclass(adapter,local._DecoderSession) and all(
                s.get('method')==point.__name__ and s['dispatch'].get('model')=='q4'
                for s in sites.values())):
            return False
    else:
        adapter=local.ReplicaGate if name==GATE_NAME else local.ReplicaMLP
    semantic=dict(name=name,version=spec.version,gain=spec.gain,mode=spec.mode)
    return all(s.get('binding_method')==adapter.__name__ and s.get('role')==spec.role.key
               and s.get('semantic')==semantic and s['dispatch'].get('paths')
               and s['dispatch'].get('consumer')==spec.role.reader('q4') for s in sites.values())


def shutdown_reports(previous,evidence,sites,key,*,traffic=None):
    """After the last query, native DP may keep ticking until both engines pause."""
    # Older text-only wheels predate the head adapter. A traffic proof is
    # accepted only for adapters that verify both empty scheduling predicates.
    if traffic is None:
        from fault_injection.b3.service_head_replica import NAMES as HEAD
        if key[3] in HEAD:
            from .paired_head import check_recovery
            return check_recovery(previous,evidence,sites,key)
    idle={}
    result={}
    for prepared,applied in zip(evidence['prepared_workers'],evidence['applied'],strict=True):
        rank=applied['rank']
        require(prepared['rank']==rank and rank in previous and rank not in result
                and prepared['binding']==key and applied['operands']==sites[str(rank)]['replica'],
                'TEXT_RESTORE_OWNER')
        counters=[]
        expected=previous[rank]
        reports=(expected,prepared['report'],applied['final'])
        if traffic is not None:
            empty=[r['replica_axis']['no_forward'] for r in reports]
            require(all(natural(n) for n in empty) and empty[0]<=empty[1]==empty[2],'TEXT_EMPTY_COUNTER')
            idle[str(rank)]=empty
        for report in reports:
            dummy=report['replica_axis']['dummy']
            require(natural(dummy) and (not counters or dummy>=counters[-1]),'TEXT_DUMMY_COUNTER')
            counters.append(dummy)
            axis=dict(expected['replica_axis'],dummy=dummy)
            if traffic is not None:
                axis['no_forward']=idle[str(rank)][len(counters)-1]
            require(report==dict(expected,replica_axis=axis),
                    'TEXT_RESTORE')
        result[str(rank)]=counters
    require(set(result)==set(map(str,previous)),'TEXT_RESTORE_MEMBERS')
    if traffic is None:
        return result
    # ReplicaText, cache _Frame and _Scheduled (including attention) check zero tokens and an empty
    # scheduling map before counting a non-dummy idle call. switch() checks
    # all API barriers, boots, caches, bytes and hooks. Require the exact
    # request delta, and allow no additional empty call after preparation.
    from fault_injection.b3.service_text_replica import METHOD, NAMES
    text=key[3] in NAMES and all(
            s.get('method')==METHOD and s['dispatch']['name']==key[3] for s in sites.values())
    require(set(sites)==set(result) and (text or _layered_cache(key[3],sites) or _scheduled_layers(key[3],sites)),'TEXT_EMPTY_ADAPTER')
    start,stop,requests=traffic
    require(all(natural(n) for n in traffic) and stop==start+requests and requests>0,'TEXT_EMPTY_INGRESS')
    return result,idle


def field_views(doc,apis,name):
    from fault_injection.b3.service_cache_replica import ALIAS_NAME
    if name==ALIAS_NAME and any(row['sites'][name].get('reason')=='ALIAS_LAUNCHER_NOT_LOADED'
                                for row in apis[0]['sites']):
        from .paired_cache import refreshed
        return refreshed(doc,apis)
    return apis


def layer_coverage(owners,sites,waves):
    """Keep trigger frequency separate from changed inputs read at every bound site."""
    if not any('reads_by_shard_and_site' in g for w in waves for g in w['groups']):
        return {}
    coverage=[]
    missing=[]
    for engine,team in enumerate(owners.tp):
        for i,rank in enumerate(team):
            paths=sites[str(rank)]['dispatch']['paths']
            counts=[0]*len(paths)
            excluded=[0]*len(paths)
            for wave in waves:
                groups=wave['groups']
                require(len(groups)==len(owners.tp),'SITE_GROUPS')
                g=groups[engine]
                require(g['engine']==engine and g['members']==list(team) and g.get('sites')==paths
                        and len(g.get('reads_by_shard_and_site',[]))==len(team),'SITE_MEMBERS')
                values=g['reads_by_shard_and_site'][i]
                require(len(values)==len(paths) and all(map(natural,values))
                        and sum(values)==g['changed_by_shard'][i],'SITE_TOTALS')
                counts=[n+v for n,v in zip(counts,values,strict=True)]
                omitted=g.get('joint_excluded_by_shard_and_site')
                if omitted is not None:
                    require(len(omitted)==len(team) and len(omitted[i])==len(paths)
                            and all(map(natural,omitted[i])),'SITE_EXCLUSIONS')
                    excluded=[n+v for n,v in zip(excluded,omitted[i],strict=True)]
            record=dict(engine=engine,rank=rank,reads=dict(zip(paths,counts,strict=True)))
            if any(excluded):
                record.update(joint_excluded=dict(zip(paths,excluded,strict=True)),
                              reason='JOINT_NORM_SOURCE_UNEXPOSED')
            coverage.append(record)
            missing.extend(dict(engine=engine,rank=rank,site=p) for p,n in zip(paths,counts) if not n)
    return dict(layer_coverage=coverage,missing_site_reads=missing,all_sites_read=not missing)


def cycle(doc,apis,permit,name,public,program,owners):
    from fault_injection.b3.service_catalogue import TP_NAME
    from dcatpfi_tools.b3_public_names import service_public_names
    from dcatpfi_tools.records import section
    from .ep_wave_control import aggregate
    require(program in ('dcat','dcatpfi-registry') and
            service_public_names(model='q4',history=True)[public]['internal_name']==name,'TEXT_PUBLIC')
    cfe=program=='dcatpfi-registry'
    label=('cfe-' if cfe else 'dcat-')+public.split('.')[-1]
    view,=apis=field_views(doc,apis,name)
    sites=bindings(apis,owners,name,permit,wire=grant_bytes(doc))
    def command(phase,verb):
        key=label+'-'+phase
        raw=doc(key)
        require(doc(key+'-command')==dict(argv=[program,verb,section(public) if cfe else public],exit=0)
                and raw['exit_code']==0 and raw['qualification_granted'] is False
                and raw['public_name']==public,'TEXT_COMMAND')
        return raw
    field=len(owners.members)==4
    require(doc('catalogue-command')==dict(argv=['dcat','list'],exit=0),'TEXT_LIST_CLI')
    listing(doc('catalogue'),view,name,sites,permit)
    show=command('show','show')
    listing(show,view,name,sites,permit,mode='show')
    require(show['identity']==view['identity'] and show['active_key'] is None,'TEXT_SHOW')
    check_members(show['ranks'],owners.members,owners.boots)
    require(all(r['value']['supported'] is True for r in show['ranks']),'TEXT_UNAVAILABLE')
    opened=command('open','enable' if cfe else 'inject')
    active=opened['active_key']
    key=active['key']
    require(key[0]==owners.service and active['owner']==key[1] and key[3]==active['name']==name
            and opened['evidence']['discovery']==sites and all(
            s['site']==active['site'] for s in sites.values()),'TEXT_KEY')
    accepted_before,=switch(opened,key,apis,'enable',permit)
    waves=[]
    answers=[]
    ids=[]
    previous=None
    cumulative=0
    for i,sample in enumerate(cases.text_waves(name)):
        query=command('query-'+str(i),'status' if cfe else 'query')
        require(query['identity']==view['identity'] and not query['inflight']
                and query['active_key']==active and query['service']==key[0],'TEXT_QUERY')
        check_members(query['ranks'],owners.members,owners.boots)
        listing(query,view,name,sites,permit,mode='query',active=active)
        cumulative+=len(sample)
        require(all(r['value']['owner']==key[1] and r['value']['request_count']==cumulative and
                    r['value']['request_count_source']=='api_completed_since_enable'
                    for r in query['ranks']),'TEXT_HTTP_COUNTERS')
        reports={r['rank']:r['value']['report'] for r in query['ranks']}
        groups=_wave(owners,view['identity'],name,reports,previous,sites)
        previous=reports
        matched,requests,lengths=_answers(doc,label,name,i,field)
        ids.extend(requests)
        observed=sorted(n for g in groups for n in g['scheduled'])
        if any(g.get('schedule_omitted',0) for g in groups):
            # Partial schedules can refute a request total, never prove it.
            require(len(observed)<=len(lengths) and sum(observed)<sum(lengths)
                    and all(a<=b for a,b in zip(reversed(observed),reversed(lengths))),
                    'TEXT_SCHEDULE_INCOMPLETE')
        else:
            require(observed==lengths,'TEXT_SCHEDULE')
        if name=='b3.row24.sampling_noise_bias':
            from .paired_roles import compare_deliveries
            compare_deliveries(groups,doc(label+'-wave-'+str(i)))
        answers.extend(matched)
        waves.append(dict(index=i,concurrency=len(sample),groups=groups,answers=matched,
                        hit=any(g['changed_and_read'] for g in groups)))
    closed=command('clean','disable' if cfe else 'clean')
    accepted_after,=switch(closed,key,apis,'disable',permit)
    require(closed['active_key'] is None,'TEXT_RESTORE')
    from fault_injection.b3.service_text_replica import NAMES as TEXT_NAMES
    drain_detail={}
    if name in TEXT_NAMES or _layered_cache(name,sites) or _scheduled_layers(name,sites):
        shutdown,idle=shutdown_reports(previous,closed['evidence'],sites,key,
                                       traffic=(accepted_before,accepted_after,cumulative))
        if idle:
            drain_detail['drain_no_forward']=idle
    else:
        shutdown=shutdown_reports(previous,closed['evidence'],sites,key)
    for stage in ('idle','final'):
        audit(doc(label+'-'+stage),apis)
    require(all(ids) and len(set(ids))==len(ids),'TEXT_REPEATED_RESPONSE')
    boundary=sum(g['boundary_reads'] for w in waves for g in w['groups'])
    continued=sum(w['hit'] for w in waves)>=2
    inputs=bodies(name,field)
    hashes=[[hashlib.sha256(inputs[k]).hexdigest() for k in ids] for ids in cases.text_waves(name)]
    from fault_injection.b3.service_head_replica import NAMES as HEAD
    details=layer_coverage(owners,sites,waves)
    if name==TP_NAME:
        details['both_groups_consumed']=all(any(g['changed_and_read'] for w in waves for g in w['groups']
                if g['engine']==e) for e in range(len(owners.tp)))
        details['native_proven']=False
    if name in HEAD:
        from .paired_head import verdict
        details=verdict(name,waves,sites)
    details['full_replay']=all(g['full_replay'] for w in waves for g in w['groups'])
    details['schedule_complete']=not any(g['schedule_omitted'] for w in waves for g in w['groups'])
    return dict(name=name,public=public,entry=program,generation=key[2],operation=[
                t['evidence']['operation'] for t in (opened,closed)],waves=waves,stats=aggregate(answers),
                requests=dict(request_sha256=hashes,response_ids=ids),
                triggered=continued and (boundary>=2 or name!='b3.row6.position_clip'),
                drain_dummy=shutdown,boundary_reads=boundary,site=active['site'],continued=continued,state_restored=True,
                changed_all_workers=all(any(g['changed_by_shard'][i] for w in waves for g in w['groups']
                    if g['engine']==e) for e,t in enumerate(owners.tp) for i in range(len(t))),
                individual_effect_attribution=False,qualification_granted=False,**drain_detail,**details)

def _entry(io,*,run,installed,expected,variant,public,program):
    """One existing private instance and grant. No port, launcher or retry here."""
    import time
    from dcatpfi_tools.b3_public_names import service_public_names
    from dcatpfi_tools.records import section
    from fault_injection.b3.service_snapshot_ownership import Owners
    from .paired_q4 import startup
    from .paired_routes import route_label,check_responses
    view,=apis=io.doc('startup')
    census=startup(apis,run=run,installed=installed,expected=expected)
    owners=Owners.bind(census,view['identity'])
    permit=io.doc('permit-scope')
    view,=apis=field_views(io.doc,apis,variant)
    sites=bindings(apis,owners,variant,permit,wire=grant_bytes(io.doc))
    require(permit['expires']>time.time() and service_public_names(model='q4')[public]['internal_name']==variant,
            'TEXT_FIELD_SCOPE')
    label=route_label(public,program)
    require(not io.started(label) and io.doc('catalogue-command')==dict(argv=['dcat','list'],exit=0),
            'TEXT_CHECKPOINT')
    listing(io.doc('catalogue'),view,variant,sites,permit)
    registry=program=='dcatpfi-registry'
    selector=section(public) if registry else public
    def command(tag,verb):
        argv=[program,verb,selector]
        key=label+'-'+tag
        io.command(key,argv)
        data=io.doc(key)
        require(io.doc(key+'-command')==dict(argv=argv,exit=0) and data['exit_code']==0
                and data['public_name']==public,'TEXT_COMMAND')
        return data
    def idle(tag):
        io.idle(label+'-'+tag)
        audit(io.doc(label+'-'+tag),apis)
    seen=set()
    raw=bodies(variant,True)
    # Use an indexable sequence for the common transport check, including
    # the three distinct long inputs at indexes 10 to 12.
    requests=tuple(raw.get(i) for i in range(max(raw)+1))
    samples=cases.text_waves(variant)
    def infer(tag,indices):
        key=label+'-'+tag
        io.infer(key,cases.ENDPOINT,tuple((i,requests[i]) for i in indices))
        check_responses(io.doc(key),indices,requests,seen,length=length_for(variant))
    def reference(tag):
        for i,indices in enumerate(samples):
            infer('paired-'+tag+'-'+str(i) if i else tag,indices)
    idle('before')
    listing(command('show','show'),view,variant,sites,permit,mode='show')
    reference('base')
    idle('after-base')
    opened=command('open','enable' if registry else 'inject')
    active=opened['active_key']
    key=active['key']
    require(key[0]==run and key[3]==variant==active['name'] and key[1]==active['owner']
            and opened['evidence']['discovery']==sites,'TEXT_OPEN_OWNER')
    switch(opened,key,apis,'enable',permit)
    first=None
    previous=None
    try:
        for i,indices in enumerate(samples):
            infer('wave-'+str(i),indices)
            query=command('query-'+str(i),'status' if registry else 'query')
            listing(query,view,variant,sites,permit,mode='query',active=active)
            current={r['rank']:r['value']['report'] for r in query['ranks']}
            _wave(owners,view['identity'],variant,current,previous,sites)
            previous=current
    except BaseException as exc:
        first=exc
        raise
    finally:
        try:
            # On an error only release our own known binding. A lost
            # participant or a different generation must stay isolated.
            marker=label+'-before-clean'
            io.status(marker)
            s=io.doc(marker)
            require(s.get('exit_code')==0 and s.get('service')==run and s.get('active_key')==active
                    and s.get('identity')==view['identity'] and s['inflight']==0
                    and not s.get('status_unknown') and not s.get('recovery_required'),'TEXT_CLEAN_OWNER')
            check_members(s['ranks'],owners.members,owners.boots)
            require(all(x['value']['owner']==key[1] and x['value']['report']['idle'] is False
                    and x['value']['report']['pins']>0 for x in s['ranks']),'TEXT_CLEAN_OWNER')
            closed=command('clean','disable' if registry else 'clean')
            switch(closed,key,apis,'disable',permit)
            idle('idle')
        except BaseException as cleanup:
            if first is not None:
                raise first from cleanup
            raise
    reference('restored')
    idle('final')
    return cycle(io.doc,apis,permit,variant,public,program,owners)


def execute_entry(io,**settings):
    try:
        return _entry(io,**settings)
    except BaseException as first:
        try:
            io.isolate()
        except BaseException as isolation:
            raise first from isolation
        raise
