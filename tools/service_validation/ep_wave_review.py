"""Pair EP route answers by input and observe actual DP widths after route replay."""
from collections import Counter
from . import visual_cases as cases
from .dedicated_review import check_members,require


def plan(profile, fixtures, saved):
    declared=profile==dict(protocol='q4-combined',model='q4',operation='dedicated-visual',
                           api_count=1,exercise=cases.ROUTE_DELTA,route_waves=cases.ROUTE_WAVES)
    require((declared or profile.get('protocol')=='q4-ep-routes') and
            profile.get('route_waves')==cases.ROUTE_WAVES,'ROUTE_PROTOCOL')
    expected=dict(protocol=cases.ROUTE_WAVES,indices=cases.route_waves(),hashes=cases.route_hashes(fixtures))
    require(expected==saved,'ROUTE_PLAN')
    return expected


def answers(rows,indices,hashes,seen):
    require([r['index'] for r in rows]==indices and
            [r['input_sha256'] for r in rows]==hashes,'ROUTE_REQUESTS')
    result=[]
    for row in rows:
        data=row['response']
        request=data['id']
        require(isinstance(request,str) and request and request not in seen,'ROUTE_RESPONSE_REUSE')
        seen.add(request)
        require(cases.choice(data,4)==(row['tokens'],row['text'],row['reasoning']),'ROUTE_CHOICE')
        usage=data['usage']
        n,c=usage['prompt_tokens'],usage['prompt_tokens_details']['cached_tokens']
        require(type(n) is int and type(c) is int and 0<=c<n and
                usage['completion_tokens']==4 and usage['total_tokens']==n+4,'ROUTE_USAGE')
        result.append((n,c))
    return result


def schedule(reports,teams,wave,usage,seen):
    """Count TP copies once. Match position intervals as a multiset only.

    HTTP IDs do not establish the internal scheduler ID. No permutation of
    equal-length responses is inferred from row order or token equality.
    """
    require(len(teams)==2 and all(teams) and
            len(set(sum((list(t) for t in teams),[])))==sum(map(len,teams))==len(reports)
            and set(reports)=={r for team in teams for r in team},'ROUTE_MEMBERS')
    requests={}
    batches=[]
    counts=Counter()
    left,right=wave['before_steps'],wave['after_steps']
    require(0<=left<right and all(len(r['records'])==right for r in reports.values()),'ROUTE_STEPS')
    for i in range(left,right):
        step=[]
        for side,team in enumerate(teams):
            row=reports[team[0]]['records'][i]
            source=row['source']
            require(all(reports[r]['records'][i]['source']==source for r in team),'ROUTE_REPLICA')
            valid=[s for s in source if s is not None]
            require(len(valid)==row['valid_by_engine'][side],'ROUTE_VALID')
            step.append(len({s[0] for s in valid}))
            for key,choice,pos,_ in valid:
                require(key not in seen and type(choice) is int and choice==0 and type(pos) is int and
                        pos>=0,'ROUTE_SOURCE')
                owner,first,end=requests.get(key,(side,pos,pos))
                require(owner==side and end==pos,'ROUTE_POSITION')
                requests[key]=(side,first,pos+1)
                counts[side]+=1
        batches.append(step)
    actual=Counter((first,end) for _,first,end in requests.values())
    expected=Counter((cached,prompt+3) for prompt,cached in usage)
    require(actual==expected and sum(counts.values())==wave['valid_tokens'],'ROUTE_INTERVALS')
    seen.update(requests)
    dp=Counter(v[0] for v in requests.values())
    return dict(offered=len(usage),assigned=[dp[0],dp[1]],valid=[counts[0],counts[1]],
                step_widths=batches,peak_local=max(map(max,batches)),peak_joint=max(map(sum,batches)),
                dummy_steps=batches.count([0,0]),changed_widths=[batches[j-1-left] for j in wave['changed_steps']])


def delta(b,c,d):
    def first(r):
        return next((j for j,t in enumerate(r['tokens']) if t!=b['tokens'][j]),None)
    return dict(index=b['index'],input_sha256=b['input_sha256'],on_first=first(c),off_first=first(d),
                tokens=[x['tokens'] for x in (b,c,d)],
                text_available=all(x['text'] for x in (b,c,d)),
                on_text_changed=b['text']!=c['text'],off_text_changed=b['text']!=d['text'])


def compare(doc,label,result,protocol,teams):
    first=doc(label+'-show')
    idle=doc(label+'-paired-base-idle')
    check_members(idle['ranks'],[x['rank'] for x in first['identity']],[x['boot'] for x in first['identity']])
    require(first['service']==idle['service'] and first['identity']==idle['identity'] and
            idle['active_key'] is None and idle['inflight']==idle['exit_code']==0 and
            all(r['value']['owner'] is None and r['value']['report']==dict(idle=True,pins=0)
                for r in idle['ranks']),'ROUTE_BASE_IDLE')
    seen=set()
    sources=set()
    for i,(wave,indices,hashes) in enumerate(zip(result['waves'],protocol['indices'],protocol['hashes'],strict=True)):
        def control(phase):
            return doc(label+'-'+(f'paired-{phase}-{i}' if i else phase))
        triple=control('base'),doc(label+f'-wave-{i}'),control('restored')
        base,on,off=[answers(rows,indices,hashes,seen) for rows in triple]
        require([n for n,_ in base]==[n for n,_ in on]==[n for n,_ in off],'ROUTE_PROMPT')
        reports={r['rank']:r['value']['report'] for r in doc(label+f'-query-{i}')['ranks']}
        if wave.get('full_replay') is False:
            require(set(reports)=={r for team in teams for r in team}
                    and sum(n+3-cached for n,cached in on)==wave['valid_tokens'],'ROUTE_INTERVALS')
            # No invented per-request assignment or omitted coordinates beyond the prefix.
            wave['coordinate_replay_complete']=False
        elif result.get('paths'):
            from .ep_route_review import layer_records
            # Cross-layer source identity was checked during replay. Count scheduler
            # positions only once, but check each layer's actual dropped coordinates.
            for i,(path,visits) in enumerate(layer_records(reports,result['paths'])):
                if not i:
                    wave['scheduling']=schedule(visits,teams,wave,on,sources)
                if result['unit']=='probability':
                    first=visits[teams[0][0]]
                    change=sum(first['domain_changes'][wave['before_steps']:wave['after_steps']])
                    wave.setdefault('omissions_by_path',{})[path]=omissions(visits,teams,dict(wave,domain_changes=change))
        else:
            wave['scheduling']=schedule(reports,teams,wave,on,sources)
            if result['unit']=='probability':
                wave['omissions']=omissions(reports,teams,wave)
        wave['prompt_cached']=[base,on,off]
        wave['answers']=[delta(*rows) for rows in zip(*triple,strict=True)]
    return dict(protocol=protocol['protocol'],response_count=len(seen),scheduler_requests=len(sources),
                pairing='wave_index_and_request_digest',per_choice_route_proven=False,
                cache_aligned=all(b==c==d for b,c,d in (w['prompt_cached'] for w in result['waves'])),
                first_consumed_wave=next((i for i,w in enumerate(result['waves']) if
                                          w['domain_changes'] and sum(w['hits']) and sum(w['calls'])),None))

def omissions(reports,teams,wave):
    """Join actual dropped contributions to source DP and executing owner."""
    cross=idle=0
    coords=set()
    by_owner=Counter()
    by_source=Counter()
    traffic=set()
    for side,team in enumerate(teams):
        for member in team:
            records=reports[member]['records']
            for i in range(wave['before_steps'],wave['after_steps']):
                record=records[i]
                for row,k in record.get('omitted',()):
                    dp,local=divmod(row,record['extent'])
                    require(dp in (0,1) and 0<=local<record['valid_by_engine'][dp] and
                            0<=k<record['choices'] and record['ids'][row][k] in record['local'] and
                            (i,row,k) not in coords,'ROUTE_OMITTED_OWNER')
                    coords.add((i,row,k))
                    src=reports[teams[dp][0]]['records'][i]['source'][local]
                    require(src is not None,'ROUTE_OMITTED_PADDING')
                    traffic.add(src[0])
                    by_owner[member]+=1
                    by_source[dp]+=1
                    cross+=dp!=side
                    idle+=record['valid_by_engine'][side]==0
    require(len(coords)==wave['domain_changes'],'ROUTE_OMITTED_TOTAL')
    return dict(by_member=[by_owner[x] for t in teams for x in t],by_source=[by_source[0],by_source[1]],
                changed_requests=len(traffic),changed_pairs=len(coords),remote=cross,remote_to_idle=idle)
