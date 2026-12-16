"""Offline proof for the isolated index supplement."""
import json

from index_review52 import contrast,digest,require,waves


def terminal(fetch, prefix, prior, key, rank, identity, service, *, paired=False):
    """Cover all extra ON requests before accepting the final shutdown counters."""
    from service_audit20 import members,validate_wave
    from service_trial21 import REVIEWED,SHARED
    name=key['name']
    require(name in REVIEWED and (not paired or name==SHARED) and [w['rank'] for w in identity]==[0,1] and
            all(w['measure'] and w['profile']=='v41-tp2-ep2' and w['tp']==w['ep']==[0,1]
                for w in identity),'INDEX_TRIAL')
    def report(label):
        msg=fetch(prefix+'index-on-'+label)
        require(msg['service']==service and msg['identity']==identity and msg['active_key']==key and
                not msg['inflight'] and msg['exit_code']==0,'INDEX_ACTIVE')
        owner=members(msg,{0,1})[rank]['value']
        require(owner['owner']==key['owner'] and owner['recipe']['name']==name and
                owner['trace']['failed'] is None,'INDEX_OWNER')
        return owner['report']
    first=report('initial')
    require(first==prior,'INDEX_INITIAL_COUNTERS')
    changes=[]
    for i in range(6):
        current=report(str(i)+'-status')
        wave=validate_wave(current,prior,8 if paired else 2 if name==SHARED else 1,name==SHARED)
        require(current['persistent_writes']==first['persistent_writes'],'INDEX_PERSISTENCE')
        changes.append(wave)
        prior=current
    return prior,changes

def read_samples(data,hashed,identity,session):
    """Resolve by Worker boot, real rank and interval, independent of directory order."""
    result={}
    sites={}
    for who in identity:
        rank=who['rank']
        folder=f'device/index-rank-{rank}/'
        bind=json.loads(data[folder+'binding.json'])
        require(bind['topology']==digest(bind['layout']) and bind['rank']==rank
                and bind['boot']==who['boot'] and bind['tp']==who['tp'] and bind['ep']==who['ep']
                and bind['software']==who['software']['sha256'] and
                'fault_injection/b3/service_index_measure.py' in who['software']['loaded']
                and folder+'failed.json' not in data,'INDEX_BINDING')
        opt=bind['layout']
        site=bind['site']
        layer=opt['index_source_layer_ids'][0]
        require(layer in opt['kv_source_layer_ids'] and opt['compress_ratios'][layer]==2
                and site.endswith(f'layers.{layer}.self_attn.indexer.wq_b')
                and opt['index_topk']==512,'INDEX_LAYOUT')
        sites[rank]=dict(site=site,sha256=hashed[folder+'binding.json'],topology=bind['topology'])
        for path in sorted(data):
            if not path.startswith(folder) or not path.endswith('.json') or path.endswith('/binding.json'):
                continue
            step=int(path[len(folder):-5])
            rows=json.loads(data[path])
            require(rows and sorted(r['slot'] for r in rows)==list(range(len(rows))) and
                    len(set(r['choice'] for r in rows))==len(rows),'INDEX_BATCH')
            for r in rows:
                require(r['members']==sorted(v['prefix'] for v in rows)
                        and r['topology']==bind['topology'] and r['layer']==layer
                        and r['rank']==rank and r['worker_step']==step and r['software']==bind['software']
                        and r['deployment']==session and r['ratio']==2 and r['topk']==512,'INDEX_IDENTITY')
                key=(r['variant'],rank,r['phase'],r['case'],r['choice'])
                require(key not in result,'INDEX_REPEATED')
                result[key]=(r,hashed[path])
    require(len({s['topology'] for s in sites.values()})==1,'INDEX_ROLE_DRIFT')
    return result,sites


def target_deltas(item, tokens, *, shared):
    """Report only the selected sequence. A matched request is not a changed operand."""
    i=item['choice']
    a,b,c=(tokens[p][i] for p in ('off','on','restored'))
    facts=dict(token_delta=a!=b,off_token_delta=a!=c)
    if 'selected' not in item:
        return facts
    delta=set(item['changed'])
    unstable=set(item['post_clean'])
    sel=item['selected']
    noisy=item['off_again']
    # OFF controls are necessary for attribution. They do not certify state recovery.
    eligible=item['terminal'] and item['trigger_eligible'] and item['same_batch']
    facts.update(qmm_arguments=sorted(delta & {'qmm_codes','qmm_scales','weight','weight_scale'}),
                 qmm_result='qmm_output' in delta,
                 mla_result='mla_output' in delta,
                 topk_set_changed=sel['set_changed'],order_filtered=sel['sorted_out'],
                 stable_operands=not unstable,stable_ids=not noisy['mla_ids_changed'],
                 stable_raw=not noisy['raw_changed'],eligible=eligible)
    if shared:
        fields={'qmm_codes','qmm_scales'}
        facts['paired_codes_and_scale_delta']=bool(
            eligible and fields<=delta and not fields.intersection(unstable))
    return facts


def review_supplement(data,hashes,read,info):
    from service_trial21 import REVIEWED,INDEX_WHEEL,SHARED,QSA_TARGET
    from service_audit20 import members
    from index_run52 import only_shared, series_batches, answer_length
    paired=only_shared(json.loads(data['in/index-protocol.json']))
    targets={SHARED} if paired else REVIEWED
    fixed_choice=4 if paired else 0
    visited=set()
    root=read('identity')['id']
    first=read('initial')
    who=first['identity']
    require(info['build']['sha256']==INDEX_WHEEL and info['guard_ended'] and info['release']['removed']
            and {w['rank'] for w in who}=={0,1} and [w['measure'] for w in who]==[True,True]
            and set(read('scoped-trial')['targets'])==targets,'INDEX_ARCHIVE')
    observations,sites=read_samples(data,hashes,who,root)
    summary={}
    for trial in info['validated']:
        require(trial['audit'] and trial['recovered'] and trial['mode']=='dcat'
                and all(s['site']==trial['site'] for s in sites.values()),'INDEX_CLOSE')
        public=trial['public']
        proof=read('checkpoint-'+trial['primitive']+'-dcat')
        folder,={k[:-len('result.json')] for k in proof['files'] if k.endswith('/result.json')}
        key=read(folder+'open')['active_key']
        name=key['name']
        require(public==proof['public'] and name in targets and name not in summary,'INDEX_SCOPE')
        expected=series_batches([list(range(30+10*i,94+10*i-i%3)) for i in range(8)],name==SHARED,paired)
        cases=[]
        for i,batch in enumerate(expected):
            outcome={}
            intervals={}
            for phase in ('off','on','restored'):
                stem=folder+'index-'+phase+'-'
                status=read(stem+str(i)+'-status')
                before=read(stem+('initial' if i==0 else str(i-1)+'-status'))
                for s in (before,status):
                    require(s['identity']==who and s['service']==first['service'] and s['exit_code']==0
                            and s['inflight']==0 and s['active_key']==(key if phase=='on' else None),
                            'INDEX_CONTINUITY')
                old=members(before,{0,1})
                new=members(status,{0,1})
                for rank in (0,1):
                    start=old[rank]['value']['trace']
                    end=new[rank]['value']['trace']
                    require(not start['failed'] and not end['failed'] and
                            end['written']>=start['written'] and end['calls']>start['calls'],
                            'INDEX_INTERVAL')
                    if phase!='on':
                        for view in (old[rank],new[rank]):
                            require(view['value']['owner'] is None and view['value']['report']['idle']
                                    and view['value']['report']['pins']==0,'INDEX_IDLE')
                    intervals[phase,rank]=(start['calls'],end['calls'],end['written']-start['written'])
                ans=read(stem+str(i))
                raw=json.loads(data['device/'+stem+str(i)+'.raw'])
                choices=sorted(raw['choices'],key=lambda x:x['index'])
                require([c['index'] for c in choices]==list(range(len(batch))) and
                        ans['prompts']==batch and ans['tokens']==[c['token_ids'] for c in choices]
                        and all(len(t)==answer_length(i,paired) for t in ans['tokens']),'INDEX_CHOICES')
                outcome[phase]=ans['tokens']

            aligned=[]
            coverage=[]
            for rank in (0,1):
                counters=next(r['index_requests'][i] for r in trial['ranks'] if r['rank']==rank)
                seen={p:set() for p in outcome}
                for choice,prompt in enumerate(batch):
                    frames=[]
                    sources={}
                    for phase in outcome:
                        locator=(name,rank,phase,i,choice)
                        if locator not in observations:
                            continue
                        row,h=observations[locator]
                        lo,hi,_=intervals[phase,rank]
                        require(lo<row['worker_step']<=hi and row['prefix']==digest(prompt) and
                                row['position']==len(prompt)-1 and row['span_start']==0,'INDEX_PREFIX')
                        visited.add(locator)
                        sources[phase]=h
                        seen[phase].add(row['worker_step'])
                        frames.append(row)
                    item=dict(rank=rank,choice=choice,tokens=len(prompt),evidence=sources)
                    if len(frames)!=3:
                        item.update(reason='NO_COMPLETE_PREFILL')
                    else:
                        try:
                            item.update(contrast(*frames,shared=name==SHARED,previous=name==QSA_TARGET))
                        except ValueError as exc:
                            if not str(exc).startswith('INDEX_INCOMPARABLE_'):
                                raise
                            item.update(reason=str(exc))
                    item['sequence']=target_deltas(item,outcome,shared=name==SHARED)
                    aligned.append(item)
                for p,steps in seen.items():
                    require(len(steps)==intervals[p,rank][2],'INDEX_WINDOW_MATCH')
                coverage.append(dict(rank=rank,observed_max=counters['observed_max'],
                                     hits=counters['hits'],consumed=counters['consumed'],
                                     matched=counters['matched']))
            long=[x for x in aligned if x['choice']==fixed_choice]
            ready=all(v['matched'] for v in coverage) and all(
                x.get('trigger_eligible') and x['same_batch'] for x in long)
            if paired:
                for x in long:
                    x['same_wave_evidence']=bool(x['sequence'].get('paired_codes_and_scale_delta')
                        and x['sequence'].get('stable_operands') and x['sequence'].get('qmm_result')
                        and x.get('terminal') and not x['sequence'].get('off_token_delta')
                        and x['sequence'].get('stable_ids') and x['sequence'].get('stable_raw'))
                    if 'selected' in x:
                        row=observations[name,x['rank'],'on',i,fixed_choice][0]
                        x.update(forward=row['forward'],members=row['members'],slot=row['slot'])
                if ready:
                    require(len(long)==2 and long[0]['members']==long[1]['members']
                            and long[0]['forward']==long[1]['forward'],'INDEX_GROUP_MEMBERS')
            cases.append(dict(length=len(batch[fixed_choice]),index=i,aligned=aligned,coverage=coverage,
                              matched=ready,tokens_changed=outcome['off']!=outcome['on'],
                              restored_diff=outcome['off']!=outcome['restored']))
        summary[name]=dict(public=public,rows=cases,reported=trial['passed'],
                           matched_long=cases[4]['matched'])
        if paired:
            items=[x for x in cases[4]['aligned'] if x['choice']==fixed_choice]
            summary[name].update(fixed_choice=fixed_choice,paired_long_proven=bool(
                cases[4]['matched'] and len(items)==2 and all(v['same_wave_evidence'] for v in items)))
    require(set(summary)==targets and visited==set(observations),'INDEX_EXHAUSTIVE')
    return dict(archive=info['archive'],artifact=INDEX_WHEEL,sites=sites,by_variant=summary,
                comparable_long=sum(s['matched_long'] for s in summary.values()),
                qualification_granted=False,formal_entry_evidence=False)
