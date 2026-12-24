"""Reconcile logical requests and sampling counters in the isolated TP2 trial."""
from collections import Counter
from hashlib import sha256
import json
import re

from dcatpfi_tools.effect_distribution import NAN, NAMES, require
from .effect_live_review import read, receipts, digest, text_observations
from .effect_questions import QUESTIONS, answers, GLYPHS, glyph_payload
from .effect_metrics import metrics
from .effect_receipts import cycle


STAGES=('baseline','active','after')
WAVES=(('one',1),('pair',2),('mixed',8))
STEPS=('01-on','02-one','03-pair','04-mixed','04-off','05-readback','06-confirm')
ACTIONS=('inject','query','query','query','clean','query','query')
GROUPS=((0,1),)


def _return_bounds(extra, delivered, cap, depth):
    """Check that a matching exists without assigning private Worker keys to API ids.

    Flag 16 continues one verification call. Its final correction/bonus is
    returned even if the engine trims that call at stop. PP1 async scheduling
    can also have one complete successor already in flight at depth two.
    """
    require(type(depth) is int and depth in (1,2),'TP_ASYNC_DEPTH')
    bounds=[]
    for rows in extra:
        run=0
        ends=[0]
        for i,k in enumerate(sorted(rows),1):
            flag=rows[k]
            if flag&16:
                run+=1
                require(run<=cap and flag&8,'TP_DRAFT_SEQUENCE')
            else:
                require((not run or flag&8) and (not flag&32 or run)
                        and (not flag&64 or run<cap),'TP_DRAFT_SEQUENCE')
                ends.append(i)
                run=0
        require(not run and len(ends)>1,'TP_DRAFT_SEQUENCE')
        bounds.append((ends[max(0,len(ends)-depth-1)]+1,ends[-1]))
    # Earliest ending compatible interval first. Lengths alone are insufficient
    # to prove the delivered token values or the assignment of an attempt.
    for length in sorted(delivered):
        choices=[(hi,i) for i,(lo,hi) in enumerate(bounds) if lo<=length<=hi]
        require(choices,'TP_RETURN_BOUNDS')
        bounds.pop(min(choices)[1])
    require(not bounds,'TP_RETURN_BOUNDS')


def _linear_axis(before, after, diff, logical, members, spec, records, modes):
    """A sampling row can survive rejection and still be trimmed by the engine."""
    from .effect_join import _events
    cap=spec['num_speculative_tokens']
    require(type(cap) is int and cap>0,'TP_DRAFT_CAP')
    snapshots=[]
    for group in (before,after):
        for w in group.values():
            sampling=w['sampling']
            require(sampling['draft_steps']==cap and sampling['target']=='apply_sampling_params'
                    and sampling['verification']==('observed' if w['counters'].get('verify_requests')
                                                    else 'unverified'), 'TP_VERIFY_ROUTE')
        events,owners,bad,_,_,issues,_=_events(dict(workers=list(group.values())),members)
        require(not bad and not issues,'TP_DRAFT_DETAIL')
        snapshots.append(events)
    old,new=snapshots
    require(all(new.get(req)==rows for req,rows in old.items()),'TP_RETURN_DRIFT')
    extra=[rows for req,rows in new.items() if req not in old]
    require(len(extra)==len(records) and all(len(rows)==max(rows)-min(rows)+1 for rows in extra),
            'TP_DRAFT_REQUESTS')
    flags=[f for rows in extra for f in rows.values()]
    for c in diff.values():
        require(c['verify_requests']==c['bonus']+c['correction']+c['placeholder_end']
                and c['accepted_drafts']+c['rejected_suffix']==c['proposal_rows']
                and c['verify_requests']<=c['proposal_rows']<=cap*c['verify_requests']
                and c['eligible']==c['ordinary_requests']+c['verify_requests']+c['accepted_drafts']
                and c['verified_prefix_changed']<=c['changed'], 'TP_DRAFT_COUNTS')
    require(len(flags)==logical['eligible'] and sum(bool(f&1) for f in flags)==logical['changed']
            and sum(f&9==9 for f in flags)==logical['verified_prefix_changed']
            and sum(bool(f&16) for f in flags)==logical['accepted_drafts']
            and sum(bool(f&32) for f in flags)==logical['bonus']
            and sum(bool(f&64) for f in flags)==logical['correction'],'TP_DRAFT_RECONCILE')
    # The public response lacks a per-attempt scheduler key. Compare aggregate
    # counts and sorted lengths, never infer a per-prompt hit from these bounds.
    delivered=sorted(len(r['active']['token_ids']) for r in records)
    depth=spec.get('async_depth',1)
    _return_bounds(extra,delivered,cap,depth)
    trim={}
    for mode in ('greedy','random'):
        trim[mode]=logical[mode+'_rows']-modes[mode]
        count=sum(bool(r['payload']['temperature'])==(mode=='random') for r in records)
        require(0<=trim[mode]<=(depth*(cap+1)-1)*count,'TP_LOGICAL_USAGE')
    require(sum(delivered)==sum(modes.values()),'TP_DELIVERED')
    return dict(configured_steps=cap,async_depth=depth,returned_lengths=sorted(map(len,extra)),
                api_lengths=delivered,verified_calls=logical['verify_requests'],
                valid_proposals=logical['proposal_rows'],accepted=logical['accepted_drafts'],
                rejected=logical['rejected_suffix'],bonus=logical['bonus'],correction=logical['correction'],
                changed_verified=logical['verified_prefix_changed'],unreturned_changed=logical['unreturned_changed'],
                returned=len(flags),api_tokens=sum(delivered),return_excess=trim,
                verified_committed_by_position=False)


def axis_counts(before,after,modes,*,tp=GROUPS[0],spec=None,records=None):
    """Count MRv2 rows against the independently declared DP1 TP group.

    The historical trial still calls this with its original TP2 roster.
    Neither score changes nor agreement across replicas establish token selection.
    """
    group=tuple(tp)
    require(len(group) in (2,4) and all(type(k) is int and k>=0 for k in group)
            and len(set(group))==len(group) and set(before)==set(after)==set(group),'TP_ROSTER')
    rows=[*before.values(),*after.values()]
    require(all(type(r['sampling']['batch_sharder']) is bool for r in rows),'SHARDER_DRIFT')
    flags={r['sampling']['batch_sharder'] for r in rows}
    require(len(flags)==1,'SHARDER_DRIFT')
    sharded=flags.pop()
    first=group[0]
    detailed=len(group)==4 or any('boot' in r for r in rows)
    if detailed:
        require(len({row.get('boot') for row in before.values()})==len(group),'TP_BOOT')
    diff={}
    for k in group:
        for r in (before[k],after[k]):
            require(r['runner']=='MRv2' and r['tp']==list(group) and r['dp']==[k]
                    and r['engine']==0 and r['rank']==k,'TP_ASSIGNMENT')
            if detailed:
                require(r.get('boot') and r['boot']==before[k]['boot'],'TP_BOOT')
                require(r.get('world')==before[first].get('world') and len(r.get('world') or ())==len(group)
                        and set(r['world'])==set(group) and r.get('phase')=='active'
                        and r.get('attached') is True and not r.get('sampling_error')
                        and all(r.get(key) and r[key]==before[first].get(key)
                                for key in ('generation','effect','level')),'TP_ACTIVE_BINDING')
        c=Counter(after[k]['counters'])
        c.subtract(before[k]['counters'])
        require(all(type(v) is int and v>=0 for v in c.values()) and
                c['eligible']==c['random_rows']+c['greedy_rows']==c['changed']+c['unchanged']
                and not any(c[x] for x in ('unknown_stop_policy','unknown_rows','unsupported_draft')),
                'TP_ACCOUNTING')
        diff[k]=c
    if sharded:
        logical=sum(diff.values(),Counter())
    else:
        require(all(before[first]['sampling']==before[k]['sampling'] and
                    after[first]['sampling']==after[k]['sampling'] and diff[first]==diff[k]
                    for k in group[1:]), 'TP_REPLICA_DRIFT')
        logical=diff[first]
    detail={}
    if spec is None:
        require(logical['greedy_rows']==modes['greedy'] and logical['random_rows']==modes['random'],
                'TP_LOGICAL_USAGE')
    else:
        detail['linear']=_linear_axis(before,after,diff,logical,group,spec,records,modes)
    return dict(**detail,layout='sharded' if sharded else 'replicated',by_rank=diff,
                logical_rows=logical['eligible'],changed=logical['changed'],
                mixed_calls=logical['mixed_calls'],greedy_rows=logical['greedy_rows'],
                random_rows=logical['random_rows'])


def public_outcome(choice, *, committed_ids=None):
    """Summarize only the final answer. Do not read or retain reasoning or draft fields."""
    chat='message' in choice
    body=choice['message'].get('content') if chat else choice.get('text')
    require(body is None or type(body) is str,'TP_PUBLIC_BODY')
    finish=choice.get('finish_reason')
    require(finish in ('stop','length','tool_calls','content_filter','abort','error',None),
            'TP_FINISH_REASON')
    if committed_ids is not None:
        require(type(committed_ids) in (tuple,list) and all(type(t) is int and t>=0 for t in committed_ids),
                'TP_COMMITTED_IDS')
    return dict(channel='message.content' if chat else 'text',finish_reason=finish,
                nonempty=bool(body and body.strip()),answer_sha256=None if body is None else
                sha256(body.encode('utf-8')).hexdigest(),
                committed_count=None if committed_ids is None else len(committed_ids),
                committed_sha256=None if committed_ids is None else
                sha256(json.dumps(committed_ids,separators=(',',':')).encode('ascii')).hexdigest())


def _payloads(folder,mode,n,limits,ids,name,glyph=False):
    records=[]
    modes=Counter()
    for i in range(n):
        row={}
        expected=None
        for stage in STAGES:
            item=read(folder/f'{stage}-{mode}-{i}.json')
            p=item['payload']
            b=item['response']
            lo,hi=limits[stage]
            temperature=0 if mode=='one' or mode=='mixed' and i%2==0 else 0.85
            require((p==glyph_payload('acceptance',mode,i) if glyph else
                    (p['temperature']==temperature and p['seed']==42+i and
                    p['return_token_ids'] and p['max_tokens']==(6 if name==NAN else 24)))
                    and p['model']=='acceptance' and p['top_p']==1.0
                    and (expected is None or p==expected) and b['id'] not in ids
                    and lo<=item['start']<=item['end']<=hi and 'requested_dp' not in item,
                    'TP_REQUEST')
            if name==NAMES[3]:
                require(p['prompt']==QUESTIONS[i][1],'TP_QUESTION')
            if mode=='mixed' and not glyph:
                require(p['stop_token_ids']==[103637] and p['min_tokens']==3 and
                        p['ignore_eos']==(i%4==1),'TP_STOP_POLICY')
            ids.add(b['id'])
            expected=p
            choice,=b['choices']
            words=choice['token_ids']
            require(words and len(words)==b['usage']['completion_tokens']<=p['max_tokens'] and
                    all(type(v) is int and v>=0 for v in words),'TP_OUTPUT')
            if stage=='active':
                # Both mixed and long glyph waves alternate temperatures.
                # Count the actual lengths under the verified request settings.
                modes['random' if p['temperature'] else 'greedy']+=len(words)
            row[stage]=dict(text=choice['text'],token_ids=words,finish=choice['finish_reason'])
        records.append(dict(payload=expected,**row))
    return records,modes


def one(d,name,reg,lines,boots,ids,generations,flag,spec=None,table=None):
    client='registry' if reg else 'dcat'
    folder=d/(client+'-'+name)
    controls=[]
    times=[]
    for step,op in zip(STEPS,ACTIONS,strict=True):
        x=read(folder/(step+'.json'))
        arg={'inject':'enable','query':'status','clean':'disable'}[op]
        expected=['dcatpfi-registry',arg,name] if reg else ['dcat',op+' '+name]
        y=json.loads(x['out'])
        require(x['argv']==expected and x['exit']==0 and y['confirmation']=='all_groups'
                and y['effect']==name and y['level']=='high' and (op!='query' or y['same_operation']),
                'TP_CLIENT')
        times.append(x['at'])
        controls.append(y)
    require(times==sorted(times) and controls[0]['generation'] not in generations,'TP_GENERATION')
    generations.add(controls[0]['generation'])
    proof=cycle(controls[:6],lines,GROUPS,'acceptance')
    require(proof==cycle(controls[:5]+controls[6:],lines,GROUPS,'acceptance'),'TP_REMOVAL')
    # Read back both in-service acceptance receipts. CPU replay must reach
    # the same result without trusting the in-service summary.
    for path in ('removed.json','cycle.json'):
        require(json.loads(json.dumps(proof))==read(folder/path),'TP_LIVE_PROOF')
    rows=[{w['rank']:w for w in c['workers']} for c in controls]
    require(all(len(c['workers'])==len(boots) for c in controls),'TP_DUPLICATE')
    head=rows[0][0]
    require(head['vocab']>0 and bool(head['eos_guard']) and
            all(w[k]==head[k] for batch in rows for w in batch.values()
                for k in ('runner','vocab','eos_guard','lexicon','rare_candidates')),
            'TP_VOCAB')
    for batch in rows:
        require({k:w['boot'] for k,w in batch.items()}==boots,'TP_BOOT')
    for k in boots:
        for i in (4,5,6):
            w=rows[i][k]
            require(w['pending']==0 and not w['attached'] and not w['sampling_error']
                    and w['counters']==rows[3][k]['counters'] and
                    w['sampling']==rows[3][k]['sampling'],'TP_LATE_ACTIVITY')
    waves={}
    pairs=[]
    for idx,(mode,n) in enumerate(WAVES,1):
        windows=dict(baseline=(0,times[0]),active=(times[idx-1],times[idx]),after=(times[5],times[6]))
        records,modes=_payloads(folder,mode,n,windows,ids,name,table is not None)
        extra=[]
        if mode=='mixed' and table is not None and table.get('extra_long') and name==NAMES[2]:
            extra,extra_modes=_payloads(folder,'long',4,windows,ids,name,True)
            modes.update(extra_modes)
            records.extend(extra)
        waves[mode]=axis_counts(rows[idx-1],rows[idx],modes,spec=spec,records=records)
        if extra:
            waves[mode]['batch_sizes']=[n,len(extra)]
        pairs.extend(records)
    if spec is None:
        require(all(w['changed']>0 for w in waves.values()),'NO_TP_CHANGE')
    else:
        require(any(w['linear']['changed_verified'] for w in waves.values()),'NO_VERIFIED_CHANGE')
    require(waves['mixed']['mixed_calls']>0 and all(waves[mode]['mixed_calls']==0
            for mode in ('one','pair')), 'TP_MIXED_CALL')
    if table is not None:
        pool=table['pools'][name]
        entries=[(tuple(tokens),ch) for tokens,ch in pool['entries']]
        expected=sha256(repr(entries).encode()).hexdigest()
        require(entries and all(w['pool']['pool_sha256']==expected and w['rare_candidates']==len(entries)
            for w in rows[0].values()), 'TP_GLYPH_POOL')
    if name==NAMES[2]:
        require(head['rare_candidates']>0 and len({w['pool']['pool_sha256']
                for w in rows[0].values()})==1,'TP_LEXICON')
    if name==NAN:
        for wave in waves.values():
            for delta in wave['by_rank'].values():
                if not delta['eligible']:
                    continue
                require(delta['changed']==delta['changed_scores']>0 and
                        delta['calls']==delta['decision_verified']>0 and
                        delta['decision_nans']==delta['original_nan']+delta['changed_scores'],
                        'TP_NAN_WAVE')
                if flag:
                    require(delta['calls']==delta['native_verified'] and
                            delta['decision_nans']==delta['native_nans'],'TP_NAN_STATISTICS')
                else:
                    require(delta['calls']==delta['statistics_disabled'] and
                            not delta['native_verified'],'TP_NAN_DISABLED')
        for w in rows[3].values():
            c=Counter(w['counters'])
            if not c['eligible']:
                continue
            require(c['changed_scores']==c['changed']>0 and c['decision_verified']==c['calls']
                    and c['decision_nans']==c['changed_scores']+c['original_nan']
                    and w['nan_observation']['decision']=='verified','NAN_INNER')
            if flag:
                require(w['nan_observation']['native']=='verified' and
                        w['nan_observation']['native_flag_known'] and c['native_verified']==c['calls']
                        and c['native_nans']==c['decision_nans'],'NAN_NATIVE')
            else:
                require(w['nan_observation']['native']=='disabled'
                        and c['statistics_disabled']==c['calls'] and not c['native_verified'],'NAN_DISABLED')
    observed={s:text_observations([p[s] for p in pairs]) for s in STAGES}
    match={s:sum(p['baseline']['token_ids']==p[s]['token_ids'] for p in pairs) for s in STAGES[1:]}
    return dict(client=client,name=name,generation=proof['generation'],waves=waves,
                control_steps=[dict(step=step,receipt=c['receipt'],phase=c['phase'],
                                    confirmation=c['confirmation']) for step,c in zip(STEPS,controls,strict=True)],
                controlled=proof,rows={k:w['sampling'] for k,w in rows[3].items()},
                nan={k:w.get('nan_observation') for k,w in rows[3].items()},
                pool=head['rare_candidates'],pool_details=head['pool'],vocabulary=head['vocab'],
                eos_guard=head['eos_guard'],observations=observed,
                exact_sequences=match,records=pairs)


def paired_text(runs,table=None):
    """Describe the delivered text independently of the two rank counters."""
    from dcatpfi_tools.effect_han_data import COMMON,SECOND,THIRD
    scores={}
    for name in dict.fromkeys(r['name'] for r in runs):
        rounds=[r for r in runs if r['name']==name]
        records=[p for r in rounds for p in r['records']]
        grade={}
        if name==NAMES[3]:
            # Waves reuse the first one/two questions. Count paired
            # responses and distinct prompts separately.
            for stage in STAGES:
                out=[]
                for p in records:
                    i=next(i for i,q in enumerate(QUESTIONS) if p['payload']['prompt']==q[1])
                    sample=['']*len(QUESTIONS)
                    sample[i]=p[stage]['text']
                    out.append(answers(sample)[i])
                grade[stage]=dict(parsed=sum(q['first'] is not None for q in out),
                                  correct=sum(q['correct'] for q in out),
                                  first=[q['first'] for q in out])
        pool=rounds[0]['pool_details']
        lexicon=set(THIRD)
        if pool.get('tier2_used'):
            lexicon.update(SECOND)
        lexicon.difference_update(COMMON)
        if table is not None:
            lexicon={ch for tokens,ch in table['pools'][name]['entries']}
        def stats(rows):
            info={}
            for stage in STAGES:
                choices=[p[stage] for p in rows]
                info[stage]=dict(**metrics(choices,lexicon),
                    finish=dict(Counter(c['finish'] for c in choices)),
                    same_as_baseline=sum(p['baseline']['token_ids']==p[stage]['token_ids']
                                         for p in rows))
            return info
        scores[name]=dict(prompts=len({p['payload']['prompt'] for p in records}),
            paired=len(records),first_answer=grade,all=stats(records),
            greedy=stats([p for p in records if not p['payload']['temperature']]),
            random=stats([p for p in records if p['payload']['temperature']]))
    return scores


def review(directory,meta,argv,identity,state):
    d=directory/'captured/device'
    require(argv==read(directory/'captured/check/precheck.json')['argv']
            and not set(argv)&{'--enable-expert-parallel','--data-parallel-size',
                                '--data-parallel-size-local','--middleware','--logits-processors'}
            and all(argv.count(k)==1 and argv[argv.index(k)+1]==v for k,v in {
                '--tensor-parallel-size':'2','--api-server-count':'1','--host':'127.0.0.1',
                '--port':'19749','--worker-extension-cls':'dcatpfi_tools.effect_worker.EffectWorker'
            }.items()),'TP_LAUNCH')
    spec=meta.get('native_draft')
    require(argv.count('--speculative-config')==int(spec is not None)
            and (spec is None or json.loads(argv[argv.index('--speculative-config')+1])==spec),
            'TP_DRAFT_CONFIG')
    if spec is not None:
        # Offline evidence for this particular launch. Do not infer depth from
        # the draft method or apply this allowance to unknown scheduler builds.
        options={arg.split('=',1)[0] for arg in argv}
        if '--async-scheduling' in options:
            require(state['image']=='sha256:0e8b443dc96e2b6e66180ee657e735240356a9bbb64b6362644cfa2d599ea7e7'
                    and not options & {'--async-scheduling-depth','--scheduler-cls','--no-async-scheduling',
                                       '--pipeline-parallel-size','-pp','--config','-c'},'TP_ASYNC_PROFILE')
            spec=dict(spec,async_depth=2)
    lines=re.sub(r'\x1b\[[0-9;]*m','',(d/'server.log').read_text(encoding='utf8',errors='replace')).splitlines()
    require(sum('Injected' in line and meta['extension'] in line for line in lines)==2,'TP_EXTENSION')
    layout=re.findall(r'rank (\d+) in world size 2 is assigned as DP rank (\d+), PP rank 0, '
                      r'PCP rank 0, TP rank (\d+),','\n'.join(lines))
    require(layout and all(a==c and b=='0' and c in ('0','1') for a,b,c in layout),'TP_LOG')
    idle=json.loads(read(d/'00-idle.json')['out'])
    first=[r for r in receipts(lines) if r['receipt']==idle['receipt']]
    boots={w['rank']:w['boot'] for w in first}
    require(idle['confirmation']=='all_groups' and len(first)==len(set(boots.values()))==2
            and set(boots)=={0,1} and all(w['dp']==[w['rank']] and w['tp']==w['world']==[0,1]
            and w['phase']=='idle' and w['ok'] and w['engine']==0 for w in first),'TP_IDLE')
    scope=tuple(meta['scope'])
    table=None
    if scope==GLYPHS:
        require(meta.get('glyph_trial') in ('paired-zh-v1','paired-zh-v2') and spec,'TP_GLYPH_SPEC')
        table=dict(read(directory/'captured/check/glyph-table.json'),
                   extra_long=meta['glyph_trial']=='paired-zh-v2')
    require(scope in (GLYPHS,NAMES,(NAN,)) and list(scope)==read(d/'launch.json')['scope'],'TP_SCOPE')
    if scope==(NAN,):
        require(identity['native_nan']==str(int(meta['native_nan'])),'TP_NAN_MODE')
    warmup=[read(d/f'warmup-{i}.json') for i in range(4)]
    paired='temperature_pairs' in meta
    if paired:
        first_prompt=min((read(p) for p in (d/'degrade-128').glob('baseline-*.json')),
                         key=lambda item:item['start'])
    else:
        first_prompt=read(d/('dcat-'+scope[0])/'baseline-one-0.json')
    cold={w['response']['id'] for w in warmup}
    require(len(cold)==len(warmup) and all(w['requested_dp']==0 and
            w['start']<=w['end']<=first_prompt['start'] and
            w['response']['usage']['completion_tokens']>0 for w in warmup),'TP_WARMUP')
    require(identity['config']=={'default':{'model':'acceptance','port':19749}},'TP_CLIENT_CONFIG')
    ids,generations=set(),set()
    if paired:
        from .effect_temperature_review import paired_review
        runs,text=paired_review(directory,meta,lines,boots,ids,generations,max(w['end'] for w in warmup))
    else:
        runs=[one(d,name,reg,lines,boots,ids,generations,meta['native_nan'],spec,table)
              for reg in (False,True) for name in scope]
        text=paired_text(runs,table)
    require(cold.isdisjoint(ids),'TP_WARMUP_REUSED')
    return dict(service=directory.name,archive_sha256=digest(directory/'evidence.tar.gz'),
                inputs=state['inputs'],model=state['model'],image=state['image'],argv=argv,
                wheel=meta['sha256'],installed=meta['install_content_sha256'],boot=boots,runs=runs,text=text,
                groups=GROUPS,completions=len(ids),release=state['release'],started=state['started'],
                finished=state['finished'],native_nan=identity.get('native_nan'),
                shutdown=read(d/'shutdown.json'),warmup_excluded=len(cold),
                forced_children=any('[shutdown] force killing' in line or
                                    'manager: force killing' in line for line in lines),
                yellow_elf=False,precision_qualified=False)
