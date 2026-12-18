"""Independent replay of V1 W4A8 AllGather input receipts."""
from collections import Counter

from .dedicated_review import review_cycle, require


def local_rows(record, start, stop, experts, widths=None):
    from fault_injection.b3.environment import fingerprint
    ids,expanded=record['ids'],record['expanded']
    k=record['k']
    require(len(ids)==record['rows'] and len(expanded)==record['allocation']==len(ids)*k
            and fingerprint(ids)==record['assignment']
            and fingerprint(expanded)==record['return_index'],'EP_ASSIGNMENT')
    counts=[0]*(stop-start)
    inverse={}
    for pos,row in enumerate(ids):
        require(len(set(row))==len(row)==k and all(type(e) is int and 0<=e<experts for e in row),
                'EP_SELECTION')
        for slot,e in enumerate(row):
            dest=expanded[pos*k+slot]
            require(type(dest) is int and abs(dest)<len(expanded),'EP_INVERSE')
            if start<=e<stop:
                counts[e-start]+=1
                require(abs(dest) not in inverse,'EP_DUPLICATE')
                inverse[abs(dest)]=(pos,slot)
    ordered=tuple(inverse[i] for i in sorted(inverse))
    require(counts==record['counts'] and sorted(inverse)==list(range(record['local']))
            and [ids[p][j] for p,j in ordered]==[i+start for i,n in enumerate(counts) for _ in range(n)]
            and fingerprint(ordered)==record['order'],'EP_ORDER')
    lengths=[len(ids)] if widths is None else widths
    require(all(type(n) is int and n>0 for n in lengths) and sum(lengths)==len(ids),'EP_WIDTHS')
    end=adjacent=0
    for n in lengths:
        end+=n
        if n>1:
            adjacent+=sum(start<=i<stop for i in set(ids[end-1]).intersection(ids[end-2]))
    require(record['adjacent']==adjacent,'EP_PREVIOUS')
    return len(ordered)


def local_members(record,slots,widths):
    cursor=count=0
    for n in widths:
        count+=int(any(slots['start']<=e<slots['stop'] for row in
                       record['ids'][cursor:cursor+n] for e in row))
        cursor+=n
    require(cursor==record['rows'],'EP_WIDTHS')
    return count


def shared_gate(event,local,widths):
    """The two EP shards are not two distinct source schedulers."""
    data,=event['domains']
    require((data['engine'],data['local'],data['members'],data['tokens'])==
            (0,local,len(widths),sum(widths)),'EP_SOURCE_BATCH')
    changes=[data[k] for k in ('codes','scales','changed')]
    codes,scales,changed=changes
    require(all(type(n) is int and 0<=n<=local for n in changes)
            and changes==[event[k] for k in ('codes','scales','changed')]
            and max(codes,scales)<=changed<=codes+scales,'EP_BATCH_CHANGES')
    bits=data['scale_bits']
    if len(widths)==1:
        require(bits is None and not changed and event['reason']=='NOT_CO_SCHEDULED','EP_B1')
    else:
        require(type(bits) is int and 0<bits<0x7f800000
                and event['reason']==(None if local else 'NO_LOCAL_ROWS'),'EP_SHARED_BITS')
    return bool(codes and scales)


def verify_steps(rep, site, samples, before, previous=None):
    d=site['dispatch']
    p=d['replay']
    layers=d['layers']
    slots=site['ownership']
    axis=None
    single=multi=both=0
    if previous is not None:
        from .qsa_producer_review import query_work
        from .v41_batch_review import _schedule
        _,axis=_schedule(rep,d,samples,query_work(samples,d),previous,
                         schema='v1_routed_suffix.1',field='axis',layers=range(layers))
        sequence=rep['batch_axis']['steps']
        require(all(len(s['reads'])==layers for s in sequence),'EP_STEP_LAYERS')
    else:
        sequence=[]
        for sample in samples:
            usage=sample['response']['usage']
            sequence.extend([dict(scheduled=[n],retained=[min(n,p['window']) if p else n])
                             for n in [usage['prompt_tokens']]+[1]*(usage['completion_tokens']-1)])
    routes=rep['routes']
    require(rep['ticket']==site['ticket'] and not rep['open_step'] and not rep['recovery_required']
            and rep['steps']==len(sequence) and not rep['unobserved'] and not rep['first_failure']
            and routes[:len(before)]==before and len(routes)==len(sequence)*layers,'EP_SEQUENCE')
    changes=Counter()
    paths=Counter()
    counts=Counter()
    valid=Counter()
    physical=Counter()
    hits=total=restored=0
    for i,record in enumerate(routes):
        step,layer=divmod(i,layers)
        entry=sequence[step]
        tail=p and entry['scheduled']!=entry['retained'] and layer>=p['start']
        widths=entry['retained'] if tail else entry['scheduled']
        rows=sum(widths)
        idx,kind=(layer-p['start'],'replay_cursor') if tail else (layer,'direct')
        if axis is not None:
            require(entry['reads'][layer]==[layer,idx,rows,record['assignment']],'EP_BATCH_BINDING')
        require((record['step'],record['layer'],record['rows'],record['physical'],record['mapping'])
                ==(step,layer,rows,idx,kind) and record['path']==d['paths'][idx]
                and record['k']==d['k'] and record['dispatch']=='TokenDispatcherWithAllGather'
                and record['consumers']==['grouped_matmul_swiglu_quant_v2','npu_grouped_matmul',
                    'npu_moe_token_unpermute','token_combine','finalize','_foreach_add[1][0]'],
                'EP_BINDING')
        local=local_rows(record,slots['start'],slots['stop'],d['experts'],widths)
        total+=local
        for role,e in zip(('w13','w2'),record['reads'],strict=True):
            path=record['path']
            count=e['changed']
            require(e['role']==role and e['consumer_reads']==1 and e['source_intact']
                    and e['fused']==(role=='w13') and e['valid']==local
                    and e['skipped']==record['allocation']-local and type(count) is int
                    and 0<=count<=local,'EP_READER')
            if role not in d['affected']:
                require(not count and e['reason']=='FUSED_SOURCE_UNEXPOSED','EP_OPAQUE')
            elif d['mode']=='previous':
                require(e['eligible']==record['adjacent'] and count==e['restored']<=e['eligible'],
                        'EP_RESTORED')
                restored+=count
            elif d['mode']=='shared_int8':
                require(axis is not None and role=='w13','EP_BATCH_MODE')
                both+=int(shared_gate(e,local,widths))
                single+=int(len(widths)==1)
                multi+=int(len(widths)>1)
            elif d['mode']!='transfer':
                require(max(e['codes'],e['scales'])<=count<=e['codes']+e['scales']
                        and e['members']==local_members(record,slots,widths),'EP_QUANT')
            hits+=int(count>0)
            changes[path]+=count
            counts[path+'.'+role]+=count
            paths[path]+=1
            valid[path]+=local
            physical[path]+=record['allocation']
    ev=rep['events']
    require(dict(paths)==rep['physical_reads'] and dict(valid)==rep['valid_rows']
            and dict(physical)==rep['physical_rows'] and dict(changes)==rep['changed_rows']
            and ev['readers']==2*len(routes)==rep['readers']==rep['attempts']['consumed']
            and ev['gate_activations']==ev['joins']==len(routes) and ev['steps']==len(sequence)
            and ev['changed_reads']==rep['attempts']['hits']==hits and ev['restored']==restored
            and ev['local_pairs_read']==2*total and not ev['failed'],'EP_TOTALS')
    missing=[path+'.'+role for path in d['paths'] for role in d['affected'] if not counts[path+'.'+role]]
    extra={}
    if axis is not None:
        extra['batch_axis']=axis
        if d['mode']=='shared_int8':
            extra['shared_scale']=dict(single_skips=single,eligible=multi,both_fields_changed=both)
    return dict(without_change=missing,totals=dict(counts),local=total,restored=restored,**extra,
                steps=len(sequence),target_reads=len(routes)*len(d['affected']),rank=site['rank'])


def peers(a,b,*,shared=False):
    for r,s in zip(a,b,strict=True):
        require(all(r[k]==s[k] for k in ('step','layer','physical','rows','mapping','k','allocation','ids'))
                and r['local']+s['local']==r['allocation'],'EP_PEER')
        if shared:
            l,rhs=[x['reads'][0]['domains'][0] for x in (r,s)]
            require(all(l[k]==rhs[k] for k in ('tokens','engine','members','scale_bits'))
                    and l['local']+rhs['local']==r['allocation'],'EP_SCALE_PEER')


def cycle(doc,apis,permit,contract,cfe,*,batched=False):
    from dcatpfi_tools.records import section
    from dcatpfi_tools.service_ep_inputs import FILTER, verify_group, prepared_shards
    from .qsa_producer_review import query_work
    name,public=contract['name'],contract['public']
    label=('cfe-' if cfe else 'dcat-')+public.split('.')[-1]
    prog='dcatpfi-registry' if cfe else 'dcat'
    args=[prog,'enable' if cfe else 'inject',section(public) if cfe else public,
          '--module-glob',FILTER['module_glob']]
    require(doc(label+'-open-command')['argv']==args,'EP_FILTER')
    result=review_cycle(doc,label,apis,permit,name,public,prog,producers=True)
    opened,clean=(doc(label+'-'+s)['evidence'] for s in ('open','clean'))
    sites=[opened['discovery'][str(r)] for r in (0,1)]
    verify_group(sites,[0,1])
    d=sites[0]['dispatch']
    shared=d['mode']=='shared_int8'
    require(batched==('batch_axis' in d) and (batched or not shared),'EP_PROFILE')
    require(d['version']==contract['version'] and d['temporary']==name
            and d['recovery']==contract['recovery'] and 'snapshot_capacity' not in opened
            and 'allocation_budget' not in opened
            and all(r['witness']==permit['targets'][name][str(r['rank'])] and
                    r['site']==opened['site']==clean['site'] for r in sites)
            and prepared_shards(opened['drained'],opened['discovery'],[0,1]),'EP_GRANT')
    proofs=[w['unmodified'] for w in opened['drained']]
    for phase in ('applied','verify'):
        require([r['operands'] for r in clean[phase]]==proofs and
                [r['scope'] for r in clean[phase]]==[s['ticket'] for s in sites],'EP_AUDIT')
    axes=[[],[]] if batched else [None,None]
    prior=[[],[]]
    samples=[]
    for i,wave in enumerate(result['waves']):
        samples.extend(doc(label+'-wave-'+str(i)))
        query_work(samples,d)
        workers=doc(label+'-query-'+str(i))['ranks']
        reps=[r['value']['report'] for r in workers]
        records=[verify_steps(r,s,samples,pr,axis)
                 for r,s,pr,axis in zip(reps,sites,prior,axes,strict=True)]
        if batched:
            axes=[r['batch_axis']['steps'] for r in reps]
            require(axes[0]==axes[1],'EP_PEER_SCHEDULE')
            if shared and not i:
                require(not any(wave['hits']),'EP_SINGLE_HIT')
        prior=[r['routes'] for r in reps]
        peers(*prior,shared=shared)
        wave['readers']=wave.pop('images')
    result.update(distribution=records,scope=d['selection'],producer_mode=d['mode'],
                  version=contract['version'],binding_coverage=len(d['paths']),operands=proofs,
                  change_domain='routed_temporary',affected=d['affected'],
                  change_on_all_paths=not any(p['without_change'] for p in records) and
                      (not shared or all(min(p['shared_scale'].values())>0 for p in records)),
                  readers=result.pop('images'),persistent=sum(min(w['hits'])>0 for w in result['waves'])>=2)
    return result
