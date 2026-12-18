"""Independent replay of V1 single-sequence W4A8 AllGather input receipts."""
from collections import Counter

from .dedicated_review import review_cycle, require


def local_rows(record, start, stop, experts):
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
    pairs=set(ids[-1]).intersection(ids[-2]) if len(ids)>1 else set()
    require(record['adjacent']==sum(start<=i<stop for i in pairs),'EP_PREVIOUS')
    return len(ordered)


def verify_steps(rep, site, samples, before):
    d=site['dispatch']
    p=d['replay']
    layers=d['layers']
    slots=site['ownership']
    sequence=[]
    for sample in samples:
        usage=sample['response']['usage']
        sequence.extend([usage['prompt_tokens']]+[1]*(usage['completion_tokens']-1))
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
        full=sequence[step]
        tail=p and full>p['window'] and layer>=p['start']
        rows,idx,kind=(p['window'],layer-p['start'],'replay_cursor') if tail else (full,layer,'direct')
        require((record['step'],record['layer'],record['rows'],record['physical'],record['mapping'])
                ==(step,layer,rows,idx,kind) and record['path']==d['paths'][idx]
                and record['k']==d['k'] and record['dispatch']=='TokenDispatcherWithAllGather'
                and record['consumers']==['grouped_matmul_swiglu_quant_v2','npu_grouped_matmul',
                    'npu_moe_token_unpermute','token_combine','finalize','_foreach_add[1][0]'],
                'EP_BINDING')
        local=local_rows(record,slots['start'],slots['stop'],d['experts'])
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
            elif d['mode']!='transfer':
                require(max(e['codes'],e['scales'])<=count<=e['codes']+e['scales']
                        and e['members']==int(local>0),'EP_QUANT')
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
    return dict(without_change=missing,totals=dict(counts),local=total,restored=restored,
                steps=len(sequence),target_reads=len(routes)*len(d['affected']),rank=site['rank'])


def peers(a,b):
    for r,s in zip(a,b,strict=True):
        require(all(r[k]==s[k] for k in ('step','layer','physical','rows','mapping','k','allocation','ids'))
                and r['local']+s['local']==r['allocation'],'EP_PEER')


def cycle(doc,apis,permit,contract,cfe):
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
    prior=[[],[]]
    samples=[]
    for i,wave in enumerate(result['waves']):
        samples.extend(doc(label+'-wave-'+str(i)))
        query_work(samples,d)
        workers=doc(label+'-query-'+str(i))['ranks']
        reps=[r['value']['report'] for r in workers]
        records=[verify_steps(r,s,samples,pr) for r,s,pr in zip(reps,sites,prior,strict=True)]
        prior=[r['routes'] for r in reps]
        peers(*prior)
        wave['readers']=wave.pop('images')
    result.update(distribution=records,scope=d['selection'],producer_mode=d['mode'],
                  version=contract['version'],binding_coverage=len(d['paths']),operands=proofs,
                  change_domain='routed_temporary',affected=d['affected'],
                  change_on_all_paths=not any(p['without_change'] for p in records),
                  readers=result.pop('images'),persistent=sum(min(w['hits'])>0 for w in result['waves'])>=2)
    return result
