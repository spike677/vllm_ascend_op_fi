"""Read-back of the three real TP2 requests. No activation or product imports."""
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import torch

PUBLIC='quant.previous_token_scale'
INTERNAL='b3.row31.previous_token_scale'
PHASES=('baseline','active','restored')
FILES=('dump.json','stack.json','construct.json')
FIELDS=('dqcode','dqscale','qmmcode','qmmscale','result')


def check(ok,why):
    if not ok:
        raise ValueError(why)


def load(file):
    return json.loads(file.read_bytes())


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def bits(a,b):
    return a.dtype==b.dtype and tuple(a.shape)==tuple(b.shape) and torch.equal(
        a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))


def verify_steps(records):
    for phase in PHASES:
        frames=[f for f in records if f['phase']==phase]
        check(len(frames)==8,'SCHEDULE')
        slot=None
        offset=None
        for n,f in enumerate(frames):
            r=f['rows']
            check(r['status']==r['token_row_status']=='OBSERVED' and len(r['request_ids'])==1,'REQUEST')
            rid,=r['request_ids']
            key=(rid,r['request_to_state_slot'][rid])
            if not n:
                slot=key
            check(slot==key and r['request_to_row']=={rid:0},'LIFETIME')
            p=f['positions']
            check(r['token_row_ranges']=={rid:[0,len(p)]} and p and p==list(range(p[0],p[0]+len(p))),
                  'AXIS')
            check((not n and len(p)>1) or (n and len(p)==1 and p[0]==offset),'CONTIGUOUS')
            offset=p[-1]+1
    check([x['step'] for x in records]==list(range(24)) and
          [x['phase'] for x in records]==[p for p in PHASES for _ in range(8)], 'PHASE_STEPS')


def raw_edge(frame, file, rows, tails, counters, comparisons, detail):
    check(digest(file)==frame['operands_sha256'],'OPERAND_SHA')
    values=torch.load(file,map_location='cpu',weights_only=True)
    items={(r['layer'],r['role']):r for r in frame['record']}
    check(len(items)==len(frame['record'])==2*len(rows) and
          set(values)=={r['name']+k for r in items.values() for k in FIELDS},'CLOSED_TRACE')
    phase=frame['phase']
    positions=frame['positions']
    req,=frame['rows']['request_ids']
    n=len(positions)
    sources=set()
    for owner in rows:
        layer=owner['layer']
        got={}
        for role in ('qkv','qsa_index'):
            rec=items[layer,role]
            q,s,x,z,y=(values[rec['name']+k] for k in FIELDS)
            size=rec['rows']
            width=sum(owner['main']['columns']) if role=='qkv' else owner['index']['columns']
            check(q.dtype==x.dtype==torch.int8 and s.dtype==z.dtype==torch.float32
                  and q.ndim==2 and n<=size<=len(q) and s.numel()==len(q)
                  and z.numel()==size and tuple(y.shape)==(size,width)
                  and y.is_floating_point() and bool(y.isfinite().all()),'EDGE_SHAPE')
            check(bits(x,q[:size]),'CODE')
            s,z=s.reshape(-1),z.reshape(-1)
            check(bits(s[n:size],z[n:]),'PADDING')
            if role=='qsa_index' or phase!='active':
                check(bits(z,s[:size]),'CONTROL')
            got[role]=(rec['producer'],q,s,z,y)
        producer,q,s,actual,y=got['qkv']
        other,qi,si,zi,yi=got['qsa_index']
        check(producer==other and producer not in sources and bits(q,qi) and bits(s,si),'PAIR')
        sources.add(producer)
        acc=counters[phase,layer]
        any_changed=False
        for i,p in enumerate(positions):
            current=s[i:i+1]
            k=phase,layer,req
            prev=tails.get(k)
            usable=False
            if not prev or prev[0]!=p-1:
                mode='no_donor'
            elif not all(math.isfinite(v) and v>0 for v in (float(prev[1].item()),float(current.item()))):
                mode='invalid_scale'
            else:
                usable=True
                mode='same_scale' if bits(prev[1],current) else 'changed_scale'
            expected=prev[1] if usable and phase=='active' else current
            check(bits(expected,actual[i:i+1]),'PREDECESSOR_OR_ORIGINAL')
            tails[k]=(p,current.clone())
            acc['rows']+=1
            changed=not bits(current,actual[i:i+1])
            if phase=='active':
                acc[mode]+=1
                acc['cross_step']+=int(usable and i==0)
                acc['cross_changed']+=int(changed and i==0)
                any_changed |= changed
            acc['delivered_changes']+=int(changed)
            detail.append(dict(phase=phase,step=frame['step'],layer=layer,position=p,
                               source=p-1 if usable else None,role='qkv',
                               outcome=mode if phase=='active' else 'control',
                               current=float(current.item()),delivered=float(actual[i].item()),
                               index=float(zi[i].item()),changed=changed))
        acc['steps']+=1
        acc['changed_steps']+=int(any_changed)
        key=(frame['step']%8,layer)
        if phase=='baseline':
            comparisons[key]=(q[:n].clone(),s[:n].clone(),y[:n].clone(),yi[:n].clone())
        else:
            bq,bs,by,bi=comparisons[key]
            if bq.shape==q[:n].shape:
                same=(q[:n]==bq).all(1)&(s[:n]==bs)
                acc['same_dq_rows']+=int(same.sum())
                acc['same_dq_main_delta']+=int(((y[:n]!=by).any(1)&same).sum())
                acc['same_dq_index_delta']+=int(((yi[:n]!=bi).any(1)&same).sum())


def check_commands(root):
    cmds={}
    for label,args in (('show',['show',PUBLIC]),('enable',['inject',PUBLIC]),('ready',['query',PUBLIC]),
                       ('query',['query',PUBLIC]),('clean',['clean',PUBLIC]),('disabled',['query'])):
        argv=load(root/('scale-'+label+'-command.json'))
        x=load(root/('scale-'+label+'.json'))
        check(argv['exit']==x['exit_code']==0 and argv['argv']==['dcat',*args], 'CLI_'+label)
        cmds[label]=x
    active=cmds['enable']['active_key']
    check(active and all(cmds[label]['active_key']==active for label in ('ready','query')), 'KEY')
    check(cmds['disabled']['active_key'] is None and cmds['clean']['recovery_proven'],'OFF')
    for label in ('scale-before','scale-idle','scale-final','ending'):
        idle=load(root/(label+'.json'))
        check(idle['active_key'] is None and idle['exit_code']==0 and
              [r['rank'] for r in idle['ranks']]==[0,1] and
              all(r['ok'] and r['value']['report']==dict(idle=True,pins=0) for r in idle['ranks']),
              'AUDIT_'+label)
    for label in ('ready','query','clean'):
        check([r['rank'] for r in cmds[label]['ranks']]==[0,1],'MISSING_'+label)
    check(all(r['bytes_verified'] and r['idle_audit'] for r in cmds['clean']['ranks']),'READBACK')
    service,owner,generation,name=active['key']
    check(name==INTERNAL==active['name'] and service==cmds['query']['service']==cmds['disabled']['service']
          and active['owner']==owner,'ACTIVE_IDENTITY')
    for label,action in [('enable','enable'),('clean','disable')]:
        check(cmds[label]['evidence']['stamp']==dict(service=service,owner=owner,generation=generation,
                action=action) and cmds[label]['outcome']=='applied','TRANSITION')
    clean=cmds['clean']
    calls=clean['evidence']['calls']
    expected={'pause_generation':[None],'reset_prefix_cache':[True],
              'reset_encoder_cache':[None],'resume_scheduler':[None]}
    check([x['method'] for x in calls if x['method'] in expected]==list(expected)
          and all(x['results']==expected[x['method']] for x in calls if x['method'] in expected),'DRAIN')
    check(all(r['ok'] and r['restored'] and r['synchronized'] and r['binding'] is None
              and r['bindings']==r['owners']==r['hooks']==r['leases']==0
              and r['report']==dict(idle=True,pins=0) and r['encoder']['request_inputs']==0
              and not any(r['encoder']['caches'].values()) for r in clean['ranks']),'RELEASE_AUDIT')
    return cmds


def review(root):
    start,=load(root/'startup.json')
    check(start['members']==[0,1] and start['tp_groups']=={'0':[0,1]} and
          [r['rank'] for r in start['identity']]==[0,1] and
          all(r['tp']==[0,1] and r['runtime']['dp']==1 and r['profile']=='q4-tp2'
              for r in start['identity']), 'TP2')
    cmds=check_commands(root)
    run=cmds['query']['service']
    grant=load(root/'permit-scope.json')
    check(run==start['frontend']['run']==load(root/'completed.json')['run']
          and set(grant['targets'])=={INTERNAL} and
          all(row['service']==run for row in cmds['clean']['ranks']),'SERVICE')
    groups={}
    results={}
    for phase in PHASES:
        item,=load(root/f'scale-{phase}.json')
        check(len(item['tokens'])==8,'INFERENCE')
        results[phase]=item
    check(len({x['input_sha256'] for x in results.values()})==1,'SAME_INPUT')
    details=[]
    axis=None
    for rank in (0,1):
        worker=start['identity'][rank]
        source=start['sites'][rank]['sites'][INTERNAL]
        obs=root/'scale-observation'/f'worker-{rank}'
        header=load(obs/'identity.json')
        check(source['rank']==rank and source['witness']==grant['targets'][INTERNAL][str(rank)]
              and grant['boots'][str(rank)]==worker['boot']==cmds['clean']['ranks'][rank]['boot'],
              'MEMBER_GRANT')
        d=source['dispatch']
        layers=d['geometry']['layers']
        check(header['rank']==rank and header['boot']==worker['boot'] and header['tp']==[0,1]
              and header['manifest']==d['manifest'] and header['installed_before_session']
              and header['stores_weights'] is False and header['task']=='statistics','BOOT')
        check(sorted(a['layer'] for a in source['ownership'])==layers and
              d['scale_edge']['selector']=='eligible_pairs' and len(set(layers))==len(layers)>0,'LAYERS')
        paths={x['layer']:x for x in d['readers']}
        check(set(paths)==set(layers) and set(header['reader'])==
              {x[k] for x in paths.values() for k in ('qkv','index')},'DECLARED')
        for owner in source['ownership']:
            layer=owner['layer']
            for k,width in (('qkv',sum(owner['main']['columns'])),('index',owner['index']['columns'])):
                w=header['reader'][paths[layer][k]]
                check(w['layer']==layer and w['shape'][-1]==width,'SHARD')
        frames=[json.loads(x) for x in (obs/'frames.jsonl').read_bytes().splitlines()]
        verify_steps(frames)
        phases=[(x['phase'],x['rows']['request_ids'],x['positions']) for x in frames]
        check(all(len(ids)==1 and ids[0].startswith(results[phase]['response']['id']+'-')
                  for phase,ids,_ in phases) and len({x[1][0] for x in phases})==3, 'REQUEST_JOIN')
        if axis is None:
            axis=phases
        check(axis==phases,'TP_REQUEST_ORDER')
        tails,comparisons={},{}
        counts={(phase,layer):Counter() for phase in PHASES for layer in layers}
        detail=[]
        for f in frames:
            raw_edge(f,obs/'private'/('step'+str(f['step'])+'.pt'),source['ownership'],
                     tails,counts,comparisons,detail)
        report=cmds['query']['ranks'][rank]['value']['report']
        receipt=cmds['clean']['evidence']['applied'][rank]
        check(report['ticket']==source['ticket'] and report['steps']==8
              and report['first_failure'] is None and not report['recovery_required']
              and not report['open_step'] and not report['scale_history']['pending']
              and receipt['scale_history_released'] and receipt['final']==report,'HANDOFF')
        for l,row in paths.items():
            proof=report['scale_history']['producers'][row['qkv']]
            c=counts['active',l]
            check(proof['index']==row['index'] and proof['shared_steps']==c['steps']==8 and
                  proof['target_rows']==c['rows'] and c['cross_changed']>0
                  and all(proof.get(k,0)==c[k] for k in ('no_donor','invalid_scale','same_scale',
                  'changed_scale','cross_step','cross_changed','changed_steps'))
                  and all(report['physical_reads'][row[r]]==8 for r in ('qkv','index'))
                  and report['changed_rows'][row['qkv']]==c['changed_scale']
                  and report['changed_rows'][row['index']]==0, 'RECONCILE_'+str(l))
        groups[rank]=dict(boot=worker['boot'],ticket=report['ticket'],ownership=source['ownership'],
                          readers=header['reader'],layers=layers,
                          phases={p:dict(per_layer={l:dict(counts[p,l]) for l in layers},
                                   totals=dict(sum((counts[p,l] for l in layers),Counter())))
                                  for p in PHASES})
        details.extend(dict(x,rank=rank) for x in detail)
    check(groups[0]['layers']==groups[1]['layers'],'TP_LAYERS')
    one,two=groups[0],groups[1]
    for i in one['layers']:
        a,b=[next(o for o in r['ownership'] if o['layer']==i) for r in (one,two)]
        check(a['index']==b['index'] and a['index']['layout']=='replicated' and
              a['main']['columns']==b['main']['columns'] and
              all(a['main'][k][0]==0 and a['main'][k][1]==b['main'][k][0]>0 and
                  b['main'][k][1]==d['geometry'][k] for k in ('q','kv')),'TP_SHARD')
    check(load(root/'state.json')['phase']=='FINISHED' and load(root/'release.json')['completed']==1
          and load(root/'release.json')['removed'] and not (root/'exit-isolated.json').exists(),'RELEASE')
    return dict(public=PUBLIC,logical_rows={p:sum(len(x[2]) for x in axis if x[0]==p) for p in PHASES},
                phases=results,ranks=groups,activation_edges=details,paired_request_axis=True,
                run=run,generation=cmds['query']['active_key']['key'][2],
                cleanup=[{k:r[k] for k in ('rank','boot','synchronized','idle_audit','bytes_verified',
                            'hooks','owners','leases','bindings','encoder','operands','restored')}
                         for r in cmds['clean']['ranks']],
                cache_calls=[x['method'] for x in cmds['clean']['evidence']['calls'] if
                             x['method'].startswith('reset_')],
                raw_readers_verified=True,device='124/A2 TP2',scope='shared QSA main only')
