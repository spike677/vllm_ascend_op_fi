"""Offline ingestion: only facts cross the boundary. Claims are recomputed locally."""
import hashlib
import json
from pathlib import Path
import sys
import argparse
import io
import re
import zipfile
from v4_1214 import OUT as O,pack,sha
from routes18 import group,check,stages,LEVELS,reconcile,policy
F=O/'field18'
sys.path.insert(0,str(F))
from return18 import package

def rankset(rows,ids):
    res={w['rank']:w for w in rows}
    check(len(res)==len(rows) and set(res)==set(ids),'RANK_SET')
    for rank,w in res.items():
        check(ids[rank]==w['pid'] and not w.get('error') and w.get('ok',True) is True,'WORKER_CHANGED')
    return res

def tokens(a,batch=1):
    t=sorted(a['choices'],key=lambda x:x['index'])
    check([v['index'] for v in t]==list(range(batch)),'CHOICE_SET')
    check(all(v['tokens'] and all(type(n)==int and n>=0 for n in v['tokens']) for v in t),'TOKENS')
    return [v['tokens'] for v in t]

def counts(i,w,live):
    check(w['restored'] is True and not any(w.get(k) for k in ('pending','failed','failures','gap','error')),'NOT_RESTORED')
    non=w.get('non_owner',False)
    if non:
        check(i==12 and not any(w[k] for k in ('reads','writes','changed')),'NON_OWNER')
    else:
        check(w['reads']>0,'CONSUMER')
        if live:check(w['changed']>0 and w['writes']>0,'NO_WRITE')
        else:check(w['changed']==w['writes']==0,'OBSERVATION_WROTE')
    proofs=w.get('proof',w.get('bytes_check',[]))
    if live and i in (2,12,21) and not non:
        b=w.get('restored_bytes',[])
        check(bool(proofs) or (len(b)==2 and b[0]==b[1] and b[0]),'MISSING_BYTES')
    for p in proofs:
        check(p['bytes']>0 and p['before_sha256'] and p['before_sha256']==p['restored_sha256'],'RESTORE_BYTES')
    return [w['writes'],w['reads'],w['changed']]

def bind(spec,w):
    check(w['version']==spec['version'],'VERSION_DRIFT')
    check(set(w['files'])==set(spec['files']),'SOURCE_INVENTORY')
    check(not w.get('missing') and not w.get('blocked'),'BLOCKED')
    check(policy(spec,w)['route']==w['route'],'POLICY')
    i=spec['row']
    if i in (2,12,21):check(w.get('snapshot') is True,'NO_SNAPSHOT')
    if i in (14,15,26,28,40,41):check(w.get('cache_private') is True,'CACHE')
    if i==38:check(w.get('collective_safe') is True,'COLLECTIVE')

def qkv_bytes(layout,w):
    height,width=layout['shape']
    check(height>0 and width>0 and layout['dtype']=='torch.int8' and len(w['proof'])==1 and
          w['proof'][0]['bytes']==height*width and w['written']!=w['proof'][0]['before_sha256'] and
          w['steps'] and all(x['scale'] and x['output'] for x in w['steps']),'QKV_RESTORE')

def validate_q(i,s,env,t):
    workers=env['workers']
    members=group([x['runtime'] for x in workers])
    ids={w['rank']:w['pid'] for w in workers}
    check(len(ids)==len(members)==env['host']['launch']['tp'] and set(ids)==set(members),'WORKERS')
    check(len(set(w['device'] for w in workers))==len(ids) and all(w['idle'] for w in workers),'NOT_IDLE')
    check(env['profile']==s['implementation']['spec']['profile'],'PROFILE')
    selected=rankset(t['discovery'],ids)
    route=reconcile(list(selected.values()),members)
    check(route==t['execution']['route'] and route!=LEVELS[3],'EXECUTION_ROUTE')
    for w in selected.values():bind(s,w)
    check(t['execution']['steps']==list(stages(route)) and t['execution']['version']==s['version'],'STEP_PLAN')
    check(set(ids)=={w['rank'] for w in env['inventory']} and all(
        set(w['rows'])==set(map(str,range(1,42))) for w in env['inventory']),'INVENTORY')
    for x in workers:
        rt=x['runtime']
        check(x['rank']==rt['rank'] and x['pid']==rt['pid'] and x['tp']==rt['tp'] and x['ep']==rt['ep'],'IDENTITY')
        check(x['model_artifact_manifest_sha256']==env['host']['model_artifact_manifest_sha256'],'MODEL')
    fp=env['field_sha256']
    check(t['result']['reviewed_sha']==fp and t['result']['complete'],'INCOMPLETE')
    size=8 if i==10 else 1
    base=t['long-base0' if i==6 else 'base0']
    b=tokens(base,size)
    phases={}
    seen=set()
    controls=[]
    for n in range(3):
        obj=t[('long-' if i==6 else '')+'base'+str(n)+('-chat' if i in (16,17,32) else '')]
        check(obj['id'] and obj['id'] not in seen,'REFERENCE_REQUEST')
        seen.add(obj['id'])
        controls.append(tokens(obj,size))
        if i in (16,17,32):check(tokens(obj)==tokens(t['base'+str(n)]),'CHAT_BASE')
        check(all(len(q)==4 for q in tokens(obj,size)),'BASE_GENERATION')
    for step in stages(route):
        key=str(i)+'-'+step
        arm,close,audit=(rankset(t[step+'-'+n],ids) for n in ('arm','close','audit'))
        for rank,w in close.items():
            check(w['mode']==i and w['owner']==arm[rank]['owner']=='field-'+fp[:16]+'-'+key,'OWNER')
            check(w['site']==arm[rank]['site']==selected[rank]['site'],'TARGET')
            check(audit[rank]['idle'] is True,'AUDIT')
            for x in (w,arm[rank],audit[rank]):
                check(x['tp']==members and x['tp_rank']==members.index(rank),'MEMBERSHIP')
            if not w.get('non_owner'):check(w['calls']>0 and w['steps'],'CALL_EVIDENCE')
            if i in (6,22):
                for x in w['steps']:
                    # source describes the proposed map in both passes. Compare actual table bytes.
                    pos,src,delta=([4095,4096,4097],[4095,0,1],[False,True,True]) if i==6 else ([x['length']-1],[x['length']-2],[True])
                    check(x['rows']==pos and x['source']==src,'ROPE_MAPPING')
                    check(len(x['table'])==len(x['before'])==len(pos),'TABLE_SIZE')
                    check([a!=b for a,b in zip(x['table'],x['before'])]==([False]*len(pos) if step=='observe' else delta),'ROPE_BYTES')
            if i in (14,40):
                for x in w['steps']:
                    slots=x['slots']
                    check(len(slots)==len(set(slots))==2 and min(slots)>=0 and x['before']==x['restored'],'KV_RESTORE')
                    check(x['mapping']==(slots[::-1] if i==40 and step!='observe' else slots),'KV_ORIGIN')
                    if step=='observe':check(x['before']==x['written'],'KV_OBSERVE')
            if i in (16,17,32):
                from review_qvision17 import check as vision_check
                for event in w['steps']:vision_check(i,event,step!='observe')
            if step!='observe' and not w.get('non_owner'):
                if i==2:qkv_bytes(selected[rank]['layout'],w)
                if i in (3,6,9,14,15,18,20,22,30,31,37,40):
                    from review_qkv17 import deviation
                    check(deviation(i,w),'TENSOR_OR_CONSUMER')
                if i in (11,21):check(any(x['dynamic'] and x['output'] for x in w['steps']),'QMM')
                if i==12:check(any(x['output'] and 'logit' in x for x in w['steps']),'HEAD')
                if i==13:check(any(x['input']!=x['modified'] and x['reader'] and x['ids'] and x['weights'] and x['output'] for x in w['steps']),'SELECT_EXPERTS')
                if i in (19,39):check(all(x['reader']=='tp.all_gather' and x['output'] and x['contracted_k']==(32 if i==39 else workers[0]['runtime']['config']['hidden_size']) for x in w['steps']),'READ_GATHER')
                if i==28:check(any(x['used']==x['replay']!=x['normal'] and x['denominator']==2 and x['valid']==[0] and x['reader'] for x in w['steps']),'DENOMINATOR')
            if i==23 and step!='observe':
                check(any(x['inf'] and x['reader'] for x in w['steps']),'INF_CONSUMER')
            if i==38:check(audit[rank]['native_idle'],'NATIVE')
            if i==12:
                lo,hi=w['vocab']
                check((lo<=w['token']<hi)==(not w.get('non_owner')),'VOCAB')
        check(sum(not w.get('non_owner') for w in close.values())==(1 if i==12 else len(members)),'OWNERS')
        if i==10:
            frames=[[v['frame'] for v in w['steps']] for w in close.values()]
            check(all(v==frames[0] for v in frames) and any(len(a['ids'])==8 for a in frames[0]),'B8')
            for w in close.values():
                for x in w['steps']:
                    f=x['frame']
                    check(len(x['output'])==len(f['ids'])==len(set(f['ids'])) and all(x['output']),'BATCH_OUTPUT')
                    check(sum(v-u for u,v in f['ranges'].values())==f['count'],'BATCH_RANGES')
                    if step!='observe':
                        check(x['scale']>0 and [v['id'] for v in x['per_request']]==f['ids'],'BATCH_SCALE')
                    else:check(x['q_before']==x['q_used'] and x['scale_before']==x['scale_used'],'BATCH_OBSERVATION')
        if i in (7,26):
            from qchecks17 import validate
            for w in close.values():validate(i,w,step!='observe')
        if i==37 and step!='observe':
            for w in close.values():
                check(w['steps'] and all(f['same_storage'] and f['scale_original']==f['scale_passed'] for f in w['steps']),'SCALE')
        if i==38:
            seq=[]
            for w in close.values():
                check(w['steps'] and all(v['caller_preserved'] and v['log_sha256'] for v in w['steps']),'HCCL')
                seq.append([(x['log'][0]['order'],x['log'][0]['count']) for x in w['steps']])
                for x in w['steps']:
                    check(all(t['symbol']=='HcclAllReduce' and not t['result'] and t['pid']==w['pid'] for t in x['log']),'HCCL_ID')
                    if step!='observe':
                        check(x['quantized']==x['reference'] and x['scale']==x['expected_scale'] and x['changed']>0 and
                            x['log'][0]['phase']=='quantized_before_real_hccl','HCCL_INT8')
            check(all(order==seq[0] for order in seq),'COLLECTIVE_SEQUENCE')
        for label in (step,step+'-health'):
            req=t[label+'-chat'] if i in (16,17,32) else t[label]
            check(req['id'] and req['id'] not in seen,'NEW_REQUEST')
            seen.add(req['id'])
            if i in (16,17,32):check(tokens(req)==tokens(t[label]),'CHAT')
        body=tokens(t[step],size)
        health=tokens(t[step+'-health'],size)
        check(all(len(tok)==4 for tok in body+health),'GENERATION')
        if step=='observe':controls.extend((body,health))
        phases[step]=dict(counts={str(k):counts(i,w,step!='observe') for k,w in close.items()},
            observed_tokens=body,changed=[n for n,v in enumerate(body) if v!=b[n]],restored_tokens=health==b,
            healthy_tokens=health,health_exact_controls=[n for n,c in enumerate(controls) if c==health],
            outside_observations=body not in controls,idle=True,service_request=True)
    return dict(route=route,phases=phases,control_tokens=controls,site=next(iter(selected.values()))['site'])

def validate_ds(i,s,env,t):
    scan=t['scan-identity']
    ids={w['rank']:w['pid'] for w in scan}
    group([r['runtime'] for r in scan])
    first=rankset(scan,ids)
    route=reconcile([dict(w['discovery'],rank=w['rank']) for w in scan],list(ids))
    check(route==t['route']['route'] and route!=LEVELS[3],'ROUTE')
    case=s['implementation']['spec']
    pair=case['adapter']=='paired'
    site=scan[0]['target']['site']
    for w in scan:bind(s,w['discovery'])
    check(t['route']['version']==s['version'],'VERSION_DRIFT')
    check(len({w['boot'] for w in scan})==len(scan) and len({w['session'] for w in scan})==1,'BOOT')
    phases={}
    for root in (['trial-',''] if route==LEVELS[2] else ['']):
        base=tokens(t[root+'base'])
        check(base==tokens(t[root+'repeat']),'BASE')
        if root and not pair:
            observer=rankset(t[root+'untrace'],ids)
            check(all(w['trace']['removed'] and w['trace']['seen'] and w['trace']['writes']==0 for w in observer.values()),'OBSERVE')
            if i in (13,23):
                expected='_select_experts' if i==13 else 'npu_quant_matmul'
                for w in observer.values():
                    example=w['trace']['example']
                    check(example['operator']==expected and example['site']==site,'OPERATOR_IDENTITY')
        for pre in (['control-',''] if pair else ['']):
            k=root+pre
            for op in ('identity','arm','disarm','clean','verify'):
                ranks=rankset(t[k+op],ids)
                for rank,w in ranks.items():
                    ref=first[rank]
                    check(w['op']==op and w['boot']==ref['boot'] and w['geometry']==ref['geometry'] and
                          w['session']==ref['session'] and w['idle']==(op in ('identity','clean','verify')),'SESSION_STATE')
                    if op in ('identity','arm','verify'):check(w['target']==ref['target'] and w['target']['site']==site,'SITE')
                    if op=='disarm' and i==12:
                        lo,hi=w['geometry']['vocab']
                        owned=[x for x in case['tokens'] if lo<=x<hi]
                        check(w['counts'].get('owned_tokens',[])==owned and bool(owned)!=bool(w['counts'].get('non_owner')),'VOCAB')
            close=rankset(t[k+'disarm'],ids)
            target=t[root+'result']
            if not pre:
                check(target['site']==scan[0]['target'] and target['before']==base[0][0] and
                      len(base[0])==1 and target['fault']==tokens(t[k+'fault'])[0][0] and target['after']==tokens(t[k+'after'])[0][0],'RESULT')
            if pair:
                for rank,w in close.items():
                    a=w['counts']
                    check(a['owner']==w['session'] and a['mode']==i and a['site']==site,'PAIR')
            for label in (k+'fault',k+'after'):
                check(t[label]['usage']['prompt_tokens']==len(case['request']['prompt']) and
                      t[label]['usage']['completion_tokens']==1 and len(tokens(t[label])[0])==1,'REQUEST_SCOPE')
            phases[k or 'inject']=dict(counts={str(rank):counts(i,w['counts'],not pre) for rank,w in close.items()},
                changed=tokens(t[k+'fault'])!=base,restored_tokens=tokens(t[k+'after'])==base,idle=True)
            check(phases[k or 'inject']['restored_tokens'],'TOKEN_RECOVERY')
        check(t[root+'result']['variant']==case['variant'] and t[root+'result']['row']==i,'ROW')
    return dict(route=route,phases=phases,site=site)

def inventory(env):
    """Check the first DS scan or the separate Qwen inventory, independently of row outcomes."""
    try:
        if env['model']=='q4':
            members=[w['rank'] for w in env['workers']]
            snapshots=[(w['rank'],w['rows']) for w in env['inventory']]
        else:
            scans=[x['facts'].get('scan-identity',[]) for x in env['rows'].values()]
            source=next(scan for scan in scans if any('inventory' in w for w in scan))
            members=[w['rank'] for w in source]
            if not all(sorted(w['rank'] for w in scan)==sorted(members) for scan in scans if scan):
                return {}
            snapshots=[(w['rank'],w['inventory']) for w in source]
        keys={str(i) for i in range(1,42)}
        if not members or len(set(members))!=len(members) or sorted(members)!=sorted(r for r,d in snapshots):
            return {}
        if not all(set(d)==keys for rank,d in snapshots):return {}
        return {str(r):{k:d[k]['discovery'] for k in d} for r,d in snapshots}
    except (StopIteration,KeyError,TypeError,AttributeError,ValueError):
        return {}

def fingerprint(data):
    return sha(json.dumps(data,sort_keys=True,separators=(',',':')).encode())

def one(bundle,line,blue=False):
    check(__debug__,'INTERPRETER')
    expected,raw=line.rstrip(b'\r\n').split(b' ',1)
    check(expected.decode()==sha(raw),'FACT_HASH')
    env=json.loads(raw)
    check(package(env).rstrip(b'\n')==line.rstrip(b'\r\n'),'FACT_FORMAT')
    m=env['model']
    check(env['schema']=='field-facts-18' and m in ('q4','v4','v41'),'SCHEMA')
    prefix='' if m=='q4' else 'increment/'
    data=Path(bundle).read_bytes()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        check(sha(z.read(prefix+'SHA256SUMS'))==env['kit'],'WRONG_KIT')
        manifest=json.loads(z.read(prefix+'manifest18.json'))
        if m!='q4' and not blue:
            check(env['host']['kit']==sha(z.read('yellow-kit/SHA256SUMS')),'WRONG_BASE')
    review={w['row']:w for w in json.loads((O/('active41-'+m+'.json')).read_bytes())['rows']} if m!='v4' else {}
    scan=inventory(env)
    report=dict(run=env['run'],model=m,source='blue' if blue else 'field',
           zip_sha256=sha(data),facts_sha256=sha(raw),rows={},qualification_granted=False,
           discovery=bool(scan),discovery_by_rank=scan,failure=bool(env.get('failure')))
    for key,x in env['rows'].items():
        i=int(key)
        s=manifest[key]
        check(str(i)==key and 1<=i<=41 and x['version']==s['version'],'UNKNOWN_IMPLEMENTATION')
        t=x['facts']
        check(re.fullmatch('[a-f0-9]{64}',x['evidence_sha256']),'EVIDENCE_SHA')
        row=dict(version=x['version'],evidence_sha256=x['evidence_sha256'],provisional=s['provisional'],
                 mechanism_review=review.get(i,{}).get('mechanism'),observed=False)
        report['rows'][key]=row
        try:
            if 'trial-blocked' in t:
                row.update(status='BLOCKED',diagnostic='trial: '+str(t['trial-blocked']['reason'])[:96])
                continue
            if 'blocked' in t or 'failure' in t or 'result' not in t:
                row.update(status='BLOCKED' if 'blocked' in t else 'INCOMPLETE',diagnostic=next((k for k in ('blocked','failure','scan-identity') if k in t),'NO_RESULT'))
                continue
            result=(validate_q if m=='q4' else validate_ds)(i,s,env,t)
            binding=env.get('workers',t.get('scan-identity'))
            field=fingerprint([env['host'],binding])
            row.update(result,observed=True,status='OBSERVED',binding_sha256=field,
                field_difference=result['route']!=LEVELS[0])
        except (KeyError,ValueError,TypeError,AssertionError,IndexError,AttributeError) as e:
            row.update(status='NEEDS_REVIEW',diagnostic=type(e).__name__+' '+str(e)[:140])
    report['observed']=[i for i in range(1,42) if report['rows'].get(str(i),{}).get('observed')]
    report['provisional']=[i for i in report['observed'] if report['rows'][str(i)]['provisional']]
    report['field_difference']=[i for i in report['observed'] if report['rows'][str(i)]['field_difference']]
    return report

def record(bundle,src,ledger,blue=False):
    line=Path(src).read_bytes()
    rec=one(bundle,line,blue)
    root=Path(ledger)/rec['model']/rec['facts_sha256']
    root.mkdir(parents=True,exist_ok=True)
    dest=root/'facts.txt'
    if dest.exists():check(dest.read_bytes()==line,'CONFLICT')
    else:
        with dest.open('xb') as f:f.write(line)
    h=sha(pack(rec))
    location=root/(h[:24]+'.json')
    if not location.exists():
        with location.open('xb') as f:f.write(pack(rec))
    check(sha(location.read_bytes())==h,'LEDGER')
    return rec

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('bundle',type=Path)
    p.add_argument('src',type=Path)
    p.add_argument('ledger',type=Path)
    a=p.parse_args()
    r=record(a.bundle,a.src,a.ledger)
    print(r['model'],r['facts_sha256'],r['observed'],'provisional',r['provisional'],'different',r['field_difference'])
    for k,v in r['rows'].items():
        if not v['observed']: print(k,v['status'],v.get('diagnostic'))
    if r['failure'] or len(r['observed'])!=len(r['rows']):raise SystemExit(2)
