"""Declarative resolution over real Worker facts. No stored layer numbers."""
import hashlib,json
from pathlib import Path

def require(ok,msg):
    if not ok:raise RuntimeError(msg)

def plan(model):
    require(model in ('v4','v41'),'MODEL')
    raw=Path(__file__).with_name(model+'.json').read_bytes()
    d=json.loads(raw)
    require(d['model']==model and d['schema']==1,'SCHEMA')
    ids=[x['row'] for x in d['cases']]
    require(ids and len(set(ids))==len(ids),'DUPLICATES')
    return d['cases'],hashlib.sha256(raw).hexdigest()

def resolve(case,facts):
    rule=case['rule']
    matched=[v for v in facts if all(v.get(k)==val for k,val in rule.items())]
    require(matched,'NO_SITE:'+str(rule))
    matched.sort(key=lambda v:v['layer'])
    require(len({v['layer'] for v in matched})==len(matched),'AMBIGUOUS_COMPONENT')
    require(case['select'] in ('first','last','only'),'SELECTION')
    if case['select']=='only':require(len(matched)==1,'NOT_UNIQUE')
    return matched[-1 if case['select']=='last' else 0]

def verify(rows,case,world):
    require(sorted(x['rank'] for x in rows)==list(range(world)),'RANK_SET')
    for x in rows:
        r=x['counts']
        require(r['restored'] and not r.get('failed') and not r.get('failures'),'RESTORE_OR_FAILURE')
        if case['owners']=='vocab' and not set(range(*x['geometry']['vocab'])).intersection(case['tokens']):
            require(r['non_owner'] and not any(r[k] for k in ('writes','reads','changed')),'NON_OWNER')
        else:
            require(r['writes']==r['reads']>0 and r['changed']>0,'EVIDENCE_MISSING')
            if case['owners']=='vocab':require(r['owned_tokens']==[t for t in case['tokens'] if t in range(*x['geometry']['vocab'])],'VOCAB')
            if case['restore']=='snapshot':
                b=r['bytes_check']
                require(len(b)==case['regions'] and all(t['bytes']>0 and t['before_sha256']==t['restored_sha256'] for t in b),'RESTORE_BYTES')
            if case['adapter']=='projection':require(r['consumer_inf'] and r['original_finite'] and r['written_inf'],'ADD')
