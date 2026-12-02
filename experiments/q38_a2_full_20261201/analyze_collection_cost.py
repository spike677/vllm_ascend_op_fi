"""Measure retained originals; missing historical clocks stay explicitly null."""
import argparse,gc,hashlib,json
from pathlib import Path


def size(value):
    return sum(len(c.encode('utf-8')) for c in json.JSONEncoder(ensure_ascii=False,sort_keys=True,separators=(',',':')).iterencode(value))


def analyze(directory):
    directory=Path(directory);source=json.loads((directory/'sources.json').read_bytes())
    result=dict(source=source['remote'],mechanisms={},large_originals=[],non_request_seconds={
        k:None for k in ('startup','census','canary','negative_and_audit','api_prompt_logprobs','write','download')},
        non_request_top3=None,limitation='Historical originals have no separate interval clocks for these operations; no ranking or percentages can be reconstructed from file mtimes.')
    for name,entry in source['files'].items():
        if not (name.startswith('EFFECT-RAW-') or entry['bytes']>100_000_000):continue
        path=directory/entry['local'];raw=path.read_bytes()
        if len(raw)!=entry['bytes'] or hashlib.sha256(raw).hexdigest()!=entry['sha256']:raise ValueError('ORIGINAL_IDENTITY_MISMATCH:'+name)
        d=json.loads(raw);del raw
        if name.startswith('EFFECT-RAW-'):
            m=result['mechanisms'].setdefault(d['mechanism'],dict(cycles=[],phase_request_seconds={},health_seconds=0))
            phases={}
            for phase,rows in d.get('request_timings',{}).items():
                if not isinstance(rows,list) or any(type(r.get('seconds')) not in (float,int) for r in rows):continue
                phases[phase]=sum(r['seconds'] for r in rows)
                m['phase_request_seconds'][phase]=m['phase_request_seconds'].get(phase,0)+phases[phase]
            m['health_seconds']+=phases.get('health',0)
            m['cycles'].append(dict(original=name,sha256=entry['sha256'],cycle=d.get('cycle_index'),phase_seconds=phases))
        if entry['bytes']>100_000_000:
            fields=sorted([dict(field=k,canonical_value_bytes=size(v)) for k,v in d.items()],key=lambda x:x['canonical_value_bytes'],reverse=True)
            detailed=[]
            for row in fields[:3]:
                v=d[row['field']]
                if isinstance(v,list) and all(isinstance(x,dict) for x in v):
                    counts={}
                    for x in v:
                        for k,y in x.items():counts[k]=counts.get(k,0)+size(y)
                    detailed.append(dict(field=row['field'],nested_value_bytes=counts))
            result['large_originals'].append(dict(original=name,sha256=entry['sha256'],bytes=entry['bytes'],fields=fields,details=detailed,
                size_note='Canonical UTF-8 value bytes; punctuation/whitespace are outside field values. Originals unchanged.'))
        del d;gc.collect()
    for m in result['mechanisms'].values():
        m['top3_measured_request_phases']=sorted(m['phase_request_seconds'].items(),key=lambda x:x[1],reverse=True)[:3]
        m['request_clock_includes_queue_and_observation']=True
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    out=dict(schema='dcat.collection.cost.analysis.v1',groups={})
    for name in ('shared182221','nan02','nat20','comm38'):
        out['groups'][name]=analyze(a.root/name)
        a.output.write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8',newline='\n')
        print(name,'complete',flush=True)
