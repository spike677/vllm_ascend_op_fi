"""Export structured facts only. No product decisions, source code, model weights or log dumps."""
import argparse
import hashlib
import json
from pathlib import Path
import re

def digest(b):return hashlib.sha256(b).hexdigest()

def checked(directory,flat=''):
    f=directory/(flat+'SHA256SUMS.json')
    meta=json.loads(f.read_bytes())
    actual={}
    for n,h in sorted(meta.items()):
        if Path(n).name!=n or n in ('.','..') or '/' in n or chr(92) in n:raise ValueError('UNSAFE_NAME')
        p=directory/(flat+n)
        if p.is_symlink() or not p.is_file() or digest(p.read_bytes())!=h:raise ValueError('SHA:'+n)
        if not n.endswith('.json') or n.endswith('-comparison.json'):continue
        if n.startswith(('return-','input','checksums','package','prelaunch','smi','manifest18','inventory18','qkv-site','arguments')):continue
        d=json.loads(p.read_bytes())
        if isinstance(d,dict) and 'choices' in d:
            d={'id':d.get('id'),'usage':d.get('usage'),'choices':[dict(index=t.get('index',i),
                 tokens=t.get('token_ids'),text_sha256=digest((t.get('text') or (t.get('message') or {}).get('content') or '').encode()),
                 logprobs=t.get('logprobs'),finish=t.get('finish_reason')) for i,t in enumerate(d['choices'])]}
        if isinstance(d,dict) and 'results' in d:d=d['results']
        if isinstance(d,dict) and 'qualification_granted' in d:d.pop('qualification_granted')
        if isinstance(d,dict) and n.endswith('-result.json'):
            d={k:v for k,v in d.items() if k in ('model','row','variant','site','manifest','before','fault','after')}
        actual[n[:-5]]=d
    return digest(f.read_bytes()),actual

def export(model,root,kit,run,flat=False,only=None):
    q=model=='q4'
    spec=json.loads((kit/('manifest18.json' if q else 'increment/manifest18.json')).read_bytes())
    top=kit if q else kit/'increment'
    inventory={}
    for line in (top/'SHA256SUMS').read_text().splitlines():
        h,n=line.split()
        p=top/n
        if top.resolve() not in p.resolve().parents or p.is_symlink() or digest(p.read_bytes())!=h:
            raise ValueError('KIT_INTEGRITY:'+n)
        inventory[n]=h
    out=dict(schema='field-facts-18',model=model,run=run,kit=digest((top/'SHA256SUMS').read_bytes()),rows={})
    if q:
        f=json.loads((root/'field.json').read_bytes())
        out['workers']=f['workers']
        out['host']={k:v for k,v in f['host'].items() if k not in ('qualification_granted','expected_tag')}
        out['inventory']=json.loads((root/'inventory.json').read_bytes()) if (root/'inventory.json').is_file() else None
        from field_host18 import profile
        station,port=profile(kit,root)
        if digest((root/'checksums.json').read_bytes())!=f['input_sha256']:raise ValueError('LAUNCH_CHANGED')
        out['profile']=station.name
        out['field_sha256']=digest(json.dumps(f,sort_keys=True).encode())
        for i in f['profile']:
            if only and i not in only:continue
            folder=root if flat else root/('row-'+str(i))
            prefix='return-'+str(i)+'-' if flat else ''
            if not (folder/(prefix+'SHA256SUMS.json')).exists():continue
            h,items=checked(folder,prefix)
            keys=('base0','base1','base2','base0-chat','base1-chat','base2-chat','long-base0','long-base1','long-base2','discovery','execution','blocked','failure','result','multiple')
            facts={n:v for n,v in items.items() if n in keys}
            facts.update({n[len(str(i))+1:]:v for n,v in items.items() if n.startswith(str(i)+'-')})
            out['rows'][str(i)]=dict(version=spec[str(i)]['version'],evidence_sha256=h,facts=facts)
    else:
        h,items=checked(root)
        out['host']=items.get('launch',{})
        if 'failure' in items:out['failure']=items['failure']
        if not flat and out['host'].get('increment')!=out['kit']:raise ValueError('INCREMENT_CHANGED')
        if not flat and out['host'].get('kit')!=digest((kit/'yellow-kit/SHA256SUMS').read_bytes()):raise ValueError('BASE_CHANGED')
        for k,v in spec.items():
            if only and int(k) not in only:continue
            prefix='row'+k+'-'
            subset={n[len(prefix):]:x for n,x in items.items() if n.startswith(prefix)}
            if subset:out['rows'][k]=dict(version=v['version'],evidence_sha256=h,facts=subset)
    if not out['rows'] and not out.get('inventory') and not out.get('failure'):raise ValueError('NO_FACTS')
    return out

def package(out):
    import math
    def finite(x):
        if isinstance(x,float) and not math.isfinite(x):return {'nonfinite':str(x)}
        if isinstance(x,dict):return {k:finite(v) for k,v in x.items()}
        if isinstance(x,list):return [finite(v) for v in x]
        return x
    raw=json.dumps(finite(out),sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
    return digest(raw).encode()+b' '+raw+b'\n'

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=['q4','v4','v41'])
    p.add_argument('kit',type=Path)
    p.add_argument('root',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--row',type=int,action='append')
    a=p.parse_args()
    blob=export(a.model,a.root,a.kit,a.root.name,only=a.row)
    with a.output.open('xb') as f:f.write(package(blob))
    print('FACTS',a.output,sorted(map(int,blob['rows'])),digest(a.output.read_bytes()))
