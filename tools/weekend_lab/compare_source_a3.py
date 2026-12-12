"""Compare PC-verified official Python/native snapshots; do not infer plugin runtime."""
from pathlib import Path
import hashlib, json, sys
from collections import Counter

def load(path):
    report=json.loads(path.read_bytes())
    root=Path(report['pc_directory'])/'output/capture'
    assert report['status']=='PC_SHA_VERIFIED'
    for name,field in [('manifest.json','manifest_sha256'),('sources.tar.gz','archive_sha256')]:
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==report[field]
    m=json.loads((root/'manifest.json').read_bytes())
    assert (m['image_id'],m['repo_digest'])==(report['image_id'],report['repo_digest'])
    return {key:report[key] for key in ['image_id','repo_digest','manifest_sha256']},{n:v['sha256'] for n,v in m['files'].items()}

def compare(first,second,out):
    a,x=load(first)
    b,y=load(second)
    counts=Counter()
    focus={}
    changes={}
    for key in sorted(x.keys()|y.keys()):
        status='second_only' if key not in x else 'first_only' if key not in y else 'same' if x[key]==y[key] else 'changed'
        counts[status]+=1
        record=dict(status=status,first=x.get(key),second=y.get(key))
        if status!='same':changes[key]=record
        if 'lmcache' in key.lower() or key.endswith(('worker/model_runner_v1.py','worker/v1/model_runner.py','deepseek_v4/model.py','deepseek_v41/model.py','entrypoints/launchers/api_server/entry.py','ops/layernorm.py')):
            focus[key]=record
    result=dict(first=a,second=b,counts=counts,focus=focus,changes=changes,
                scope='Only captured paths. No custom lmcache-plus or runtime dependency comparison.',qualification_granted=False)
    out.write_bytes((json.dumps(result,indent=2)+'\n').encode())
    print(counts,Counter(k.split('/')[0] for k in changes).most_common(8),[(k,v['status']) for k,v in focus.items()])
if __name__=='__main__':compare(*map(Path,sys.argv[1:]))
