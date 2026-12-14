"""Versioned before trial, with deterministic strata independent of outcomes."""
from trialset_1214 import plan
from v4_1214 import D,OUT,sha,pack
import json
ROOT=OUT/'prediction-v4p1'
def seal(model):
    recipes,decisions,p=plan(model,'discovery-r2')
    groups={}
    for name,row in sorted(decisions.items()):
        if not row['candidate']:groups.setdefault(row['role'],[]).append(name)
        row['cost']=('确实不适用' if row['role'].startswith('vision.') else
                     '需新增适配' if row['category']=='必须新增' else row['category'])
        row['stage']='静态满足' if row['state']=='SATISFIED' else '未确认'
        row['entry']='开发试验扩展'
    samples=[n for names in groups.values() for n in names]
    assert len(samples)>=10 and len(decisions)==67
    return pack(dict(schema='dcat.positions.4.1',model=model,discovery=sha((p/'SHA256SUMS.json').read_bytes()),
                     matcher=sha((D/'match_positions.py').read_bytes()),registry=sha(pack(recipes)),
                     input_sha=sha((p/'census14-end.json').read_bytes()),closed_strata=groups,
                     sample=samples,qualification_granted=False,rows=decisions))
def verify():
    for m in ('v4','v41'):
        b=seal(m)
        assert b==(ROOT/(m+'.json')).read_bytes()
        assert (sha(b)+'  '+m+'.json') in (ROOT/'SHA256SUMS').read_text().splitlines()
if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    lines=[]
    for m in ('v4','v41'):
        b=seal(m)
        file=ROOT/(m+'.json')
        if not file.exists():file.write_bytes(b)
        lines.append(sha(b)+'  '+file.name)
        print(m,len(json.loads(b)['closed_strata']),len(json.loads(b)['sample']),sha(b))
    f=ROOT/'SHA256SUMS'
    if not f.exists():f.write_bytes(('\n'.join(lines)+'\n').encode())
    attr=ROOT/'.gitattributes'
    if not attr.exists():attr.write_bytes(b'* -text\n')
    verify()
