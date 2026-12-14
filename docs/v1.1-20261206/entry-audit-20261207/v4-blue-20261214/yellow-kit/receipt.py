"""Deterministic plain text framing. Keep raw logs on the trial machine."""
import json,hashlib,re
from pathlib import Path
from control import require
from geometry import predict

def digest(b):return hashlib.sha256(b).hexdigest()
def file_sha(f):
    h=hashlib.sha256()
    with f.open('rb') as r:
        for block in iter(lambda:r.read(2**20),b''):h.update(block)
    return h.hexdigest()

def emit(root,model,stage,checks,workers,error=''):
    files={f.relative_to(root).as_posix():file_sha(f) for f in sorted(root.rglob('*')) if f.is_file()}
    manifest=(json.dumps(files,sort_keys=True,indent=2)+'\n').encode()
    (root/'SHA256SUMS.json').write_bytes(manifest)
    lines=['FORMAT=DCAT2','MODEL='+model,'STAGE='+stage,'STATE='+('FAILED' if error else 'PASSED'),
           'CONTROL='+file_sha(Path(__file__).with_name('control.py'))]
    for key,value in sorted(checks.items()):lines.append('CHECK_'+key+'='+json.dumps(value,separators=(',',':')))
    for i in range(8):
        lines.append(f'WORKER_{i}='+json.dumps(workers.get(i,dict(status='NOT_OBSERVED')),separators=(',',':')))
    for i,line in enumerate(error.splitlines()[:20]):lines.append(f'ERROR_{i}='+json.dumps(line[:400]))
    lines.append('EVIDENCE_SHA256='+digest(manifest))
    lines.insert(-1,'TEXT_SHA256='+digest(('\n'.join(lines)+'\n').encode()))
    require(len(lines)<=200,'TOO_LONG')
    print('\n'.join(lines))

def parse(text):
    lines=text.strip().splitlines()
    require(2<=len(lines)<=200 and lines[-1].startswith('EVIDENCE_SHA256=') and lines[-2].startswith('TEXT_SHA256='),'FORMAT')
    data={}
    for line in lines:
        key,sep,v=line.partition('=')
        require(sep and key not in data and re.fullmatch(r'[A-Z0-9_]+',key),'DUPLICATE_OR_INVALID')
        data[key]=v
    require(data['TEXT_SHA256']==digest(('\n'.join(lines[:-2]+lines[-1:])+'\n').encode()),'TEXT_DRIFT')
    require(data['FORMAT']=='DCAT2' and re.fullmatch('[0-9a-f]{64}',data['EVIDENCE_SHA256']),'MANIFEST')
    require(data['CONTROL']==file_sha(Path(__file__).with_name('control.py')),'SCRIPT_DRIFT')
    stage=data['STAGE']
    keys={'offline':{'METADATA','WHEELS'},'plain':{'BASE'},'tools':{'BASE','LOGITS','TP'}}[stage]
    actual={k[6:]:json.loads(v) for k,v in data.items() if k.startswith('CHECK_')}
    require({k for k in data if k.startswith('WORKER_')}=={f'WORKER_{i}' for i in range(8)},'RANK_SET')
    errors=[json.loads(v) for k,v in data.items() if k.startswith('ERROR_')]
    require(len(errors)<=20 and data['STATE'] in ('PASSED','FAILED'),'STATE')
    diff=[]
    if data['STATE']!='PASSED' or errors:diff.append('FAILED_STAGE')
    if set(actual)!=keys:diff.append('CHECK_SET')
    for k,v in actual.items():
        if v.get('status')!='PASS' or v.get('count',0)<1:diff.append(k)
    for key in ('TP','LOGITS'):
        if key in actual:
            v=actual[key]
            if v.get('count')!=8 or v.get('before')!=v.get('after') or v.get('before')!=actual.get('BASE',{}).get('tokens') or any(
                len(v.get(k,[]))!=4 for k in ('before','after','fault')):diff.append(key+'_RESTORATION')
    if stage=='offline' and actual.get('WHEELS',{}).get('cpu_cases')!=24:diff.append('CPU_GRID')
    for i,g in enumerate(predict(data['MODEL'],8,8)):
        w=json.loads(data[f'WORKER_{i}'])
        if stage=='tools':
            if w.get('geometry')!=g:diff.append(f'GEOMETRY_{i}')
            if w.get('status')!='PASS':diff.append(f'AUDIT_{i}')
            for name in ('LOGITS','TP'):
                c=w.get(name,{})
                if not (c.get('writes')==c.get('reads',0)>0 and c.get('changed',0)>0 and c.get('failures')==0):
                    diff.append(f'{name}_{i}')
        elif w!={'status':'NOT_OBSERVED'}:diff.append(f'UNEXPECTED_WORKER_{i}')
    if stage=='tools':
        for key in ('LOGITS','TP'):
            if len({json.loads(data[f'WORKER_{i}']).get(key,{}).get('reads') for i in range(8)})!=1:diff.append(key+'_DIVERGENCE')
    return dict(model=data['MODEL'],stage=stage,checks=actual,errors=errors,differences=diff,
                status='FAILED' if diff else 'REVIEW_REQUIRED',evidence=data['EVIDENCE_SHA256'],qualification_granted=False)

if __name__=='__main__':
    import sys
    result=parse(Path(sys.argv[1]).read_text(encoding='utf-8-sig'))
    print(json.dumps(result,indent=2))
    sys.exit(bool(result['differences']))
