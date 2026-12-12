"""Archive only explicitly named verification evidence. Never include weights, env or general logs."""
import sys,hashlib,json,zipfile
from pathlib import Path
ROOT=Path(sys.argv[1]).resolve(strict=True)
OUT=Path(sys.argv[2])
FILES={'plain':'health.raw models.raw request.json inference.raw after.raw hashes.json',
       'extension':'verified.txt sources.json installed.json',
       'control':'summary.json list.json first.json second.json',
       'offline':'verified.txt sources.json installed.json'}
for case in ['logits','tp']:
    FILES[case]='summary.json list.json initial.json before-request.json before.json enable.json active-request.json active.json status.json clean.json after-clean.json restored-request.json restored.json end.json'
record=dict(hashes={},missing=[],stages={},qualification_granted=False)
with zipfile.ZipFile(OUT,'x',compression=zipfile.ZIP_DEFLATED) as z:
    for d,names in FILES.items():
        for name in names.split():
            key=d+'/'+name
            p=ROOT/key
            if not p.is_file():
                record['missing'].append(key)
                continue
            if p.resolve()!=p or p.stat().st_size>256*1024**2:
                raise ValueError('UNSAFE_OR_OVERSIZED:'+key)
            raw=p.read_bytes()
            if name=='summary.json':
                try:record['stages'][d]=json.loads(raw)['status']
                except (ValueError,KeyError):record['stages'][d]='INCOMPLETE'
            z.writestr(key,raw)
            record['hashes'][key]=hashlib.sha256(raw).hexdigest()
    z.writestr('receipt.json',json.dumps(record,indent=2))
print(hashlib.sha256(OUT.read_bytes()).hexdigest(),OUT)
