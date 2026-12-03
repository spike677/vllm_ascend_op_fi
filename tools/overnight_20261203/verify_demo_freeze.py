"""Verify every frozen demo byte and append a checkpoint outside the freeze."""
import argparse,hashlib,json
from datetime import datetime,timezone
from pathlib import Path

def verify(base,phase,state):
    base=Path(base).resolve();manifest=base/'demo-freeze-20261203.json'
    document=json.loads(manifest.read_bytes());results=[]
    for row in document['files']:
        p=(base/row['path']).resolve()
        if not p.is_relative_to(base):raise ValueError('DEMO_PATH_ESCAPE')
        digest=hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
        results.append(dict(path=row['path'],expected=row['sha256'],actual=digest,passed=digest==row['sha256']))
    report=dict(phase=phase,time=datetime.now(timezone.utc).isoformat(),status='PASSED' if all(r['passed'] for r in results) else 'FAILED',
        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),files=results,service_started=False)
    target=Path(state);data=json.loads(target.read_bytes()) if target.exists() else {}
    data.setdefault('demo_freeze_checks',[]).append(report)
    target.parent.mkdir(parents=True,exist_ok=True);target.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(report,ensure_ascii=False))
    if report['status']!='PASSED':raise ValueError('DEMO_FREEZE_CHANGED_NO_START')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',required=True);p.add_argument('--phase',required=True,choices=['before-kit','after-kit','before-morning-demo']);p.add_argument('--state',required=True);a=p.parse_args();verify(a.base,a.phase,a.state)
