"""Summarize exact per-position failures; never assign pass or root cause."""
import collections,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'docs/v1.1-20261206/entry-audit-20261207/weekend-20261211'
def main(window):
    assert window.startswith('w') and window[1:].isdigit()
    root=ROOT/'.codex-tmp/p3-live-20261210'/window/'originals'/window
    state=json.loads((root/'state.json').read_bytes());assert state['window_closed']
    rows=[]
    for file in sorted((root/'p3-role-trials').glob('*.json')):
        raw=json.loads(file.read_bytes())
        if not isinstance(raw,dict) or raw.get('exit_code') in (None,0) or 'role' not in raw:continue
        positions=raw.get('positions',[])
        failed=[r for r in positions if r.get('reason') not in (None,'VALIDATED','GUARDED_NONOWNER')]
        grouped=collections.Counter((str(r.get('reason')),str(r.get('site','')).rsplit('.',1)[-1],
            r.get('rank'),r.get('applied'),r.get('consumed'),r.get('failed'),r.get('value_changed')) for r in failed)
        groups=[dict(reason=k[0],module_leaf=k[1],rank=k[2],applied=k[3],consumed=k[4],failed=k[5],
            value_changed=k[6],positions=v) for k,v in grouped.items()]
        rows.append(dict(internal_name=file.stem,code=raw.get('code'),receipt_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
            recovery_proven=raw.get('recovery_proven'),position_count=len(positions),groups=groups,
            diagnostic_only=True))
    result=dict(window=window,model=state['model'],image=state['profile'],rows=rows,
        qualification_granted=False,interpretation='Counts and locations only; root-cause review is separate')
    path=P/(window+'-position-failures.json');path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(window=window,failed_receipts=len(rows),output=str(path))))
if __name__=='__main__':main(sys.argv[1])
