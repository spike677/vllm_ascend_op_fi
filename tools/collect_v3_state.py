"""Copy actual V3 checkpoint metadata, then regenerate the current state."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from prepare_ca66_v1_no_device import remote

ROOT=Path(__file__).resolve().parents[1]
DOCS=ROOT/'docs/v1.1-20261206/entry-audit-20261207'


def main(window):
    assert window.startswith('w') and window[1:].isdigit()
    base='/home/dcat-q38-full-20261201/v3-20261209/'+window
    code='import pathlib,json,hashlib; p=pathlib.Path('+repr(base)+'); raw=(p/"state.json").read_bytes(); state=json.loads(raw)\n'
    code+='''result=dict(state=state,raw_state_sha256=hashlib.sha256(raw).hexdigest(),raw_directory=str(p),qualification_granted=False)
for name in ('step1-comparison.json','first-error.json','restoration.json','SHA256SUMS.json'):
    if (p/name).exists():result[name]=json.loads((p/name).read_bytes())
print(json.dumps(result))
'''
    value=json.loads(remote(code))
    out=DOCS/'v3-current-window.json'
    out.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    index=json.loads((DOCS/'current-evidence-index.json').read_bytes())
    index['sources'][out.name]=hashlib.sha256(out.read_bytes()).hexdigest()
    index['latest_window']=out.name
    index['phase_reports']['V3_window']=out.name
    index['directives']['B']='V3_'+value['state']['status']
    (DOCS/'current-evidence-index.json').write_text(json.dumps(index,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    subprocess.run([sys.executable,str(ROOT/'tools/generate_current_evidence_state.py')],check=True)
    print(json.dumps(value['state']))


if __name__=='__main__':main(sys.argv[1])
