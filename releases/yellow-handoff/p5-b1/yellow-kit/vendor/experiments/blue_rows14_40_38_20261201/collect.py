"""Collect immutable attempt evidence; never replace a different local file."""
import base64,hashlib,json,subprocess,sys
from pathlib import Path
here=Path(__file__).resolve().parent
for attempt in sys.argv[1:]:
    assert attempt.startswith('h') and attempt[1:].isdigit()
    remote="from pathlib import Path\nimport base64,json\nr=Path('/home/dcat-blue-rows14-40-38-20261201')/"+repr(attempt)+"\nassert (r/'exit.json').is_file(),'WINDOW_STILL_RUNNING'\npaths=[r/x for x in ['exit.json','launch.json','isolation.jsonl','process.log','preflight-no-device.json']]\npaths+=list((r/'evidence').glob('*'))\nprint(json.dumps({str(p.relative_to(r)):base64.b64encode(p.read_bytes()).decode() for p in paths if p.is_file()}))"
    v=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=remote,text=True,capture_output=True);v.check_returncode()
    files=json.loads(v.stdout);manifest={}
    for name,encoded in files.items():
        raw=base64.b64decode(encoded);p=here/'evidence'/attempt/name
        if p.exists():assert p.read_bytes()==raw,'LOCAL_EVIDENCE_CHANGED:'+str(p)
        else:p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)
        manifest[name]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    (here/(attempt+'-evidence.json')).write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(attempt,len(manifest),'files',sum(x['bytes'] for x in manifest.values()),'bytes')
