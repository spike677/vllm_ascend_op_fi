"""Read actual old/new launch evidence; do not infer a mount difference."""
import hashlib,json,subprocess
from pathlib import Path

code="""from pathlib import Path
import json,hashlib
old=Path('/home/dcat-q38-full-20261201/p1-1796272058178677907/cross_text/exit.json')
d=json.loads(old.read_bytes());args=d['command'];mounts=[args[i+1] for i,a in enumerate(args[:-1]) if a=='-v']
out={'p5b':dict(path=str(old),sha256=hashlib.sha256(old.read_bytes()).hexdigest(),exit_code=d.get('exit_code'),mounts=mounts)}
for name in ('kitcheck-r2','kitcheck-r3'):
 root=Path('/home/dcat-overnight-20261203')/name
 commands=[]
 for p in (root/'raw').glob('*start-container.json'):
  v=json.loads(p.read_bytes());commands.append(dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),mounts=[v['argv'][i+1] for i,a in enumerate(v['argv'][:-1]) if a=='-v']))
 m=root/'mapped-runtime/manifest.json'
 out[name]=dict(commands=commands,runtime_manifest=json.loads(m.read_bytes()) if m.exists() else None)
diagnostic=Path('/home/dcat-overnight-20261203/preflight-r2/native-diagnostic.json')
raw=json.loads(diagnostic.read_bytes())
out['overlay_diagnostic']=dict(path=str(diagnostic),sha256=hashlib.sha256(diagnostic.read_bytes()).hexdigest(),libraries=[r for r in raw['after']['loaded_libraries'] if r['name'] in ('libascendcl.so','libruntime.so')])
mapping=Path('/home/dcat-overnight-20261203/preflight-r3/native-mapping.json');raw=json.loads(mapping.read_bytes())
out['bind_verification']=dict(path=str(mapping),sha256=hashlib.sha256(mapping.read_bytes()).hexdigest(),libraries=[r for r in raw['loaded_libraries'] if r['name'] in ('libascendcl.so','libruntime.so')],links=[r for r in raw['loaded_toolkit_links']['libraries'] if r['name'] in ('libascendcl.so','libruntime.so')])
print(json.dumps(out))
"""
if __name__=='__main__':
    r=subprocess.run(['ssh','npu-dual','python3','-'],input=code,text=True,capture_output=True,timeout=45)
    if r.returncode:raise RuntimeError(r.stderr)
    value=json.loads(r.stdout)
    p=Path(__file__).resolve().parents[2]/'releases/yellow-handoff/p5-b1/overlay-comparison.json'
    p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),p5b_mounts=value['p5b']['mounts'])))
