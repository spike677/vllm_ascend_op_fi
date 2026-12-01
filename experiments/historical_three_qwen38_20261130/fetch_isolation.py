"""Copy bounded isolation logs without changing dispatch state."""
import base64,hashlib,json,pathlib,re,subprocess,sys
name=sys.argv[1];assert re.fullmatch(r'exclusive-20261201-[a-z]',name)
code="""import pathlib,base64,json
p=pathlib.Path('/home/dcat-historical-three-20261130')/NAME
out={}
for n in ('monitor.py','monitor.log','isolation.jsonl','release'):
 f=p/n
 if f.exists():
  assert f.stat().st_size<10*1024*1024
  out[n]=base64.b64encode(f.read_bytes()).decode()
print(json.dumps(out))
""".replace('NAME',repr(name))
r=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=code,text=True,capture_output=True);r.check_returncode()
p=pathlib.Path(__file__).parent/'evidence'/name;p.mkdir(exist_ok=True);manifest={}
for n,b in json.loads(r.stdout).items():
 raw=base64.b64decode(b);(p/n).write_bytes(raw);manifest[n]={'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
(p/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
rows=[json.loads(x) for x in (p/'isolation.jsonl').read_text().splitlines()]
print(json.dumps({'window':name,'first':rows[0],'last':rows[-1],'stopped':sum(x['event']=='stop' for x in rows)}))
