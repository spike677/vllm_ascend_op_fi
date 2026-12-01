"""Run experimental CPU checks in the exact image with no NPU devices."""
import base64,hashlib,json,pathlib,subprocess,sys
root=pathlib.Path(__file__).parent
files={p.name:base64.b64encode(p.read_bytes()).decode() for p in root.glob('*.py')}
payload='import base64,json,pathlib,sys,unittest\np=pathlib.Path("/tmp/demo-cpu");p.mkdir()\n'
payload+='files='+repr(files)+'\n'
payload+='for name,raw in files.items():(p/name).write_bytes(base64.b64decode(raw))\n'
payload+='sys.path.insert(0,str(p))\n'
payload+='result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover(str(p),"test_*.py"))\n'
payload+='raise SystemExit(not result.wasSuccessful())\n'
remote="import base64,subprocess\n"
remote+="cmd="+repr(['docker','run','--rm','-i','--runtime','runc','--network','none','--cpus','2','--memory','3g','-e','TORCH_DEVICE_BACKEND_AUTOLOAD=0','--entrypoint','python','sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702','-'])+'\n'
remote+='raise SystemExit(subprocess.run(cmd,input=base64.b64decode('+repr(base64.b64encode(payload.encode()).decode())+')).returncode)\n'
r=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=remote,text=True,capture_output=True,encoding='utf-8')
record=dict(returncode=r.returncode,stdout=r.stdout,stderr=r.stderr,files={n:hashlib.sha256(base64.b64decode(v)).hexdigest() for n,v in files.items()},npu_devices=[])
path=root/'cpu-checks.json';path.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
print(r.stdout);print(r.stderr);raise SystemExit(r.returncode)
