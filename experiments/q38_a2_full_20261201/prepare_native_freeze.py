"""No-device build and byte transfer of the exact A2 Native freeze artifacts."""
import base64,hashlib,json,subprocess,time
from pathlib import Path

HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
IMAGE='sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702'
names=['build_native.py','hccl_quant.cpp','hccl_observe.cpp']
sources={name:(REPO/'experiments/blue_rows14_40_38_20261201'/name).read_bytes() for name in names}
remote='''import base64,hashlib,json,pathlib,subprocess,time
r=pathlib.Path('/home/dcat-q38-full-20261201')/('native-freeze-'+str(time.time_ns()));r.mkdir()
s=r/'source';s.mkdir();o=r/'native';o.mkdir()
for name,data in SOURCES.items():(s/name).write_bytes(base64.b64decode(data))
cmd=['docker','run','--rm','--runtime','runc','--network','none','--cpus','2','--memory','2g','-v',str(s)+':/build:ro','-v',str(o)+':/out','--entrypoint','bash',IMAGE,'-lc',
 'python /build/build_native.py --out /out && g++ -std=c++17 -shared -fPIC -O2 -I/usr/local/Ascend/cann/aarch64-linux/include /build/hccl_observe.cpp -ldl -o /out/libhccl_observe.so']
v=subprocess.run(cmd,capture_output=True,text=True)
(r/'build.log').write_text(v.stdout+v.stderr)
if v.returncode:raise RuntimeError(v.stdout+v.stderr)
p=pathlib.Path('/home/17-fault-c2c3-20261117/r7-native-build-20261123-a1/build/libdcat_postwrite.so');raw=p.read_bytes()
assert hashlib.sha256(raw).hexdigest()=='d9aa0d9488c5c1e8f7fca10c297e4968687ceb6a24866d8346bd33a58afce274'
(o/p.name).write_bytes(raw)
files={p.name:base64.b64encode(p.read_bytes()).decode() for p in o.iterdir() if p.is_file()}
print(json.dumps(dict(remote=str(r),image=IMAGE,device_mapped=False,files=files,source_sha256={n:hashlib.sha256(base64.b64decode(b)).hexdigest() for n,b in SOURCES.items()})))
'''.replace('SOURCES',repr({n:base64.b64encode(b).decode() for n,b in sources.items()})).replace('IMAGE',repr(IMAGE))
r=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=remote,text=True,capture_output=True)
if r.returncode:raise RuntimeError(r.stderr+r.stdout)
result=json.loads(r.stdout);out=HERE/'evidence'/('native-freeze-'+str(time.time_ns()));out.mkdir(parents=True)
result['files']={n:base64.b64decode(b) for n,b in result['files'].items()}
for n,b in result['files'].items():(out/n).write_bytes(b)
result['files']={n:dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest()) for n,b in result['files'].items()}
result['local_directory']=str(out.relative_to(REPO));result['scope']='BUILD_ONLY_NO_NPU_QUALIFICATION'
target=HERE/'native-freeze-build.json';target.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8',newline='\n')
print(json.dumps(result))
