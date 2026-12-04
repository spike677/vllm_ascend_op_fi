"""Read-only IPC mappings of the single owned running container."""
import argparse,json,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--name',required=True);p.add_argument('--output',required=True);a=p.parse_args()
assert a.root.startswith('/home/dcat-q38-full-20261201/r3-') and a.name.replace('-','').isalnum()
inside='''import pathlib,json,time
rows=[]
for p in pathlib.Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:
  cmd=(p/'cmdline').read_bytes().replace(b'\\0',b' ').decode(errors='replace')
  matches=[s for s in (p/'maps').read_text().splitlines() if '/dev/shm/' in s]
  if matches:rows.append(dict(pid=int(p.name),command=cmd[:250],shared_mappings=matches))
 except (OSError,PermissionError):pass
print(json.dumps(dict(time=time.time(),dev_shm=[dict(name=p.name,bytes=p.stat().st_size) for p in pathlib.Path('/dev/shm').iterdir()],processes=rows)))
'''
remote=a.root+'/'+a.name+'.json';container='dcat-q38-'+Path(a.root).name
script='import subprocess,pathlib; p=subprocess.run('+repr(['docker','exec','-i',container,'python','-'])+',input='+repr(inside.encode())+',capture_output=True); assert p.returncode==0,p.stderr;pathlib.Path('+repr(remote)+').write_bytes(p.stdout)'
subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=script.encode(),check=True)
subprocess.run(['scp','npu-dual:'+remote,a.output],check=True)
v=json.loads(Path(a.output).read_bytes());print(json.dumps(dict(files=len(v['dev_shm']),processes=len(v['processes']))))
