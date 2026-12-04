"""Collect the stopped acceptance container's CANN logs, then review row intervals."""
import argparse, datetime, hashlib, json, re, subprocess
from pathlib import Path

def collect(remote):
    assert re.fullmatch(r'/home/dcat-q38-full-20261201/r2-[a-z0-9-]+',remote)
    code='''import hashlib,json,pathlib,subprocess
root=pathlib.Path(ROOT);s=json.loads((root/'summary.json').read_bytes());assert s['isolation_removed']
name='dcat-q38-'+root.name
info=json.loads(subprocess.check_output(['docker','inspect',name]))[0]
assert not info['State']['Running'] and info['Config']['Labels'].get('dcat.task')=='q38-full'
out=root/'container-log-supplement';out.mkdir(exist_ok=False)
p=subprocess.run(['docker','cp',name+':/root/ascend/log',str(out/'log')],capture_output=True)
files={}
for path in sorted(out.rglob('*')):
 if path.is_file():
  assert not path.is_symlink();raw=path.read_bytes();files[path.relative_to(out).as_posix()]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
result=dict(scope='own stopped container /root/ascend/log; not host-wide slog or BMC',copy_exit_code=p.returncode,copy_stderr=p.stderr.decode(errors='replace'),files=files)
(out/'manifest.json').write_text(json.dumps(result,indent=2)+'\\n')
print(json.dumps(dict(files=len(files),copy_exit_code=p.returncode)))
'''.replace('ROOT',repr(remote))
    p=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=code.encode(),capture_output=True)
    if p.returncode:raise RuntimeError(p.stderr.decode(errors='replace'))
    print(p.stdout.decode())

def review(root,output):
    root=Path(root);logs=root/'container-log-supplement';manifest=json.loads((logs/'manifest.json').read_bytes())
    assert manifest['copy_exit_code']==0 and manifest['files']
    summary=json.loads((root/'summary.json').read_bytes());year=summary['started_utc'][:4]
    intervals=[]
    for p in root.glob('row-*/run.json'):
        r=json.loads(p.read_bytes());intervals.append(dict(row=r['row'],mechanism=r['mechanism'],start=r['started_utc'],end=r['ended_utc']))
    flags=[];inside=[];unparsed=[]
    for n,d in manifest['files'].items():
        data=(logs/n).read_bytes();assert len(data)==d['bytes'] and hashlib.sha256(data).hexdigest()==d['sha256']
        for line in data.decode(errors='replace').splitlines():
            if not re.search(r'\b(WARNING|ERROR|FATAL)\b',line):continue
            a=re.search(r'(\d{4}-\d\d-\d\d)-(\d\d:\d\d:\d\d)',line)
            b=re.search(r'\b(\d\d-\d\d) (\d\d:\d\d:\d\d)',line)
            stamp=(a[1]+'T'+a[2]) if a else (year+'-'+b[1]+'T'+b[2]) if b else None
            item=dict(file=n,line=line,timestamp_utc=stamp);flags.append(item)
            if stamp is None:unparsed.append(item);continue
            instant=datetime.datetime.fromisoformat(stamp).replace(tzinfo=datetime.timezone.utc)
            for interval in intervals:
                if datetime.datetime.fromisoformat(interval['start'])<=instant<=datetime.datetime.fromisoformat(interval['end']):
                    inside.append(dict(item,mechanism=interval['mechanism'],row=interval['row']))
    result=dict(status='CHECKED_OWN_CONTAINER_LOGS',scope=manifest['scope'],files=manifest['files'],flagged_lines=flags,
                inside_demonstration_intervals=inside,unparsed_timestamps=unparsed,intervals=intervals,
                manifest_sha256=hashlib.sha256((logs/'manifest.json').read_bytes()).hexdigest())
    Path(output).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8',newline='\n')
    print(json.dumps(dict(flagged=len(flags),inside=len(inside),unparsed=len(unparsed))))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--remote');p.add_argument('--root');p.add_argument('--output');a=p.parse_args()
    if a.remote:collect(a.remote)
    else:review(a.root,a.output)
