"""Read a compact snapshot of one owned validation window."""
import argparse,json,subprocess
p=argparse.ArgumentParser();p.add_argument('root');a=p.parse_args()
assert a.root.startswith('/home/dcat-q38-full-20261201/r4-')
script='''import json,pathlib
r=pathlib.Path(ROOT)
s=json.loads((r/'state.json').read_bytes());print(json.dumps({k:s.get(k) for k in ('status','phase','updated_utc','demos','error','isolation_removed')},ensure_ascii=False))
for d in sorted(r.glob('row-*')):
 if not d.is_dir() or not (d/'run.json').exists():continue
 v=json.loads((d/'run.json').read_bytes());print(json.dumps(dict(row=v.get('row',d.name),mechanism=v.get('mechanism'),status=v['status'],last_command=v.get('commands',[])[-1].get('label') if v.get('commands') else None,error=v.get('error'),active=v.get('active_at_end')),ensure_ascii=False))
 for name in ('clean.stdout','measurement-report.stdout'):
  p=d/name
  if p.exists():print(str(p.relative_to(r))+': '+p.read_text()[:1300])
'''.replace('ROOT',repr(a.root))
r=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=script.encode(),capture_output=True)
print(r.stdout.decode());print(r.stderr.decode());raise SystemExit(r.returncode)
