"""Check tested runtime bytes and preserve successful and failed window evidence."""
import hashlib,json,tarfile
from pathlib import Path
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
def sha(b):return hashlib.sha256(b).hexdigest()
def put(name,value):(HERE/name).write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
def archive(path):
    with tarfile.open(path,'r:gz') as t:return {m.name:t.extractfile(m).read() for m in t if m.isfile()}
baseline=archive(HERE.parent/'blue_rows14_40_38_20261201/evidence/h19/source.tar.gz')
tested=archive(HERE/'evidence/h7/source.tar.gz')
allowed={'src/demoncat/runtime/vllm_ascend/worker_extension/'+n+'.py' for n in ('product_request','product_binding','continuous_binding')}
changes=[];equal=[]
for name,raw in baseline.items():
    if not name.startswith(('src/','fault_injection/')):continue
    current=(REPO/name).read_bytes()
    if current!=raw:
        assert name in allowed,name
        changes.append(dict(path=name,before_sha256=sha(raw),after_sha256=sha(current)))
    else:equal.append(dict(path=name,sha256=sha(current)))
assert {x['path'] for x in changes}==allowed
runtime=[]
for name,raw in tested.items():
    if not name.startswith(('src/','fault_injection/')):continue
    assert (REPO/name).read_bytes()==raw,'UNTESTED_RUNTIME_CHANGE:'+name
    runtime.append(dict(path=name,sha256=sha(raw)))
put('shared-byte-comparison.json',dict(baseline_commit='70085a6663d0b71a6959342539631a3bdefddab9',baseline_snapshot='r1/h19',identical=equal,approved_range_routes=changes,tested_runtime=runtime))
windows=[]
for attempt in ['h'+str(i) for i in range(1,8)]:
    root=HERE/'evidence'/attempt
    end=json.loads((root/'exit.json').read_bytes());assert end['isolation_removed']
    launch=json.loads((root/'launch.json').read_bytes())
    events=[json.loads(s) for s in (root/'isolation.jsonl').read_text().splitlines()]
    assert events[0]['event']=='start' and events[-1]['event']=='end'
    windows.append(dict(attempt=attempt,case=launch['case'],start=events[0],end=end,operations=events[1:],
        source_manifest_sha256=sha((root/'source_manifest.json').read_bytes()),originals=json.loads((root/'retained-originals.json').read_bytes())))
put('window-evidence.json',windows)
print(json.dumps(dict(unchanged=len(equal),approved_changes=len(changes),tested_runtime_files=len(runtime),windows=len(windows),all_isolation_removed=True)))
