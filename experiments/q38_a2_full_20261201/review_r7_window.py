"""Collect a finished formal window and run unchanged final-chain checks."""
import argparse,hashlib,json,subprocess
from pathlib import Path
from collect_effect_run import collect,review,compact
from profile_environment import build as environment
from final_release_bundle import build as final_bundle
from dcatpfi_tools.records import verify_evidence

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
def load(p):return json.loads(Path(p).read_bytes())
def sha(data):return hashlib.sha256(data).hexdigest()

def formal_audits(report):
    """Require observed before/after no-permit identity, not a harness assertion."""
    def check(rows):
        if (not isinstance(rows,list) or sorted(r.get('rank',-1) for r in rows)!=[0,1]
                or any(r.get('permit_present') is not False or r.get('mode')!='PRODUCT_REGISTERED' for r in rows)):
            raise ValueError('R7_ALL_RANK_NO_PERMIT_REQUIRED')
        shas={r.get('registry_sha256') for r in rows}
        if len(shas)!=1 or any(not isinstance(s,str) or len(s)!=64 or any(c not in '0123456789abcdef' for c in s) for s in shas):
            raise ValueError('R7_PINNED_REGISTRY_SHA_REQUIRED')
        return shas.pop()
    pinned=check(report.get('formal_before'))
    if check(report.get('formal_negatives'))!=pinned:raise ValueError('R7_FORMAL_REGISTRY_CHANGED')
    names=report.get('run_mechanisms',report.get('configured_mechanisms',[]))
    if not names:raise ValueError('R7_RUN_NAMES_REQUIRED')
    items={x['mechanism']:x for x in report.get('mechanisms',[])}
    for name in names:
        rows=items[name].get('formal_after') if name in items else report.get('effect_cleanup')
        if check(rows)!=pinned:raise ValueError('R7_FORMAL_REGISTRY_CHANGED')
    return pinned
def save(path,value):
    with Path(path).open('x',encoding='utf8',newline='\n') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2);stream.write('\n')
def remote_bytes(path):
    result=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],
        input=('from pathlib import Path\nimport sys\nsys.stdout.buffer.write(Path('+repr(path)+').read_bytes())\n').encode(),capture_output=True)
    if result.returncode:raise RuntimeError(result.stderr.decode(errors='replace'))
    return result.stdout

def run(remote,label,report_name='report.json',semantic_index=None):
    if report_name not in ('report.json','product_http.json','product_http_batch.json'):raise ValueError('R7_KNOWN_REPORT_NAME_REQUIRED')
    root=HERE/'evidence'/('R7-'+label);root.mkdir(exist_ok=False)
    report_bytes=remote_bytes(remote+'/'+report_name);report=json.loads(report_bytes)
    (root/'report.json').write_bytes(report_bytes)
    source_review=load(semantic_index or HERE/'R7-semantic-review-index.json')
    expected=source_review['implementation_sha256']
    if report.get('implementation_sha256')!=expected:raise ValueError('R7_RUNTIME_IDENTITY_REQUIRED')
    formal_audits(report)
    for field in ('formal_before','formal_negatives'):
        rows=report.get(field,[])
        if sorted(r.get('rank',-1) for r in rows)!=[0,1] or any(r.get('permit_present') is not False or r.get('mode')!='PRODUCT_REGISTERED' for r in rows):
            raise ValueError('R7_ALL_RANK_NO_PERMIT_REQUIRED:'+field)
    if any(len(r.get('negatives',[]))!=3 or any(n.get('rejected') is not True or n.get('code')!='PRODUCT_COMBINATION_NOT_REGISTERED' for n in r['negatives']) for r in report['formal_negatives']):
        raise ValueError('R7_UNREGISTERED_NEGATIVE_REQUIRED')
    code='''from pathlib import Path
import json
r=Path(REMOTE)
assert (r.parent.parent/'summary.json').is_file(), 'WINDOW_STILL_RUNNING'
result=[]
for p in r.glob('effect_*.json'):
 v=json.loads(p.read_bytes())
 if v.get('schema')=='dcat.effect.raw.v1' and not p.name.endswith(('.pending.json','.completed.json')):
  result.append(dict(name=p.name,mechanism=v['identity']['mechanism']))
print(json.dumps(result))
'''.replace('REMOTE',repr(remote))
    proc=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=code.encode(),capture_output=True)
    if proc.returncode:raise RuntimeError(proc.stderr.decode(errors='replace'))
    effects=json.loads(proc.stdout);specs={i['mechanism']:i for i in source_review['items']}
    if len({e['mechanism'] for e in effects})!=len(effects):raise ValueError('R7_DUPLICATE_EFFECT')
    items=[]
    for index,effect in enumerate(effects):
        name=effect['mechanism'];spec=specs[name];directory=root/('i'+str(index))
        mapping=collect(remote,directory,effect['name'])
        consistency=compact(review(directory,mapping),directory/'review-full.json')
        save(directory/'review.json',consistency)
        (directory/'window-report-snapshot.json').write_bytes(report_bytes)
        raw=load(directory/mapping[effect['name']]['local'])
        scalar_name=Path(raw['scopes'][0]['effect_raw']['path']).name
        env=environment(directory,scalar_name,HERE/'evidence/release-environment-r7-20261203/environment.json')
        env_path=directory/'environment.json';save(env_path,env)
        result=final_bundle(acceptance=REPO/spec['acceptance_bundle'],final_directory=directory,final_effect=effect['name'],
            before_environment=REPO/spec['before_environment'],final_environment=env_path,
            semantic_review=REPO/spec['semantic_review'],source_comparison=REPO/spec['source_comparison'],output=directory/'final')
        verify_evidence(load(directory/'final/final-record.json'),directory/'final')
        item=dict(mechanism=name,bundle=str((directory/'final').relative_to(REPO)),result=result,
            original_report=dict(path=str((root/'report.json').relative_to(REPO)),sha256=sha(report_bytes)),
            formal_all_rank_no_permit=True)
        items.append(item);save(root/('progress-'+str(index)+'.json'),dict(items=items))
        print(json.dumps(dict(mechanism=name,status=result['status'])),flush=True)
    if set(i['mechanism'] for i in items)!=set(report.get('run_mechanisms',report['configured_mechanisms'])):raise ValueError('R7_WINDOW_INCOMPLETE')
    save(root/'review.json',dict(status='R7_WINDOW_FINAL_CHAINS_VERIFIED',items=items))
    return dict(status='R7_WINDOW_FINAL_CHAINS_VERIFIED',count=len(items),output=str(root/'review.json'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('remote');p.add_argument('label');p.add_argument('--report-name',default='report.json');p.add_argument('--semantic-index');a=p.parse_args()
    print(json.dumps(run(a.remote,a.label,a.report_name,a.semantic_index)))
