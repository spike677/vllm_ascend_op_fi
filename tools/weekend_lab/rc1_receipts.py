"""Extract portable references only. No requests or raw screenshots are exported."""
from matrix41 import O, P, load
import subprocess as sp, json, hashlib
from pathlib import Path
def blob(f):
 return sp.check_output(['git','--work-tree=.','-c','core.bare=false','show','81f5cdd2:releases/b3-screenshots-report-20261206/'+f])
x=blob('manifest.json');assert hashlib.sha256(x).hexdigest()==json.loads(blob('package-summary.json'))['manifest_sha256']
s=json.loads(x)
import zipfile,io
folder=json.loads(blob('package-summary.json'))
payload=blob(folder['zip'])
assert hashlib.sha256(payload).hexdigest()==folder['sha256']
z=zipfile.ZipFile(io.BytesIO(payload))
cases=json.loads(z.read('case-results.json'))
rc=load(P.parent/'rc1-registration-state.json')
checks=json.loads(z.read('checks/allprofiles-review.json'))
assert checks['source_manifest_sha256']==rc['source_manifest_sha256']
assert checks['ready_count']==65 and checks['status']=='PASSED'
migration=json.loads(z.read('checks/c21-to-c22-daily-migration.json'))
assert migration['to_source']==checks['source_manifest_sha256']
assert hashlib.sha256(sp.check_output(['git','--work-tree=.','-c','core.bare=false','show',checks['base_tag']+':docs/b3-design-20261205/c22-byte-comparison.json'])).hexdigest()==migration['comparison_sha256']
rows={}
for spec in rc['records']:
    name=spec['public_name']
    files=[f for f in ('checks/daily-'+name+'.json','checks/'+name+'-daily.json') if f in z.namelist()]
    assert len(files)==1,name
    data=z.read(files[0])
    daily=json.loads(data)
    assert daily['status']=='PASSED' and daily['answer_recovery_exact'] and daily['real_consumer_counts_valid'],name
    assert daily['source_manifest_sha256']==(migration['from_source'] if name in migration['unchanged_daily_items'] else migration['to_source']),name
    assert sorted(r['rank'] for r in daily['audit'] if r['clean'] and not r['recovery_required'])==[0,1],name
    k=spec['internal_names'][0]
    if len(spec['internal_names'])>1:
        assert [r['internal_name'] for r in checks['newly_completed'] if r['public_name']==name]==[k]
    rows[k]=dict(name=name,source=daily['source_manifest_sha256'],file=files[0],sha256=hashlib.sha256(data).hexdigest(),daily_recovered=True,
                 full_logits=bool(daily.get('full_logits_recovery_verified')))
assert len(rows)==65 and len(cases)==33
for case in cases:
    assert all(case['sequence'][str(t)]['restored_equal'] for t in [4,8])
    e,=[v for v in rows.values() if v['name']==case['name']]
    e.update(screenshot_row=case['row'],profile=case['profile'])
out=dict(commit=sp.check_output(['git','--work-tree=.','-c','core.bare=false','rev-parse','81f5cdd2']).decode().strip(),
         zip_sha256=folder['sha256'],source=checks['source_manifest_sha256'],cases_sha256=hashlib.sha256(z.read('case-results.json')).hexdigest(),
         comparison=migration["comparison_sha256"],internal=rows)
(O/'rc1-receipts.json').write_bytes((json.dumps(out,indent=2)+'\n').encode())
print(len(rows))
