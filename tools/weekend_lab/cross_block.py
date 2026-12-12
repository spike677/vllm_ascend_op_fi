"""A single follow-up with a genuine cross-block destination. Never score it as first."""
from prepare import D,upload,remote,json,hashlib,sys,ROOT
from prepare_roles import build,P

def stage(start):
    name='dcat-blue-qwen2-026-1212-cross'
    n='b3.row40.kv_misdirect.cross_block'
    orig=ROOT/'.codex-tmp/weekend-1212/dcat-blue-qwen2-026-1212-t2'
    raw=(orig/f'trial-{n}.json').read_bytes()
    first=json.loads(raw)
    assert first['code'].startswith('M2_ZERO_HIT') and first['recovery_proven']
    assert all(not r['applied'] for r in first['positions'])
    assert [s['value']['skipped_no_destination'] for s in first['trial_statuses']]==[112,112]
    f=build('qwen2','026',name)
    for k in ('launch.sh','launch.json'):
        assert b'19632' in f[k]
        f[k]=f[k].replace(b'19632',b'19648')
    plan=json.loads(f['plan.json'])
    assert next(r for r in plan['rows'] if r['internal_name']==n)['state']=='EXPECTED_OPEN'
    plan.update(resume_subset=[n],is_first_attempt=False,previous_receipt_sha=hashlib.sha256(raw).hexdigest())
    f['plan.json']=json.dumps(plan).encode()
    v=json.loads(f['validation.json'])
    assert v['recipes'][n]=='text'
    assert v['profiles']['8k']['recovery_check']=='engineering_observed_clean'
    v['recipes'][n]='8k'
    f['validation.json']=json.dumps(v).encode()
    if not start:return
    upload(name,f,stage=True)
    order=dict(previous='dcat-blue-glm-qwen4-1212-t3',jobs=[dict(name=name,sha=hashlib.sha256(f['input.json']).hexdigest())])
    upload('dcat-blue-queue-1212-f',{'sequential.py':(D/'sequential.py').read_bytes(),'order.json':json.dumps(order).encode()},stage=True)
    print(remote("""import os,subprocess
os.chdir('/home/dcat-q38-full-20261201/dcat-blue-queue-1212-f')
print(subprocess.Popen(['python3','sequential.py','--execute'],stdin=subprocess.DEVNULL,stdout=open('queue.log','xb'),stderr=subprocess.STDOUT,start_new_session=True).pid)"""))
if __name__=='__main__':stage(sys.argv[1:]==['--blue-holdout'])

