"""Finish only missing trials after the rank-only refusal reporting error."""
from prepare import remote,upload,D,ROOT,hashlib,json,sys
from prepare_roles import build,P

def jobs():
    for i,(model,image) in enumerate([('glm','026'),('glm','qwen4'),('qwen2','026')]):
        name=f'dcat-blue-{model}-{image}-1212-t2'
        files=build(model,image,name)
        for k in ('launch.json','launch.sh'):
            assert b'19632' in files[k]
            files[k]=files[k].replace(b'19632',str(19643+i).encode())
        if i==0:
            doc=json.loads((P/'glm-026-1212-t1-review.json').read_bytes())
            j=json.loads(files['plan.json'])
            assert doc['forecast_sha']==j['frozen_sha256']
            missing=[r['internal_name'] for r in doc['rows'] if r['outcome']=='NOT_OBSERVED']
            assert missing==['b3.row2.weight_bit_corruption','b3.row21.weight_scale_corruption','generic.weight.zero']
            orig=ROOT/'.codex-tmp/weekend-1212/dcat-blue-glm-026-1212-t1'
            assert all(not (orig/('trial-'+n+'.json')).exists() for n in missing)
            j.update(resume_subset=missing,previous_manifest=doc['original_manifest'])
            files['plan.json']=json.dumps(j).encode()
        for k,v in files.items():
            if k.endswith('.py'):compile(v,k,'exec')
        yield name,files

def start():
    order=dict(previous='dcat-blue-v2lite-qwen4-1212-t1',jobs=[])
    native=json.loads(remote("""from pathlib import Path
import json
q=Path('/home/dcat-q38-full-20261201/dcat-blue-queue-1212-a')
assert (q/'STOP').is_file()
jobs=json.loads((q/'order.json').read_text())['jobs']
for job in jobs[-3:]:assert not (q.parent/job['name']/'controller.log').exists()
print(json.dumps(jobs[-1]))"""))
    assert native['name']=='dcat-blue-qwen2-026-1212-t1-native'
    for name,f in jobs():
        upload(name,f,stage=True)
        order['jobs'].append(dict(name=name,sha=hashlib.sha256(f['input.json']).hexdigest()))
    order['jobs'].append(native)
    upload('dcat-blue-queue-1212-d',{'sequential.py':(D/'sequential.py').read_bytes(),'order.json':json.dumps(order).encode()},stage=True)
    print(remote("""import os,subprocess
os.chdir('/home/dcat-q38-full-20261201/dcat-blue-queue-1212-d')
print(subprocess.Popen(['python3','sequential.py','--execute'],stdin=subprocess.DEVNULL,stdout=open('queue.log','xb'),stderr=subprocess.STDOUT,start_new_session=True).pid)"""))
if __name__=='__main__':
    if sys.argv[1:]==['--blue-force-trial','--blue-holdout']:start()
    else:print([n for n,_ in jobs()])

