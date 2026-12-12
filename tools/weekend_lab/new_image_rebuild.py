"""Rebuild isolated new-image service once. No second injection of any scored name."""
from prepare import D,ROOT,upload,remote,json,sys,hashlib
from prepare_roles import build,P

def remaining(model,t,port):
    first=f'{model}-qwen4-1212-{t}'
    name=f'dcat-blue-{model}-qwen4-1212-t3'
    f=build(model,'qwen4',name)
    plan=json.loads(f['plan.json'])
    doc=json.loads((P/(first+'-review.json')).read_bytes())
    orig=ROOT/'.codex-tmp/weekend-1212'/('dcat-blue-'+first)
    assert doc['forecast_sha']==plan['frozen_sha256']
    assert doc['original_manifest']==hashlib.sha256((orig/'SHA256SUMS.json').read_bytes()).hexdigest()
    assert json.loads((orig/'state.json').read_bytes())['closed']
    done={r['internal_name'] for r in doc['rows'] if r['outcome']!='NOT_OBSERVED'}
    assert done=={p.stem[len('trial-'):] for p in orig.glob('trial-*.json')}
    if len(done)==len(plan['rows']):return None
    assert not (orig/'failure.txt').read_text().endswith('TimeoutError\n')
    # Missing implementations are independent of request validation. Leave
    # the fragile fused and sampling joins until the end.
    priority={'b3.row14.key_integer_quant.token_pre':4,'b3.row14.key_floating_quant.head_pre':4,'b3.row24.sampling_noise_bias':5,'b3.row26.attention_destination':6,
              'b3.row22.position_row_swap':7,'b3.row6.position_clip':8}
    plan['rows'].sort(key=lambda x:priority.get(x['internal_name'],0))
    plan['resume_subset']=[r['internal_name'] for r in plan['rows'] if r['internal_name'] not in done]
    assert not done.intersection(plan['resume_subset'])
    plan['previous_manifest']=doc['original_manifest']
    f['plan.json']=json.dumps(plan).encode()
    for k in ('launch.sh','launch.json'):
        assert b'19632' in f[k]
        f[k]=f[k].replace(b'19632',str(port).encode())
    for k,v in f.items():
        if k.endswith('.py'):compile(v,k,'exec')
    print(name,len(plan['resume_subset']))
    return name,f

def main(start):
    order=dict(previous='dcat-blue-glm-1212-g3',jobs=[])
    for args in [('v2lite','t1',19646),('glm','t2',19647)]:
        result=remaining(*args)
        if not result or not start:continue
        name,f=result
        upload(name,f,stage=True)
        order['jobs'].append(dict(name=name,sha=hashlib.sha256(f['input.json']).hexdigest()))
    if not order['jobs']:return
    upload('dcat-blue-queue-1212-e',{'sequential.py':(D/'sequential.py').read_bytes(),'order.json':json.dumps(order).encode()},stage=True)
    print(remote("""import os,subprocess
os.chdir('/home/dcat-q38-full-20261201/dcat-blue-queue-1212-e')
print(subprocess.Popen(['python3','sequential.py','--execute'],stdin=subprocess.DEVNULL,stdout=open('queue.log','xb'),stderr=subprocess.STDOUT,start_new_session=True).pid)"""))
if __name__=='__main__':main(sys.argv[1:]==['--blue-force-trial'])

