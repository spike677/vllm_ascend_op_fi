"""Candidate-specific rerun of failed request joins; original scores stay immutable."""
from prepare import D,ROOT,upload,remote,json,sys,hashlib
from prepare_roles import build,P

def main(start):
    order=dict(previous='dcat-blue-idle-1212-extended-r2',jobs=[])
    folder=ROOT/'.codex-tmp/contracts-candidates/p3-core-idle-f-20261212'
    source=hashlib.sha256((folder/'source-manifest.json').read_bytes()).hexdigest()
    assert source=='868a93ddb67bcb6ee64d087642a58de7b76c97b778cf50b5790e689d2acd8ba2'
    assert [i['exit_code'] for i in json.loads((folder/'daily-install-r3.json').read_bytes())]==[0,0]
    for model,port in [('v2lite',19655),('glm',19656)]:
        name=f'dcat-blue-{model}-qwen4-1212-join'
        f=build(model,'qwen4',name)
        plan=json.loads(f['plan.json'])
        chosen=['b3.row22.position_row_swap','b3.row6.position_clip']
        if model=='glm':chosen.insert(1,'b3.row26.attention_destination')
        plan['rows'].sort(key=lambda x:chosen.index(x['internal_name']) if x['internal_name'] in chosen else 99)
        assert [x['internal_name'] for x in plan['rows'][:len(chosen)]]==chosen
        plan.update(resume_subset=chosen,post_score=True,candidate_sha256=source)
        f['plan.json']=json.dumps(plan).encode()
        for k in ('launch.json','launch.sh'):
            assert b'19632' in f[k]
            f[k]=f[k].replace(b'19632',str(port).encode())
        assert b'p3-core-misdirect-effect-20261212' in f['launch.json']
        f['launch.json']=f['launch.json'].replace(b'p3-core-misdirect-effect-20261212',folder.name.encode())
        print(name,chosen)
        if not start:continue
        upload(name,f,stage=True)
        order['jobs'].append(dict(name=name,sha=hashlib.sha256(f['input.json']).hexdigest()))
    if not start:return
    upload('dcat-blue-queue-1212-g',{'sequential.py':(D/'sequential.py').read_bytes(),'order.json':json.dumps(order).encode()},stage=True)
    print(remote("""import os,subprocess
os.chdir('/home/dcat-q38-full-20261201/dcat-blue-queue-1212-g')
print(subprocess.Popen(['python3','sequential.py','--execute'],stdin=subprocess.DEVNULL,stdout=open('queue.log','xb'),stderr=subprocess.STDOUT,start_new_session=True).pid)"""))
if __name__=='__main__':main(sys.argv[1:]==['--blue-force-trial'])

