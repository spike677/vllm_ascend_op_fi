"""One isolated GLM rebuild after validating the actual Ascend KernelOverride."""
from prepare import sample,upload,remote,D,json,hashlib
import sys

def main(start):
    name='dcat-blue-glm-1212-g3'
    files=sample(name)
    assert b'--blue-glm-sampling' in files['launch.sh'] and b'19642' in files['launch.sh']
    assert b'KernelOverride' in files['lab_sampler.py']
    for k,v in files.items():
        if k.endswith('.py'):compile(v,k,'exec')
    if not start:return
    upload(name,files,stage=True)
    order=dict(previous='dcat-blue-q4-1212-router',jobs=[dict(name=name,sha=hashlib.sha256(files['input.json']).hexdigest())])
    upload('dcat-blue-queue-1212-c',{'sequential.py':(D/'sequential.py').read_bytes(),'order.json':json.dumps(order).encode()},stage=True)
    print(remote("""import os,subprocess
os.chdir('/home/dcat-q38-full-20261201/dcat-blue-queue-1212-c')
print(subprocess.Popen(['python3','sequential.py','--execute'],stdin=subprocess.DEVNULL,stdout=open('queue.log','xb'),stderr=subprocess.STDOUT,start_new_session=True).pid)"""))
if __name__=='__main__':main(sys.argv[1:]==['--blue-glm-sampling'])

