"""One justified router retry after the last holdout window."""
from prepare import plan,upload,remote,D,json,hashlib
import sys
def main(start):
    name='dcat-blue-q4-1212-router'
    f=plan(name,'w69')
    assert b'--blue-state-trial' in f['launch.sh'] and b'19641' in f['launch.sh']
    assert b'def observe_expert(' in f['blue_worker.py'] and b'def expert(' not in f['blue_worker.py']
    assert b"['control','router'] if name.endswith('-router')" in f['run_window.py']
    if not start:return
    upload(name,f,stage=True)
    order=dict(previous='dcat-blue-qwen2-026-1212-t1-native',
        jobs=[dict(name=name,sha=hashlib.sha256(f['input.json']).hexdigest())])
    upload('dcat-blue-queue-1212-b',{'sequential.py':(D/'sequential.py').read_bytes(),'order.json':json.dumps(order).encode()},stage=True)
    print(remote("""import os,subprocess
os.chdir('/home/dcat-q38-full-20261201/dcat-blue-queue-1212-b')
print(subprocess.Popen(['python3','sequential.py','--execute'],stdin=subprocess.DEVNULL,stdout=open('queue.log','xb'),stderr=subprocess.STDOUT,start_new_session=True).pid)"""))
if __name__=='__main__':main(sys.argv[1:]==['--blue-state-trial'])
