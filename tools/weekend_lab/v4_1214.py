"""Dec 14 development runs. No previous reservation, preemption or qualification."""
import json,hashlib,sys,subprocess,base64
from pathlib import Path
from prepare import ROOT,D,upload,remote
from image_stage import P,identity
from archive import BASE

OUT=P.parent/'v4-blue-20261214'
OUT.mkdir(exist_ok=True)
PIN='f17f23b56b4ed8356cf742ae3de7bc57bf565518b6a0984af5207b9e06edae76'
def sha(b):return hashlib.sha256(b).hexdigest()
def pack(d):return (json.dumps(d,sort_keys=True,indent=2,ensure_ascii=False)+'\n').encode()

def controller(run):
    s=(D/'run_window.py').read_text()
    s=s[:s.index('def run():')]+run+'\n'+s[s.index('def main():'):]
    expiry=" or not Path('/proc/1153272').exists()"
    assert s.count(expiry)==1
    s=s.replace(expiry,'')
    s=s.replace('7100','6900')
    s=s.replace("    start=time.monotonic()", """    for i in (2,5):
        probe=sp.run(['fuser','/dev/davinci'+str(i)],capture_output=True)
        assert probe.returncode==1 and not probe.stdout.strip() and not probe.stderr.strip(),'DEVICE_BUSY'
    start=time.monotonic()""")
    s=s.replace("    before=sp.check_output", """    from card_scan import preflight
    save('card-scan',preflight(root))
    visible=('ASCEND_RT_VISIBLE_DEVICES','ASCEND_VISIBLE_DEVICES','ASCEND_HOME_PATH','HCCL_SOCKET_IFNAME','VLLM_USE_V2_MODEL_RUNNER','VLLM_WORKER_MULTIPROC_METHOD','DCAT_IMAGE_DIGEST','DCAT_P3_ON_DEMAND')
    save('prelaunch14',dict(host={k:os.getenv(k) for k in visible},
         image=cmd[cmd.index('--entrypoint')+2],devices=[cmd[j+1] for j,k in enumerate(cmd) if k=='--device'],
         script=hashlib.sha256(Path('service.sh').read_bytes()).hexdigest()))
    before=sp.check_output""")
    s=s[:s.index('    def stop():')]+"""    def stop():
        Path('DONE').touch()
    def watch():
        while not done.wait(4):
            if time.monotonic()-start>=6840 or Path('STOP').exists():
                stop();return
"""+s[s.index('    done=threading.Event()'):]
    s=s.replace("        done.set();stop()","        done.set();stop()\n        if 'proc' in locals():proc.wait(timeout=65)")
    assert "'docker','stop'" not in s
    compile(s,'run_window.py','exec')
    return s.encode()

def norm():
    old=BASE/'dcat-blue-v1a-qwen25-1212-r2'
    cmd=json.loads((old/'launch.json').read_bytes())
    name='dcat-blue-1214-v1-norm-r1'
    cmd=[v.replace(old.name,name).replace('p3-core-idle-i-','p3-core-idle-k-') for v in cmd]
    cmd[cmd.index('--port')+1]='19701'
    gate=json.loads((P/'v1-install-v1a-k.json').read_bytes())
    assert gate['source_manifest_sha256']==PIN and gate['c37']['admissible']
    assert gate['image']==identity('v1a')['config_id']==cmd[cmd.index('--entrypoint')+2]
    files={f:(old/f).read_bytes() for f in ['launch.sh','validation.json','p3_live_checks.py']}
    files['launch.sh']=files['launch.sh'].replace(b'19658',b'19701')
    files['launch.json']=pack(cmd)
    files['v1_representative.py']=(D/'v1_representative.py').read_bytes()
    files['run_window.py']=controller("""def run():
    from v1_representative import representative
    return representative(call,save,audit)
""")
    return name,files

def launch(name,files,pin=None):
    cmd=json.loads(files['launch.json'])
    assert cmd[cmd.index('--name')+1]==name and name.startswith('dcat-blue-1214-')
    assert [cmd[i+1] for i,x in enumerate(cmd) if x=='--device' and cmd[i+1][-1].isdigit()]==['/dev/davinci2','/dev/davinci5']
    image=cmd[cmd.index('--entrypoint')+2]
    if name.startswith('dcat-blue-1214-q4-'):
        assert image=='sha256:0e8b443dc96e2b6e66180ee657e735240356a9bbb64b6362644cfa2d599ea7e7'
    elif name.startswith(('dcat-blue-1214-idle-','dcat-blue-1214-q38-')):
        assert image=='sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702'
    else:assert image in [identity(k)['config_id'] for k in ['v1a','v1b']]
    candidate=next((s.split(':')[0] for s in cmd if s.endswith(':/candidate:ro')),None)
    assert bool(candidate)==bool(pin)
    # PID 1 in a private PID namespace. Terminate only the service started here.
    assert '--pid' not in cmd and not any(x.startswith('--pid=') for x in cmd)
    script=files['launch.sh']
    marker=b'exec python -P -m '
    if marker in script:
        audit=b"env | grep -E '^(ASCEND_(RT_)?VISIBLE_DEVICES|ASCEND_HOME_PATH|HCCL_SOCKET_IFNAME|VLLM_USE_V2_MODEL_RUNNER|VLLM_WORKER_MULTIPROC_METHOD|DCAT_IMAGE_DIGEST|DCAT_P3_ON_DEMAND)=' > /evidence/prelaunch-env.txt || true\nls -l /dev/davinci* > /evidence/prelaunch-devices.txt\n"
        script=script.replace(marker,audit+marker)
    files['service.sh']=script
    files['launch.sh']=b"""set -eu
test "$BASHPID" = 1
timeout -k 20s 6800s bash /evidence/service.sh "$@" &
service=$!
while kill -0 "$service" 2>/dev/null; do
  if test -f /evidence/DONE || test -f /evidence/STOP; then
    kill -TERM "$service" 2>/dev/null || true
    break
  fi
  sleep 1
done
wait "$service"
"""
    for module in ('p3_docker_inventory.py','card_scan.py'):
        files[module]=(D.parent/module).read_bytes()
    plan=dict(image=image,source_manifest=pin,files={k:sha(v) for k,v in files.items()},qualification_granted=False)
    f=OUT/(name+'-input.json')
    if f.exists() and f.read_bytes()!=pack(plan):raise ValueError('FROZEN_PLAN_CHANGED')
    f.write_bytes(pack(plan))
    print(name,image,sha(pack(plan)))
    if sys.argv[-1]!='--start':return
    check="""import os,shutil,subprocess as sp,hashlib
from pathlib import Path
assert shutil.disk_usage('/home').free>=10*1024**3
assert sp.check_output(['docker','image','inspect','--format','{{.Id}}',image]).decode().strip()==image
if candidate:assert hashlib.sha256((Path(candidate)/'source-manifest.json').read_bytes()).hexdigest()==pin
n=sp.check_output(['npu-smi','info']).decode()
for i in (2,5):
 assert 'No running processes found in NPU %s'%i in n,'BUSY_'+str(i)
 r=sp.run(['fuser','/dev/davinci'+str(i)],capture_output=True)
 assert r.returncode==1 and not (r.stdout+r.stderr).strip(),('DEVICE_BUSY',i,r.stdout,r.stderr)
"""
    remote('candidate,pin,image='+repr((candidate,pin,image))+'\n'+check)
    # Keep larger inputs outside the inline SSH staging payload.
    small={k:b for k,b in files.items() if len(b)<60000}
    upload(name,small,stage=True)
    folder='/home/dcat-q38-full-20261201/'+name
    stage=ROOT/'.codex-tmp'/name
    stage.mkdir(exist_ok=False)
    for k,b in list(files.items())+[('input.json',pack(plan['files']))]:
        if k in small and k!='input.json':continue
        assert Path(k).name==k
        (stage/k).write_bytes(b)
        subprocess.run(['scp','-q',str(stage/k),'npu-dual:'+folder+'/'+k],check=True)
    print(remote(f"""import os,subprocess,hashlib
os.chdir('{folder}')
assert hashlib.sha256(open('input.json','rb').read()).hexdigest()=='{sha(pack(plan['files']))}'
print(subprocess.Popen(['python3','run_window.py'],stdin=subprocess.DEVNULL,stdout=open('controller.log','xb'),stderr=subprocess.STDOUT,start_new_session=True).pid)"""))

if __name__=='__main__':
    launch(*norm(),pin=PIN)
