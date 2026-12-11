"""One bounded mirror retry of the exact A3 image; no image or data deletion."""
import argparse, datetime, hashlib, json, subprocess
from prepare_ca66_v1_no_device import ROOT, remote

P=ROOT/'docs/v1.1-20261206/entry-audit-20261207/weekend-20261211'
BASE='/home/dcat-q38-full-20261201/weekend-20261211/image-030post2-a3-r2'

def save(name, value):
    (P/name).write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('start','status'));a=parser.parse_args()
    if a.action=='start':
        metadata=ROOT/'.codex-tmp/framework-image-metadata/v0.30.0.post2-a3-20261211/summary.json'
        m=json.loads(metadata.read_bytes());preflight=json.loads((P/'e-a3-mirror-preflight.json').read_bytes())
        assert preflight['exact_digest_verified'] and preflight['sha256']==m['arm64_manifest_digest']
        files={'metadata.json':metadata,'pull.py':ROOT/'tools/weekend_image_pull.py'}
        hashes={n:hashlib.sha256(f.read_bytes()).hexdigest() for n,f in files.items()}
        code="import pathlib,subprocess,shutil\n"
        code+="assert shutil.disk_usage('/home').free>=79*1024**3,'IMAGE_BUDGET_PLUS_RESERVE'\n"
        code+="assert not subprocess.check_output(['docker','ps','--filter','label=owner=demoncat','--format','{{.Names}}']).strip(),'ACTIVE_DEVICE_WINDOW'\n"
        code+="assert not any(n.startswith('dcat-') for n in subprocess.check_output(['docker','ps','--format','{{.Names}}']).decode().splitlines()),'ACTIVE_NAMED_WINDOW'\n"
        code+='pathlib.Path('+repr(BASE)+').mkdir(exist_ok=False)\n'
        remote(code)
        for n,f in files.items():
            subprocess.run(['scp',str(f),'npu-dual:'+BASE+'/'+n],check=True,capture_output=True)
        code='import pathlib,subprocess,json,hashlib,datetime\np=pathlib.Path('+repr(BASE)+')\n'
        code+='for n,h in '+repr(hashes)+'.items():assert hashlib.sha256((p/n).read_bytes()).hexdigest()==h,n\n'
        code+="cmd=['python3',str(p/'pull.py'),str(p/'metadata.json'),str(p),'--registry','quay.nju.edu.cn']\n"
        code+="with (p/'controller.log').open('wb') as log: child=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)\n"
        code+="r=dict(pid=child.pid,command=cmd,started_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),directory=str(p),input_sha256="+repr(hashes)+")\n"
        code+="(p/'launch.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))"
        result=json.loads(remote(code));save('e-a3-mirror-launch.json',result)
        state=json.loads((P/'state.json').read_bytes());state['E']=dict(status='A3_EXACT_DIGEST_MIRROR_RETRY_RUNNING',remote=BASE,pid=result['pid'],existing_data_deleted=False)
        state['updated_at']=datetime.datetime.now(datetime.timezone.utc).isoformat();save('state.json',state)
        print(json.dumps(result));return
    code='import pathlib,json,os\np=pathlib.Path('+repr(BASE)+')\n'
    code+="r=json.loads((p/'state.json').read_bytes()) if (p/'state.json').exists() else dict(status='STARTING')\n"
    code+="r['controller_log']=(p/'controller.log').read_text()[-2000:] if (p/'controller.log').exists() else ''\n"
    code+="f=p/'pull.log'\nif f.exists():\n with f.open('rb') as stream:\n  stream.seek(max(0,f.stat().st_size-3000));r['pull_log_tail']=stream.read().decode(errors='replace')\n"
    code+="print(json.dumps(r))"
    result=json.loads(remote(code));save('e-a3-mirror-status.json',result)
    print(json.dumps({k:v for k,v in result.items() if not k.endswith('log_tail')}))

if __name__=='__main__':main()
