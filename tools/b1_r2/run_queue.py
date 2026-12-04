"""Resume the explicitly prepared r2 windows serially, reviewing each before the next."""
import argparse, datetime, hashlib, json, subprocess, sys, time
from pathlib import Path
from tools.b1_r2.prepare_window import launch
from tools.b1_r2.fetch_window import fetch
from tools.b1_r2.collect_logs import collect,review as review_logs
from tools.b1_r2.review_window import review

ROOT=Path(__file__).resolve().parents[2]
DOC=ROOT/'docs/worker_core_v1/q38_a2_full_20261201/b1-r2-product-20261204'
def load(p):return json.loads(Path(p).read_bytes())
def write(p,data):Path(p).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf8',newline='\n')
def clock():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def state(**changes):
    p=DOC/'state.json';value=load(p);value.update(changes,updated_at=clock());write(p,value)
def read_remote(root):
    code='import json,pathlib; r=pathlib.Path('+repr(root)+'); p=r/"summary.json"; p=p if p.exists() else r/"state.json"; print(p.read_text() if p.exists() else json.dumps({"status":"STARTING"}))'
    p=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=code.encode(),capture_output=True,timeout=30)
    if p.returncode:raise RuntimeError(p.stderr.decode(errors='replace'))
    return json.loads(p.stdout)

def run(names,continue_on_failure=False):
    failures=[]
    for name in names:
        folder=ROOT/'.codex-tmp/b1-r2'/name;review_path=DOC/(name+'-review.json');logs_path=DOC/(name+'-logs.json')
        originals=folder.with_name(folder.name+'-originals');replay=originals/'replay'
        if review_path.exists():
            proof=load(review_path);assert proof['status']=='PASSED' and proof['optional_wheel_sha256']=='a9b8a5e87ca63dd9bd99f4eed25334d30cdf6f61d522fe518b97d2d083e387df';continue
        running=load(folder/'launch.json') if (folder/'launch.json').exists() else launch(folder)
        root=running['root'];state(status='A2_RUNNING',current_window=running,remote_phase=name)
        print(json.dumps(dict(window=name,root=root,status='RUNNING')),flush=True)
        deadline=time.monotonic()+7200;last=None;errors=0
        while time.monotonic()<deadline:
            try:snapshot=read_remote(root);errors=0
            except Exception as error:
                errors+=1;print('READ_STATUS_RETRY '+repr(error),flush=True)
                if errors>=5:raise
                time.sleep(15);continue
            phase=snapshot.get('phase',snapshot['status'])
            if phase!=last:
                last=phase;state(remote_phase=phase,remote_updated_utc=snapshot.get('updated_utc'),actual_demos=snapshot.get('demos',[]))
                print(json.dumps(dict(window=name,status=snapshot['status'],phase=phase)),flush=True)
            if snapshot.get('isolation_removed') and phase=='WINDOW_CLOSED':break
            time.sleep(20)
        else:raise TimeoutError('OWNED_WINDOW_NOT_CLOSED: '+root)
        print('COLLECTING '+name,flush=True)
        state(status='REVIEWING_CLOSED_WINDOW',remote_phase=name,current_window=dict(running,isolation_removed=True))
        if not originals.exists():
            collect(root);fetch(root,originals)
        if snapshot['status']!='PASSED_AWAIT_INDEPENDENT_REVIEW' and not continue_on_failure:
            state(status='A2_WINDOW_FAILED',current_window=None,last_failure=snapshot)
            raise RuntimeError('WINDOW_FAILED_ORIGINALS_PRESERVED: '+root)
        try:
            proof=review(replay,ROOT/'.codex-tmp/b1-r2/r1-demo-replay' if name.startswith('text3') else None)
            review_logs(replay,logs_path)
        except Exception as error:
            if not continue_on_failure:raise
            manifest=load(replay/'source/manifest.json')
            optional=next(v['sha256'] for n,v in manifest.items() if n.startswith('wheels/dcatpfi_effect-'))
            proof=dict(status='FAILED_ORIGINALS_PRESERVED',error=repr(error),window_error=snapshot.get('error'),
                       source_commit=snapshot['job']['source_commit'],implementation_sha256=snapshot['job']['implementation_sha256'],
                       optional_wheel_sha256=optional,profile=snapshot['job']['profile'],rows=[],
                       originals_verified=True,isolation_removed=True,collection_sha256=hashlib.sha256((originals/'collection.json').read_bytes()).hexdigest())
            failures.append(name)
        write(review_path,proof)
        p=DOC/'state.json';s=load(p);s['windows'].append(dict(running,status=proof['status'],isolation_removed=True,review=review_path.name,review_sha256=hashlib.sha256(review_path.read_bytes()).hexdigest(),original_archive_sha256=load(originals/'collection.json')['archive_sha256']))
        s.update(status='WINDOW_REVIEW_PASSED',current_window=None,updated_at=clock(),remote_phase=name);write(p,s)
        print(json.dumps(dict(window=name,status=proof['status'],rows=len(proof['rows']))),flush=True)
    state(status='WINDOWS_COMPLETED_WITH_RECORDED_FAILURES' if failures else 'ALL_QUEUED_WINDOWS_REVIEWED',recorded_failures=failures,current_window=None,remote_phase='PACKAGING_PENDING')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('windows',nargs='+');p.add_argument('--continue-on-failure',action='store_true');a=p.parse_args()
    run(a.windows,a.continue_on_failure)
