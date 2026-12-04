"""Destructive r4 control: two client requests bypass the host inference socket.

Only the observation tool changes. Controller still installs the frozen r4 wheels.
This reports outcomes, not a concurrent-injection qualification.
"""
import argparse,concurrent.futures,datetime,hashlib,json,os,subprocess,threading,time,traceback
from pathlib import Path

def run(entry,python,row,output,mechanism,profile):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    assert mechanism=='18.api_half'
    env={k:v for k,v in os.environ.items() if k!='PYTHONPATH' and not k.startswith(('DCAT','DEMONCAT'))}
    env['PATH']=str(Path(entry).parent)+':'+str(Path(python).parent)+':'+env.get('PATH','')
    record=dict(status='STARTING',mechanism=mechanism,commands=[],profile=profile,
                source='R4_FROZEN_WHEELS_DIRECT_VLLM_TWO_CLIENTS',qualification_granted=False)
    def save():
        record['updated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
        (output/'run.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    def command(label,args,timeout=150):
        started=time.monotonic()
        try:
            p=subprocess.run(args,env=env,capture_output=True,timeout=timeout)
            out,err,rc=p.stdout,p.stderr,p.returncode;error=None
        except subprocess.TimeoutExpired as exc:
            out,err,rc=exc.stdout or b'',exc.stderr or b'',None;error='TIMEOUT'
        (output/(label+'.stdout')).write_bytes(out);(output/(label+'.stderr')).write_bytes(err)
        item=dict(label=label,returncode=rc,error=error,seconds=time.monotonic()-started,
                  stdout_sha256=hashlib.sha256(out).hexdigest(),stderr_sha256=hashlib.sha256(err).hexdigest())
        record['commands'].append(item);save();return item,out
    def control(action):
        item,raw=command(action,[entry,action+' '+mechanism],210)
        if item['returncode'] is not None:
            try:
                from dcatpfi_tools.presentation import read_saved_output
                body=read_saved_output(raw.decode());(output/(action+'.json')).write_text(json.dumps(body,ensure_ascii=False,indent=2)+'\n')
            except Exception as exc:item['json_read_error']=str(exc);save()
        return item
    def health(label):
        command(label+'-engine',['curl','--silent','--show-error','--max-time','10','--write-out','\nHTTP=%{http_code}','http://127.0.0.1:18947/health'],15)
        command(label+'-readiness',['curl','--silent','--show-error','--max-time','15','--unix-socket','/run/dcatpfi/current/inference.sock',
                '--write-out','\nHTTP=%{http_code}','http://localhost/health'],20)
    save()
    try:
        health('before')
        assert control('inject')['returncode']==0,'INJECT_NOT_ENABLED_NO_CONCURRENCY_CONCLUSION'
        barrier=threading.Barrier(2)
        def request(index):
            payload=dict(model='acceptance',prompt=['Sort 3, 1, 2 in ascending order. Reply only with numbers.','What is two plus two? Reply only with the number.'][index],
                         max_tokens=4,temperature=0,seed=42)
            path=output/('request-'+str(index)+'.json');path.write_text(json.dumps(payload)+'\n')
            barrier.wait(timeout=15);start=time.monotonic()
            # No host socket or host request lock. Preserve HTTP error bodies.
            p=subprocess.run(['curl','--silent','--show-error','--max-time','150','--write-out','\nHTTP=%{http_code}',
                '-H','Content-Type: application/json','-H','X-Request-Id: r4-concurrent-'+str(index),
                '--data-binary','@'+str(path),'http://127.0.0.1:18947/v1/completions'],capture_output=True,timeout=160,env=env)
            end=time.monotonic();(output/('request-'+str(index)+'.stdout')).write_bytes(p.stdout);(output/('request-'+str(index)+'.stderr')).write_bytes(p.stderr)
            return dict(index=index,returncode=p.returncode,start_monotonic=start,end_monotonic=end,
                        stdout_sha256=hashlib.sha256(p.stdout).hexdigest(),stderr_sha256=hashlib.sha256(p.stderr).hexdigest())
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futures=[pool.submit(request,i) for i in (0,1)];record['requests']=[f.result() for f in futures]
        record['client_requests_overlapped']=max(r['start_monotonic'] for r in record['requests'])<min(r['end_monotonic'] for r in record['requests'])
        record['worker_multi_request_frame']='REQUIRES_ACTUAL_SCHEDULER_EVIDENCE; CLIENT_OVERLAP_IS_NOT_PROOF'
        save();health('after-requests');control('query');control('clean');health('after-clean')
        command('audit',['curl','--silent','--show-error','--max-time','30','--unix-socket','/run/dcatpfi/current/inference.sock',
                        '--write-out','\nHTTP=%{http_code}','http://localhost/audit'],35)
        record['status']='OBSERVED_AWAIT_REVIEW'
    except Exception:
        record.update(status='OBSERVATION_INCOMPLETE',error=traceback.format_exc())
        health('failure');control('clean')
    finally:
        command('npu-smi',['npu-smi','info'],15);save()
    return 0 if record['status']=='OBSERVED_AWAIT_REVIEW' else 1

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('row',type=int)
    for n in ('entry','python','output','mechanism','profile'):p.add_argument('--'+n,required=True)
    raise SystemExit(run(**vars(p.parse_args())))
