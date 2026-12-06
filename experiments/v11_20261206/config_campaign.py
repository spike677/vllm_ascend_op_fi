"""Configuration-copy experiments; no fault hooks or product mutation.

Runs only on the authorized A2 validation server. Every model mount is read-only.
The fixed c22 installation is used, but inference is through the plain vLLM API.
"""
import datetime
import difflib
import fcntl
import hashlib
import json
import pathlib
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request

BASE = pathlib.Path('/home/dcat-q38-full-20261201/b3-pilot-minimal-r1-20261205')
MANIFEST = '72c1ace85d02c1f0ca25a9683b77d6e98fa925ff3e7cef0182a9cdab6b26f458'
PORT = 18961


def write(path, value):
    path = pathlib.Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def run(root):
    root = pathlib.Path(root).resolve()
    assert root.parent == BASE/'configuration-20261206' and root.name.startswith('w')
    state = dict(status='PREPARING', completed=[], current=None, cards=[2, 5],
                 pid=__import__('os').getpid(), source_manifest_sha256=MANIFEST,
                 product_modified=False, qualification_granted=False, isolation_removed=False)
    mutex = threading.RLock()
    def save(**values):
        with mutex:
            state.update(values, updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
            write(root/'state.json', state)
    def diagnostics(path):
        for label, cmd in [('npu-smi',['npu-smi','info']),('docker-top',['docker','top',state['container'],'-eo','pid,args'])]:
            r=subprocess.run(cmd,capture_output=True,text=True,timeout=20)
            (path/(label+'.txt')).write_text(r.stdout+'\n'+r.stderr)
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{PORT}/metrics',timeout=3) as response:
                (path/'metrics.txt').write_bytes(response.read())
        except Exception as e:(path/'metrics-error.txt').write_text(repr(e))
    active = None
    stopped = threading.Event()
    try:
        assert shutil.disk_usage('/home').free >= 10*1024**3
        lock = open('/tmp/dcat-b3-cards-2-5.lock','w')
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        with socket.socket() as sock: assert sock.connect_ex(('127.0.0.1', PORT)) != 0
        candidate = BASE/'candidates/full-c22'
        assert digest(candidate/'source-manifest.json') == MANIFEST
        for name, sha in json.loads((candidate/'source-manifest.json').read_bytes()).items():
            assert digest(candidate/'source'/name) == sha, name
        for name in ('cpu-container.json','no-device.json'):
            r=json.loads((candidate/name).read_bytes())
            assert r['status']=='PASSED' and r['source_manifest_sha256']==MANIFEST
        old = BASE/'windows/w24'
        source_config = pathlib.Path('/home/models/Eco-Tech/Qwen3.8-27B-w8a8/config.json')
        config = json.loads(source_config.read_bytes())
        write(root/'original-config.json',config)
        config_sha = digest(source_config)
        rp=dict(config['text_config']['rope_parameters'])
        rp.update(rope_type='yarn',factor=4.0,original_max_position_embeddings=4096)
        override={'text_config':{'rope_parameters':rp}}
        write(root/'rope-overrides.json', override)
        fault_config=json.loads(json.dumps(config));fault_config['text_config']['rope_parameters']=rp
        write(root/'fault-config-copy.json',fault_config)
        (root/'config.diff').write_text(''.join(difflib.unified_diff(
            json.dumps(config,indent=2).splitlines(True),json.dumps(fault_config,indent=2).splitlines(True),
            fromfile='original',tofile='fault-copy')))
        template=(old/'launch.sh').read_text()
        lines=[line for line in template.splitlines() if not line.startswith('export DCAT_B3')
               and not line.startswith('export LD_PRELOAD=') and not line.startswith('dcatpfi-b3-registry')]
        template='\n'.join(lines)+'\n'
        template=template.replace('dcatpfi_tools.b3_serve','vllm.entrypoints.openai.api_server')
        template=template.replace('--worker-extension-cls demoncat.runtime.vllm_ascend.worker_extension.b3_extension.B3Extension','')
        template=template.replace('--port 18952',f'--port {PORT}').replace('--max-num-seqs 8','--max-num-seqs 1')
        template=template.replace('"image":1','"image":0')
        requests = sorted((old/'05-full/b3_row6_position_clip/baseline').glob('*.request.json'))
        assert len(requests)==16
        inputs=[]
        for p in requests:
            body=json.loads(p.read_bytes())
            assert body['max_tokens'] in (4,8) and body['seed']==42 and body['temperature']==0
            inputs.append((p.name,body))
        write(root/'input-sources.json',[dict(path=str(p),sha256=digest(p)) for p in requests])
        from card_isolation import isolate
        deadline=time.monotonic()+7200
        save(status='RUNNING',started_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
             max_window_seconds=7200,original_config_sha256=config_sha,request_count=len(inputs))
        def watch():
            while not stopped.wait(5):
                try:
                    if time.monotonic()>deadline or (root/'STOP').exists():raise RuntimeError('BOUNDED_WINDOW_OR_OWNER_STOP')
                    with mutex: name=state.get('container')
                    if name:isolate(root,name)
                    save(heartbeat_epoch=time.time())
                except BaseException as e:
                    save(watch_failure=repr(e))
                    if name:subprocess.run(['docker','stop','--time','20',name],capture_output=True,timeout=35)
                    stopped.set()
        threading.Thread(target=watch,daemon=True).start()
        stages=[('baseline',[]),('rope-fault',['--hf-overrides',json.dumps(override)]),
                ('rope-restored',[]),('pcp2',['--prefill-context-parallel-size','2']),
                ('dcp2',['--decode-context-parallel-size','2']),('cp-restored',[])]
        outputs={}
        for stage, extra in stages:
            if stopped.is_set():raise RuntimeError('WINDOW_STOPPED')
            assert shutil.disk_usage('/home').free>=10*1024**3
            path=root/stage;path.mkdir()
            name='dcat-v11-config-'+root.name+'-'+stage
            save(current=stage,container=name)
            script=template.rstrip()+' '+shlex.join(extra)+'\n'
            (path/'launch.sh').write_text(script)
            (path/'launch.diff').write_text(''.join(difflib.unified_diff(template.splitlines(True),script.splitlines(True))))
            args=json.loads((old/'launch.json').read_bytes())
            args=[v.replace('dcat-b3-full-c22-w24-20261206',name).replace(str(old)+':/evidence',str(path)+':/evidence').replace('18952',str(PORT)) for v in args]
            write(path/'launch.json',args);isolate(root,name)
            started=time.monotonic()
            active=subprocess.Popen(args,stdout=(path/'server.log').open('w'),stderr=subprocess.STDOUT)
            ready=False
            while time.monotonic()-started<900 and not stopped.is_set():
                if active.poll() is not None:break
                try:
                    with urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health',timeout=2):pass
                    ready=True;break
                except Exception:time.sleep(3)
            result=dict(stage=stage,ready=ready,startup_seconds=time.monotonic()-started,requests=[])
            if ready:
                for request_name,body in inputs:
                    save(current=stage,request=request_name)
                    write(path/request_name,body)
                    req=urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
                    begin=time.monotonic()
                    try:
                        with urllib.request.urlopen(req,timeout=300) as response:raw=response.read();status=response.status
                    except urllib.error.HTTPError as e:raw=e.read();status=e.code
                    except Exception:
                        diagnostics(path);raise
                    (path/request_name.replace('.request.json','.response.json')).write_bytes(raw)
                    value=json.loads(raw)
                    item=dict(name=request_name,seconds=time.monotonic()-begin,http=status,sha256=hashlib.sha256(raw).hexdigest(),
                              choices=value.get('choices'),usage=value.get('usage'),error=value.get('error'))
                    result['requests'].append(item);write(path/'result.json',result)
                    if status!=200:break
                result['classification']='RUNNING' if all(x['http']==200 for x in result['requests']) else 'RUNTIME_EXCEPTION'
            else:
                result.update(classification='STARTUP_FAILURE',exit_code=active.poll())
                diagnostics(path)
            if active.poll() is None:
                subprocess.run(['docker','stop','--time','30',name],capture_output=True,timeout=45)
                active.wait(timeout=20)
            result['seconds']=time.monotonic()-started
            write(path/'result.json',result);outputs[stage]=result
            save(completed=state['completed']+[stage],request=None,container=None)
            if stage=='baseline' and result['classification']!='RUNNING':raise RuntimeError('BASELINE_FAILED')
        assert digest(source_config)==config_sha,'ORIGINAL_CONFIG_CHANGED'
        write(root/'results.json',outputs)
        save(status='COLLECTED_REVIEW_REQUIRED',current=None)
    except BaseException:
        save(status='PAUSED',error=traceback.format_exc())
    finally:
        stopped.set()
        if active is not None and active.poll() is None:
            subprocess.run(['docker','stop','--time','30',state['container']],capture_output=True,timeout=45)
        save(isolation_removed=True,ended_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
        write(root/'SHA256SUMS.json',{str(p.relative_to(root)):digest(p) for p in root.rglob('*') if p.is_file() and p.name not in ('SHA256SUMS.json','controller.log')})


if __name__=='__main__':run(sys.argv[1])
