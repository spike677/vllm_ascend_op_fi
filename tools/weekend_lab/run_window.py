"""Single-tenant, one attempt only. Always retain stopped container and all evidence."""
import fcntl,os,subprocess as sp,sys,json,time,threading,traceback,shutil,socket,urllib.request,urllib.error,hashlib
from pathlib import Path
root=Path.cwd()
cmd=json.loads(Path('launch.json').read_bytes())
name=cmd[cmd.index('--name')+1]
port=int(cmd[cmd.index('--port')+1])
def save(label,x):
    Path(label+'.json').write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def call(path,data=None,timeout=300):
    req=urllib.request.Request('http://127.0.0.1:'+str(port)+path,data=None if data is None else json.dumps(data).encode(),headers={'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(req,timeout=timeout) as res:return json.loads(res.read() or b'{}')
    except urllib.error.HTTPError as e:
        Path('http-failure.bin').write_bytes(e.read());raise
def rpc(method,*args):
    x=call('/collective_rpc',dict(method=method,args=args,timeout=180))['results']
    assert sorted(v['rank'] for v in x)==[0,1] and all(v.get('ok',True) for v in x),str(x)[:800]
    return x
def control(action,payload=None):return rpc('demoncat_b3',action,payload or {})
def audit():
    from p3_live_checks import audit_members
    x=control('audit');audit_members(x,(0,1));return x
def reset(label,boots):
    assert call('/pause?mode=wait&clear_cache=false',{})['status']=='paused'
    a=audit()
    reset=call('/reset_prefix_cache?reset_external=true',{})
    assert reset.get('success') is True,reset
    p=dict(phase='prepare',boot_ids=boots,prefix_reset_confirmed=True)
    prep=control('request_state_reset',p)
    p.update(phase='commit',tokens={str(x['rank']):x['value']['token'] for x in prep})
    result=control('request_state_reset',p)
    assert all(r['value']['evidence']['all_views_zero_verified'] for r in result)
    save(label+'-reset',dict(prepared=prep,reset=result,audit_before=a,audit_after=audit()))
    assert call('/resume',{})['status']=='resumed'
def run():
    if Path('plan.json').is_file():
        from role_trials import trials
        return trials(call,save,audit)
    call('/b3/control',dict(action='list',payload={}))
    body=dict(model='acceptance',temperature=0,seed=42,max_tokens=4,logprobs=5,
              prompt='A blue notebook, a red pencil and a small map. '*192+'Sort integers 91, 17, 63, 4, 28. Answer:')
    save('request',body)
    def generate(label):
        save('state',dict(phase=label,time=time.time()))
        x=call('/v1/completions',body,600)
        save(label+'-output',x);assert x.get('choices')
        return x['choices']
    import math
    def valid(y):
        return len(y)==1 and len(y[0]['logprobs']['token_logprobs'])==4 and all(math.isfinite(t) for t in y[0]['logprobs']['token_logprobs'])
    warm=generate('warmup')
    refs=[generate('baseline-'+str(i)) for i in range(3)]
    assert all(valid(y) for y in [warm]+refs)
    base=refs[0];stable=all(y==base for y in refs)
    save('pre-arm',dict(stable=stable,criterion='bitwise' if stable else 'observed_fluctuation_function_check',surface='API choices with logprobs',qualification_granted=False))
    modes=['control','router'] if name.endswith('-router') else ['control','value','key','compressed','raw','ssm','conv','router']
    for mode in modes:
        a=audit()
        installed=rpc('blue_state',mode);save(mode+'-arm',installed)
        boots={str(r['rank']):r['boot'] for r in installed}
        fault=generate(mode)
        events=rpc('blue_state','detach');save(mode+'-events',events)
        assert all(not r['pins'] and boots[str(r['rank'])]==r['boot'] for r in events)
        reset(mode,boots)
        clean=generate(mode+'-health')
        result=dict(boots=boots,mode=mode,modified=[r['wrote'] for r in events],
            output_changed=fault!=base,stable=stable,exact=clean==base,
            restored=valid(clean) and (not stable or clean==base),recovery='STATE_RESET',audit=audit(),qualification_granted=False)
        save(mode+'-result',result)
        assert result['restored'],'CLEAN_DRIFT'
def main():
    assert root.name==name and name.startswith('dcat-blue-')
    assert shutil.disk_usage('/home').free>=10*1024**3
    lock=open('/tmp/dcat-b3-cards-2-5.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for f,h in json.loads(Path('input.json').read_bytes()).items():
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
    assert not sp.run(['docker','inspect',name],capture_output=True).returncode==0
    before=sp.check_output(['npu-smi','info']).decode()
    Path('before.txt').write_text(before)
    assert all('No running processes found in NPU %s'%i in before for i in (2,5))
    with socket.socket() as sock:sock.bind(('127.0.0.1',port))
    start=time.monotonic()
    def stop():
        ident=Path('container.id')
        if ident.is_file() and ident.read_text().strip():
            sp.run(['docker','stop','-t','25',ident.read_text().strip()],timeout=60)
    def watch():
        while not done.wait(5):
            if time.monotonic()-start>=7100 or Path('STOP').exists() or not Path('/proc/1153272').exists():
                stop();return
    done=threading.Event();state='FAILED'
    try:
        save('state',dict(phase='starting',time=time.time()))
        proc=sp.Popen(cmd,stdout=open('server.log','wb'),stderr=sp.STDOUT)
        threading.Thread(target=watch,daemon=True).start()
        while time.monotonic()-start<1200:
            assert proc.poll() is None,'SERVER_EXIT'
            try:call('/health',timeout=4);break
            except (OSError,ValueError):time.sleep(4)
        else:raise TimeoutError()
        run();state='FINISHED'
    except BaseException:
        Path('failure.txt').write_text(traceback.format_exc());raise
    finally:
        done.set();stop()
        Path('after.txt').write_bytes(sp.check_output(['npu-smi','info']))
        save('state',dict(phase=state,elapsed=time.monotonic()-start,closed=True))
        save('SHA256SUMS',{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir() if p.is_file() and p.name!='controller.log'})
if __name__=='__main__':main()
