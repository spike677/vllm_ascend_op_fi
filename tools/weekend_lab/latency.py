"""Use the same isolated Qwen3.8 service configuration with and without B3."""
from pathlib import Path
import re,hashlib,json,statistics,time,subprocess as sp

def memory(stage):
    txt=sp.check_output(['npu-smi','info']).decode()
    Path(stage+'-memory.txt').write_text(txt)
    cards={}
    rows=txt.splitlines()
    for i,row in enumerate(rows):
        m=re.match(r'^\|\s*([25])\s+910B4\s',row)
        if m:
            v=re.search(r'(\d+)\s*/\s*32768\s*\|',rows[i+1])
            cards[m[1]]=int(v[1])
    assert set(cards)=={'2','5'}
    return cards

def benchmark(call,save,audit):
    ref=Path('reference').is_file()
    name='b3.row18.norm_output'
    def control(action,payload):
        result=call('/b3/control',dict(action=action,payload=payload),timeout=460)
        save(action,result)
        assert result['exit_code']==0,action
    if not ref:
        control('list',{})
        save('before-audit',audit())
    prompt='Sort integers 91, 17, 63, 4, 28. Reply only with the sorted list.'
    def measure(stage):
        save('state',dict(phase=stage))
        rec={}
        for n in (4,8):
            args=dict(model='acceptance',prompt=prompt,temperature=0,seed=42,max_tokens=n,logprobs=5,ignore_eos=True)
            times=[]; hashes=[]
            for i in range(9):
                start=time.perf_counter_ns()
                res=call('/v1/completions',args)
                ms=(time.perf_counter_ns()-start)/1e6
                save('%s-%d-%d'%(stage,n,i),dict(request=args,response=res,ms=ms))
                choices=res['choices']
                assert len(choices)==1 and len(choices[0]['logprobs']['token_logprobs'])==n
                if i>=2:
                    hashes.append(hashlib.sha256(json.dumps(choices,sort_keys=True,allow_nan=False).encode()).hexdigest())
                    times.append(ms)
            rec[n]=dict(ms=times,median=statistics.median(times),hashes=hashes,stable=len(set(hashes))==1)
        rec['card_hbm_mb']=memory(stage)
        save(stage,rec)
    if ref:
        measure('reference-results')
        return
    measure('idle')
    control('enable',dict(name=name,owner='blue-idle'))
    try:
        measure('active')
        control('status',{})
    finally:
        control('clean',dict(name=name,owner='blue-idle'))
    save('after-audit',audit())
    measure('cleaned')

if __name__=='__main__':
    import sys
    from prepare import ROOT,D,upload
    key=sys.argv[1]
    assert key in ('reference','extended')
    name='dcat-blue-idle-1212-'+key+'-'+sys.argv[2]
    orig=ROOT/'.codex-tmp/p3-live-20261210/w78/originals/w78'
    path='/home/dcat-q38-full-20261201/'+name
    cmd=json.loads((orig/'launch.json').read_bytes())
    cmd[cmd.index('--name')+1]=name
    cmd[2:2]=['--cidfile',path+'/container.id']
    cmd[next(i for i,v in enumerate(cmd) if v.endswith(':/evidence'))]=path+':/evidence'
    port='19653' if key=='reference' else '19654'
    cmd[cmd.index('--port')+1]=port
    cmd[cmd.index('--enable-prefix-caching')]='--no-enable-prefix-caching'
    shell=(orig/'launch.sh').read_bytes().replace(b'DCAT_B3_PORT=19596',b'DCAT_B3_PORT='+port.encode())
    files={'latency.py':Path(__file__).read_bytes(),'p3_live_checks.py':(D.parent/'p3_live_checks.py').read_bytes()}
    if key=='reference':
        files['reference']=b'plain vLLM'
        i=cmd.index('--worker-extension-cls'); del cmd[i:i+2]
        for suffix in (':/candidate:ro',':/base:ro',':/native:ro',':/helpers:ro'):
            for i,v in enumerate(cmd):
                if v.endswith(suffix):assert cmd[i-1]=='-v';del cmd[i-1:i+1];break
        shell=b'\n'.join(l for l in shell.split(b'python -m pip')[0].splitlines() if not l.startswith(b'export DCAT_'))+b'\ncd /tmp\nexec python -P -m vllm.entrypoints.openai.api_server "$@"\n'
    else:
        files['validation.json']=(orig/'validation.json').read_bytes()
        cmd[next(i for i,v in enumerate(cmd) if v.endswith(':/candidate:ro'))]='/home/dcat-q38-full-20261201/p3-core-idle-d-20261212-daily-install-r3/candidate:/candidate:ro'
    files.update({'launch.json':json.dumps(cmd,indent=2).encode(),'launch.sh':shell,
      'run_window.py':(D/'run_window.py').read_bytes().replace(b'def run():',b'def run():\n    from latency import benchmark\n    return benchmark(call,save,audit)\ndef diagnostic():')})
    upload(name,files)

