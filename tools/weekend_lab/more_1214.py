"""Same-instance discovery, injection and restoration. No qualification."""
import sys,json
from projection_1214 import build as original,launch,D,pack
from v4_1214 import controller

RUN="""def run():
    plan=hashlib.sha256(Path('more_probe.py').read_bytes()).hexdigest()
    ids={}
    def generate(label):
        x=call('/v1/completions',req,600)
        save(prefix+label,x)
        assert x['usage']['prompt_tokens']==64 and x['usage']['completion_tokens']==1
        t=x['choices'][0]['token_ids']
        assert len(t)==1
        return t
    def rpc(stage,action):
        assert not call('/is_paused')['is_paused']
        assert call('/pause?mode=wait&clear_cache=false',{})['status']=='paused'
        owner=name+'-'+prefix+stage
        out=call('/collective_rpc',dict(method='more14',args=[mode,action,plan,owner],timeout=120),150)['results']
        save(prefix+stage+'-'+action,out)
        assert sorted(r['rank'] for r in out)==[0,1]
        for r in out:
            assert not r.get('error'),r
            assert ids.setdefault(r['rank'],r['pid'])==r['pid']
            if action=='close':
                assert r['restored']
                assert len(r['bytes_check'])==({24:0,2:1,21:2}[mode] if stage=='inject' else 0)
                for h in r['bytes_check']:assert h['before_sha256']==h['restored_sha256']
            if action=='audit':assert r['idle']
        assert call('/resume',{})['status']=='resumed'
        return out
    for mode in (24,2,21):
        prefix=str(mode)+'-'
        req=dict(prompt=[30+i%170 for i in range(64)],model='micro41',max_tokens=1,seed=42,
                 temperature=1 if mode==24 else 0,return_token_ids=True,ignore_eos=True)
        save(prefix+'request',req)
        rpc('initial','audit')
        generate('warm')
        base=generate('base')
        if base!=generate('repeat'):
            save(prefix+'failure',dict(reason='UNSTABLE_BASELINE'))
            continue
        for stage in ('observe','inject'):
            save('state',dict(phase=prefix+stage))
            rpc(stage,stage)
            try:actual=generate(stage)
            finally:closed=rpc(stage,'close')
            rpc(stage,'audit')
            after=generate(stage+'-after')
            call('/health')
            assert after==base,'RECOVERY_DRIFT'
            sites={r['site'] for r in closed}
            ok=len(sites)==1 and all(r['calls']==r['reads']==1 for r in closed)
            if stage=='observe':
                ok=ok and actual==base and all(r['writes']==r['changed']==0 for r in closed)
                observed=sites
            else:
                ok=ok and sites==observed and all(r['writes']==1 and r['changed']>0 for r in closed)
            save(prefix+stage+'-result',dict(ok=ok,base=base,actual=actual,after=after,qualification_granted=False))
            if not ok:
                save(prefix+'failure',dict(stage=stage,reason='TARGET_CONSUMER_OR_WRITE_UNPROVEN'))
                break
"""

def build(model,rev):
    name,files=original(model,rev)
    cmd=json.loads(files['launch.json'])
    cmd[cmd.index('--worker-extension-cls')+1]='more_probe.More'
    files.update({'more_probe.py':(D/'more_probe.py').read_bytes(),'launch.json':pack(cmd),
                  'run_window.py':controller(RUN.replace('for mode in (24,2,21):','for mode in (21,2):')
                                             if model=='v41' and rev=='more-r2' else RUN)})
    compile(files['more_probe.py'],'worker','exec')
    return name,files

if __name__=='__main__':launch(*build(*sys.argv[1:3]))
