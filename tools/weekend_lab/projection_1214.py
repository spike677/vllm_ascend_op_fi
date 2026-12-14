"""Single-instance read-only discovery, single-site trial, removal and audit."""
import json,sys
from micro_1214 import prepare,launch,pack,D
from v4_1214 import ROOT

RUN="""def run():
    plan=hashlib.sha256(Path('projection_probe.py').read_bytes()).hexdigest()
    req=dict(prompt=[30+i%170 for i in range(64)],model='micro41',max_tokens=1,seed=42,temperature=0,
             return_token_ids=True,ignore_eos=True)
    save('request',req)
    def generate(label):
        x=call('/v1/completions',req,600)
        save(label,x)
        assert x['usage']['prompt_tokens']==64 and x['usage']['completion_tokens']==1
        return x['choices'][0]['token_ids']
    ids={}
    def rpc(label,stage,action):
        assert not call('/is_paused')['is_paused']
        assert call('/pause?mode=wait&clear_cache=false',{})['status']=='paused'
        results=call('/collective_rpc',dict(method='projection23',args=[action,name+'-'+stage,plan],timeout=120),150)['results']
        save(label,results)
        assert len(results)==2 and sorted(r['rank'] for r in results)==[0,1]
        for r in results:
            assert not r.get('error'),r
            assert ids.setdefault(r['rank'],r['pid'])==r['pid']
            if action=='close':assert r['restored']
            if action=='audit':assert r['idle']
        assert call('/resume',{})['status']=='resumed'
        return results
    generate('warm')
    base=generate('base')
    assert base==generate('repeat')
    rpc('initial','observe','audit')
    for stage in ('observe','inject'):
        save('state',dict(phase=stage))
        arms=rpc(stage+'-arm',stage,stage)
        try:actual=generate(stage)
        finally:closed=rpc(stage+'-close',stage,'close')
        rpc(stage+'-audit',stage,'audit')
        after=generate(stage+'-after')
        call('/health')
        assert after==base
        assert len({r['site'] for r in closed})==1
        for r in closed:
            assert r['calls']==r['matched']==1 and r['original_finite'] and r['failed']==0,r
            if stage=='observe':
                assert base==actual and r['consumer_finite'] and r['writes']==r['changed']==0
            else:
                assert r['site']==site and r['reads']==r['writes']==r['changed']==1
                assert r['consumer_inf'] and r['written_inf']
        site=closed[0]['site']
        save(stage+'-result',dict(site=site,closed=closed,token_change=base!=actual,exact=base==after,
                        qualification_granted=False,scope='final shared expert down projection B1 prefill row63'))
"""

def build(model,rev):
    name,files=prepare(model,rev,RUN)
    cmd=json.loads(files['launch.json'])
    cmd[cmd.index('--worker-extension-cls')+1]='projection_probe.Projection'
    files['launch.json']=pack(cmd)
    files['launch.sh']=files['launch.sh'].replace(b'cd /tmp',b'export DCAT_POSITION_ADMIN=projection23\ncd /tmp')
    files['projection_probe.py']=(D/'projection_probe.py').read_bytes()
    files['address_ranges.py']=(ROOT/'dcatpfi_tools/address_ranges.py').read_bytes()
    compile(files['projection_probe.py'],'worker','exec')
    return name,files

if __name__=='__main__':launch(*build(*sys.argv[1:3]))
