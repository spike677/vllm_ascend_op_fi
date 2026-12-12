"""Pinned official A2 V1 representative. Explicitly no A3 qualification."""
import sys, json, hashlib
from pathlib import Path

NAME='b3.row18.norm_output'
def representative(call,save,audit):
    from pathlib import Path
    def ctl(action,**payload):
        result=call('/b3/control',dict(action=action,payload=payload),timeout=500)
        save(action,result)
        assert result['exit_code']==0,(action,result.get('code'))
        return result
    def infer(stage):
        req=dict(model='acceptance',prompt='Sort 91, 17, 63, 4, 28. Reply with the sorted list.',max_tokens=4,
                 seed=42,logprobs=5,temperature=0,ignore_eos=True)
        result=call('/v1/completions',req)
        save(stage,dict(request=req,response=result))
        choice=result['choices']
        assert len(choice)==1 and len(choice[0]['logprobs']['token_logprobs'])==4
        return hashlib.sha256(json.dumps(choice,sort_keys=True,allow_nan=False).encode()).hexdigest()
    plain=infer('before-control')
    ctl('list')
    raw=call('/collective_rpc',dict(method='demoncat_b3',args=['bootstrap',{}],timeout=240))
    save('identity',raw)
    ranks=raw['results']
    assert sorted(r['rank'] for r in ranks)==[0,1]
    for r in ranks:
        v=r['value']
        assert r['ok'] and v['model_step_observer'] and v['rank']==r['rank']
        row=v['recipes'][NAME]
        assert 'RUNNER_C37_SOURCE_UNVALIDATED' not in str(row['warnings'])
        assert row['supported'],row.get('reason')
    save('pre-audit',audit())
    base=infer('before')
    assert plain==base,'BIND_CHANGED_OUTPUT'
    owner='blue-v1-norm'
    ctl('enable',name=NAME,owner=owner)
    try:
        fault=infer('fault')
        status=ctl('status')
    finally:
        clean=ctl('clean',name=NAME,owner=owner)
    save('after-audit',audit())
    restored=infer('restored')
    save('comparison',dict(before_bind=plain,base=base,active=fault,restored=restored,qualification_granted=False))
    assert restored==base and fault!=base
    assert sorted(r['rank'] for r in clean['ranks'] if r['ok'] and r['value']['restored'])==[0,1]
    assert sorted(r['rank'] for r in status['ranks'] if r['ok'] and not r['value']['failure'] and r['value']['frame_count']>=4)==[0,1]

def prepare(key,attempt,start):
    from prepare import D,ROOT,upload
    from image_stage import identity
    assert key in ('v1a','v1b') and attempt in ('r1','r2')
    pinned=identity(key)
    name=f'dcat-blue-{key}-qwen25-1212-{attempt}'
    port=str({'v1a':19657,'v1b':19659}[key]+int(attempt[1])-1)
    parent=ROOT/'.codex-tmp/weekend-1212'
    orig=parent/'dcat-blue-qwen2-026-1212-t1-native'
    candidate=ROOT/'.codex-tmp/contracts-candidates/p3-core-idle-g-20261212'
    assert hashlib.sha256((candidate/'source-manifest.json').read_bytes()).hexdigest()=='4f481484321777262d033a7a27bf213b0e2b112c45fdb643ee6da62c2c21b787'
    assert [r['exit_code'] for r in json.loads((candidate/'daily-install-r3.json').read_bytes())]==[0,0]
    cmd=json.loads((orig/'launch.json').read_bytes())
    old=cmd[cmd.index('--name')+1]
    cmd=[v.replace(old,name).replace('p3-core-misdirect-effect-20261212',candidate.name) for v in cmd]
    for mount in list(cmd):
        if '/manual-mapped-runtime/' in mount or mount.endswith((':/native-hccl:ro',':/native:ro',':/helpers:ro')):
            i=cmd.index(mount);assert cmd[i-1]=='-v';del cmd[i-1:i+1]
    cmd[cmd.index('--port')+1]=port
    cmd[cmd.index('--entrypoint')+2]=pinned['config_id']
    assert '/home/chenjt/Qwen2.5-7B-Instruct:/model:ro' in cmd
    assert [cmd[i+1] for i,x in enumerate(cmd) if x=='--device' and cmd[i+1][-1].isdigit()]==['/dev/davinci2','/dev/davinci5']
    template=parent/'dcat-blue-idle-1212-extended-r2'
    shell=(template/'launch.sh').read_text()
    plan=dict(schema='dcat.inject-validation.v1',profiles=dict(text=dict(endpoint='completion',timeout_seconds=120,
        request=dict(model='acceptance',prompt='2 + 2 =',max_tokens=4,seed=42,temperature=0,logprobs=5,ignore_eos=True),
        recovery_check='bitwise')),recipes={NAME:'text'})
    cfg=json.dumps(plan,indent=2).encode()
    shell='\n'.join(line for line in shell.splitlines() if 'DCAT_B3_NATIVE_LIBRARY=' not in line)+'\n'
    shell=shell.replace('19654',port).replace('sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702',pinned['config_id'])
    shell=shell.replace(hashlib.sha256((template/'validation.json').read_bytes()).hexdigest(),hashlib.sha256(cfg).hexdigest())
    assert hashlib.sha256(cfg).hexdigest() in shell and pinned['config_id'] in shell and 'VLLM_USE_V2_MODEL_RUNNER=0' in shell
    runner=(D/'run_window.py').read_bytes().replace(b'def run():',b'def run():\n    from v1_representative import representative\n    return representative(call,save,audit)\ndef diagnostic():')
    compile(runner,'run_window.py','exec')
    files={'launch.sh':shell.encode(),'launch.json':json.dumps(cmd,indent=2).encode(),'validation.json':cfg,
           'p3_live_checks.py':(D.parent/'p3_live_checks.py').read_bytes(),'run_window.py':runner,
           'v1_representative.py':Path(__file__).read_bytes()}
    if start:
        from image_stage import P
        report=json.loads((P/('v1-install-'+key+'.json')).read_bytes())
        assert report['image']==pinned['config_id'] and report['c37']['admissible']
        status=json.loads((P/(pinned['image'].split(':')[-1]+'-'+pinned['arm64_manifest_digest'][7:19]+'-s12-r1.json')).read_bytes())
        assert status['status']=='PASSED' and status['image_id']==pinned['config_id']
        upload(name,files)
    else:print(name,port,pinned['config_id'])
if __name__=='__main__':prepare(sys.argv[1],sys.argv[2],sys.argv[3:]==['--start'])

