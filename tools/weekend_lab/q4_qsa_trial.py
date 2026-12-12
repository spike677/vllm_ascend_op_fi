"""Dedicated installed-candidate trials. Never import the experimental blue worker."""
import sys,json,hashlib,math
from pathlib import Path

MODES=('key','value','raw','compressed','router')
NAMES={m:'q4.qsa.'+m+'_zero' for m in MODES}
NAMES['router']='q4.row13.router_quant_noise'


def check(rows):
    assert len(rows)==2 and sorted(r['rank'] for r in rows)==[0,1]
    assert all(r['ok'] and r['value']['rank']==r['rank'] for r in rows)
    return [r['value'] for r in rows]


def verify(status,mode):
    requests=None
    for r in check(status['ranks']):
        assert not r['failure'] and r['recipe']['name']==NAMES[mode]
        assert r['request_count']==2 and len(set(r['requests']))==2 and r['frame_count']==8
        if requests is not None:assert requests==r['requests']
        requests=r['requests']
        t,=r['targets']
        assert [t[k] for k in ('applied','consumed','failed')]==[2,2,0]
        assert any(e['changed_elements']>0 for e in t['effect'])
        events=r['state_events']
        assert len(events)==2
        for event,req in zip(events,requests):
            assert event['request']==req and event['mode']==mode
            assert event['reader_frame']==event['frame']+int(mode=='raw')
            if mode=='router':
                assert event['rows']==2327 and event['written']['sha']!=event['before']['sha']
                assert event['ids']['shape']==event['weights']['shape']==[2327,8]
                assert event['reader']=='AscendFusedMoEMethod.apply' and event['output']['shape']==[2327,2048]
                assert event['before']['shape']==event['written']['shape']==[2327,256]
                assert event['ids']['dtype']=='torch.int32' and event['weights']['dtype']=='torch.float32'
                ids=event['first_topk']
                assert len(ids)==len(set(ids))==8 and all(0<=i<256 for i in ids)
                assert all(len(bytes.fromhex(event[k]['sha']))==32 for k in ('ids','weights','output','before','written'))
            else:
                assert event['selection']
            assert event['written']!=event['before'] and event['output']
            if mode=='raw':assert event['compression_sha'] and event['compression_slot']>0
            if mode in ('key','value'):assert event['before']==event['source']


def representative(call,save,audit):
    def ctl(label,action,**payload):
        result=call('/b3/control',dict(action=action,payload=payload),timeout=650)
        save(label,result)
        assert result['exit_code']==0,(label,result.get('code'))
        return result

    req=json.loads(Path('request.json').read_bytes())
    def infer(label):
        result=call('/v1/completions',req,600)
        save(label,result)
        choice,=result['choices']
        scores=choice['logprobs']['token_logprobs']
        assert len(scores)==4 and all(math.isfinite(v) for v in scores)
        return choice

    ctl('list','list')
    raw=call('/collective_rpc',dict(method='demoncat_b3',args=['bootstrap',{}],timeout=240))
    save('identity',raw)
    failures={}
    for r in check(raw['results']):
        for name in NAMES.values():
            row=r['recipes'][name]
            if not row['supported']:
                failures.setdefault(name,[]).append([r['rank'],row.get('reason')]); continue
            assert row['composition_gate']['eligible_for_role_trial']
    save('before-audit',audit())
    infer('warm')
    baseline=[infer('plain'+str(i)) for i in range(3)]
    stable=baseline[0]==baseline[1]==baseline[2]
    for m,name in NAMES.items():
        if name in failures:continue
        save('state',dict(phase=m))
        owner='blue-qsa-'+m
        on=call('/b3/control',dict(action='enable',payload=dict(name=name,owner=owner)),timeout=650)
        save(m+'-enable',on)
        if on['exit_code']:
            failures[name]=on.get('code')
            save('trial-failures',failures)
            assert on['exit_code']==4 and on.get('recovery_proven') and on.get('service_healthy')
            save(m+'-failure-audit',audit())
            infer(m+'-failure-health')
            continue
        try:
            fault=infer(m+'-fault')
            status=ctl(m+'-status','status')
        finally:
            clean=ctl(m+'-clean','clean',name=name,owner=owner)
        save(m+'-audit',audit())
        health=infer(m+'-health')
        save(m+'-comparison',dict(stable=stable,exact=health==baseline[0],
            response_changed=fault!=baseline[0],text_changed=fault['text']!=baseline[0]['text'],
            active_verification_changed=on['verification']['output_changed'],qualification_granted=False))
        assert not stable or health==baseline[0]
        assert clean['state_recovery'] and clean['health_check']['passed'] and clean['recovery_proven']
        verify(status,m)
        verify(dict(ranks=[dict(row,value=row['value']['final']) for row in clean['ranks']]),m)
    save('trial-failures',failures)
    assert not failures,failures


def prepare(rev,attempt,start):
    from prepare import D,ROOT,upload
    assert attempt in ('r1','r2')
    name=f'dcat-blue-q4-1212-product-qsa-{attempt}'
    port=str(19666+int(attempt[1]))
    orig=ROOT/'.codex-tmp/weekend-1212/dcat-blue-q4-1212-router'
    candidate=ROOT/f'.codex-tmp/contracts-candidates/p3-core-idle-{rev}-20261212'
    sha=hashlib.sha256((candidate/'source-manifest.json').read_bytes()).hexdigest()
    assert [r['exit_code'] for r in json.loads((candidate/'daily-install-r3.json').read_bytes())]==[0,0]
    cmd=json.loads((orig/'launch.json').read_bytes())
    cmd=[v.replace(orig.name,name).replace('p3-core-misdirect-effect-20261212',candidate.name) for v in cmd]
    cmd[cmd.index('--port')+1]=port
    cmd[cmd.index('--max-num-seqs')+1]='1'
    assert [cmd[i+1] for i,x in enumerate(cmd) if x=='--device' and cmd[i+1][-1].isdigit()]==['/dev/davinci2','/dev/davinci5']
    shell=(orig/'launch.sh').read_text().replace('19641',port)
    shell=shell.split('export PYTHONPATH=/evidence:')[0]
    shell+='export DCAT_QWEN4_STATE_TRIAL=single-request-v1\nexec python -P -m dcatpfi_tools.b3_serve "$@"\n'
    cfg=json.loads((orig/'validation.json').read_bytes())
    cfg['profiles']={'text':cfg['profiles']['text']}
    cfg['profiles']['text']['request']=json.loads((orig/'request.json').read_bytes())
    cfg['recipes']={v:'text' for v in NAMES.values()}
    buf=json.dumps(cfg,indent=2).encode()
    shell=shell.replace(hashlib.sha256((orig/'validation.json').read_bytes()).hexdigest(),hashlib.sha256(buf).hexdigest())
    assert hashlib.sha256(buf).hexdigest() in shell and 'blue_server' not in shell
    runner=(D/'run_window.py').read_bytes().replace(b'def run():',b'def run():\n    from q4_qsa_trial import representative\n    return representative(call,save,audit)\ndef diagnostic():')
    files={'launch.sh':shell.encode(),'launch.json':json.dumps(cmd,indent=2).encode(),'validation.json':buf,
           'p3_live_checks.py':(D.parent/'p3_live_checks.py').read_bytes(),'run_window.py':runner,
           'q4_qsa_trial.py':Path(__file__).read_bytes(),'request.json':(orig/'request.json').read_bytes(),
           'candidate.sha256':sha.encode()}
    if start:upload(name,files)
    else:print(name,port,sha)
if __name__=='__main__':prepare(sys.argv[1],sys.argv[2],sys.argv[3:]==['--start'])
