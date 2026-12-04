"""Recheck closed-window row14 originals; no PASS-summary substitution."""
import argparse,hashlib,json,tarfile
from pathlib import Path

def review(root,output):
    root=Path(root);load=lambda p:json.loads(p.read_bytes())
    window=load(root/'summary.json')
    assert window['status']=='PASSED_AWAIT_INDEPENDENT_REVIEW' and window['isolation_removed'] is True
    row=next(root.glob('row-14-*'));run=load(row/'run.json');sums=load(row/'SHA256.json')
    for name,sha in sums.items():assert hashlib.sha256((row/name).read_bytes()).hexdigest()==sha,name
    assert run['status']=='PASSED_AWAIT_REVIEW' and not run['active_at_end']
    ids=load(row/'installed.json')
    assert sorted(r['rank'] for r in ids)==[0,1]
    assert all(r['implementation_runtime_sha256']==window['job']['runtime_sha256'] and not r['registration_installed'] for r in ids)
    forced=sorted(load(row/'forced-proof.json'),key=lambda r:r['rank'])
    assert forced[1]['fired'] and forced[1]['real_consumer_completed'] and not forced[0]['fired']
    assert all(r['selected']==(r['rank']==1) for r in forced)
    def hashes(name):
        rows=sorted(load(row/(name+'-trace.json')),key=lambda r:r['rank'])
        assert [r['rank'] for r in rows]==[0,1]
        result=[]
        for r in rows:
            assert all(len(r[k])==4 and all(step and all(x['finite'] is True for x in step) for step in r[k]) for k in ('hidden','logits'))
            result.append({k:r[k] for k in ('rank','hidden','logits')})
        return result
    baseline=hashes('baseline')
    for name in ('repeat','forced-off','forced-health',*[f'cycle{i}-{p}' for i in range(3) for p in ('off','health')]):
        assert hashes(name)==baseline,('RESTORATION_NOT_EXACT',name)
    for i in range(3):assert hashes(f'cycle{i}-fault0')!=baseline,('NO_EFFECT',i)
    commands=run['commands'];assert len([r for r in commands if r['label'].endswith('-inject')])==5
    negative=commands[0];assert negative['label'].endswith('-inject') and negative['returncode']==4
    assert all(r['returncode']==0 for r in commands[1:])
    for cmd in commands:
        if cmd['label'].endswith(('-inject','-clean')):
            trace=load(row/(cmd['label']+'-no-auto.json'))
            assert trace['status']=='PASSED' and len(trace['after'])==6
            assert all(x['counters']==trace['before']['counters'] for x in trace['after'])
    def objects(value):
        if isinstance(value,dict):
            yield value
            for v in value.values():yield from objects(v)
        elif isinstance(value,list):
            for v in value:yield from objects(v)
    queries=[load(row/(r['label']+'.json')) for r in commands if r['label'].endswith('-query')]
    proof_archive=row/'forced-settlement.tar.gz'
    archive_ref=load(row/'forced-settlement-archive.json')
    assert hashlib.sha256(proof_archive.read_bytes()).hexdigest()==archive_ref['sha256']
    proofs=[]
    with tarfile.open(proof_archive) as tf:
        for rank in (0,1):
            names=sorted(m.name for m in tf.getmembers() if m.name.startswith(f'rank-{rank}/') and m.name.endswith('.jsonl.part'))
            raw=b''.join(tf.extractfile(name).read() for name in names)
            for line in raw.splitlines():
                value=json.loads(line)
                if 'host_failure_settlement' in value:proofs.append(value['host_failure_settlement'])
    assert len(proofs)==2
    for p in proofs:
        assert p['item_status']=='FAILED' and p['recovery_required']is False
        assert p['affected_request_ids']==[load(row/'forced-request-http.json')['id']]
        assert sorted(r['rank'] for r in p['ranks'])==[0,1]
        for r in p['ranks']:
            assert r['classification']=='B' and not r['recovery_required']
            evidence=r['recovery']['proofs'];assert sorted(x['rank'] for x in evidence)==[0,1]
            assert all(all(x.get(k)is True for k in ('drained','bytes_restored','resources_zero')) and x['canary_exact']is None for x in evidence)
    assert load(row/'business-route.json')[run['mechanism']]['transport']=='HOST_UNIX_PROXY'
    assert len(list(row.glob('cycle0-fault*-http.json')))==31
    counts=[o['injected_requests'] for q in queries for o in objects(q) if type(o.get('injected_requests'))is int]
    assert 31 in counts,('CONTINUOUS_REQUEST_COUNT_UNPROVEN',counts)
    for name in ('negative-audit','forced-audit','cycle0-audit','cycle1-audit','cycle2-audit','final-audit'):
        audit=load(row/(name+'.json'));assert sorted(r['rank'] for r in audit)==[0,1]
        assert all(all(r.get(k)==0 for k in ('leases','owners','bindings','wrappers')) for r in audit),name
    result=dict(status='PASSED',source_commit=window['job']['source_commit'],implementation_sha256=window['job']['implementation_sha256'],
        runtime_sha256=window['job']['runtime_sha256'],forced_failure='HOST_INGRESS_RANK1_REAL_CONSUMER_B_BOTH_RANKS',
        continuous_requests=31,normal_cycles=3,missing_permit_exit=4,full_hidden_logits_restored=True,
        qualification_granted=False,isolated_cards_released=True,originals=sums)
    Path(output).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='originals'}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--output',required=True)
    review(**vars(p.parse_args()))
