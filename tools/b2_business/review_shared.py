"""Independently recheck installed shared-profile originals and SHA inventory."""
import argparse,hashlib,json
from pathlib import Path
from shared_window_test import projection


def review(root,output):
    root=Path(root);load=lambda p:json.loads(p.read_bytes())
    window=load(root/'summary.json');job=window['job']
    assert window['status']=='PASSED_AWAIT_INDEPENDENT_REVIEW' and window['isolation_removed'] is True
    checked=[]
    for item in job['demos']:
        directory=root/('row-'+str(item['row'])+'-'+item['mechanism'].replace('.','_'))
        run=load(directory/'run.json');sums=load(directory/'SHA256.json')
        for name,sha in sums.items():assert hashlib.sha256((directory/name).read_bytes()).hexdigest()==sha,name
        assert run['status']=='PASSED_AWAIT_REVIEW' and not run['active_at_end']
        ids=load(directory/'installed.json');assert sorted(r['rank'] for r in ids)==[0,1]
        assert all(r['implementation_runtime_sha256']==job['runtime_sha256'] and not r['registration_installed'] for r in ids)
        batch=run['profile']=='text_1024_batch8_tokens4'
        tokens=16 if run['profile']=='text_1024_tokens16' else 4
        phases={}
        for phase in ['baseline','repeat1','fault','off','health']+(['repeat2'] if batch else []):
            rows=sorted(load(directory/(phase+'-end.json')),key=lambda r:r['rank'])
            assert [r['rank'] for r in rows]==[0,1]
            for row in rows:
                assert row['status']=='MEASUREMENT_PHASE_COMPLETE' and row['phase']['phase']==phase
                p=row['phase'];assert len(p['logits'])==len(p['samples'])==tokens*(8 if batch else 1)
                assert all(r.get('request_id') for r in p['logits'])
            joined=[{(r['logical_request'],r['position']):r['request_id'] for r in row['phase']['logits']} for row in rows]
            assert joined[0]==joined[1],('RANK_REQUEST_JOIN_MISMATCH',phase)
            phases[phase]=rows
        base=[projection(r['phase'],batch) for r in phases['baseline']]
        for phase in ['repeat1','off','health']+(['repeat2'] if batch else []):
            assert [projection(r['phase'],batch) for r in phases[phase]]==base,phase
        assert [projection(r['phase'],batch) for r in phases['fault']]!=base
        for rank in (0,1):
            requests={phase:{r['request_id'] for r in rows[rank]['phase']['logits']} for phase,rows in phases.items()}
            assert not requests['fault']&requests['off'] and not requests['off']&requests['health']
            if batch:assert any(len(call['requests'])>1 for call in phases['fault'][rank]['phase']['hidden_calls']),'REAL_BATCH_FRAME_REQUIRED'
        if item['mechanism']=='18.api_half':
            concurrent=load(directory/'concurrent-http.json')
            assert len(concurrent)==2 and len({r['response']['id'] for r in concurrent})==2
            assert max(r['started'] for r in concurrent)<min(r['ended'] for r in concurrent)
        commands=run['commands'];negative=[r for r in commands if r['exit_code']==4]
        assert len(negative)==1 and negative[0]['label'].endswith('-inject')
        for row in commands:
            assert row['exit_code']==0 or row is negative[0]
            if row['label'].endswith(('-inject','-clean')):
                trace=load(directory/(row['label']+'-no-auto.json'))
                assert trace['status']=='PASSED' and len(trace['after'])==6
                assert all(x['counters']==trace['before']['counters'] for x in trace['after'])
            if row['label'].endswith('-query'):
                view=load(directory/(row['label']+'.json'))['result']
                assert sorted(r['rank'] for r in view['ranks'])==[0,1]
                for r in view['ranks']:
                    c=r['counters'];assert r['state']=='KNOWN' and c['applied']>0 and c['consumed']>0 and c['failed']==0
            if row['label'].endswith('-clean'):
                recovery=load(directory/(row['label']+'.json'))['recovery']['recovery']
                assert recovery['bytes_restored'] and recovery['resources_zero'] and recovery['restored']
                assert recovery['canary_exact'] is None and recovery['measurement_required_for_registration'] is True
        for label in ('negative-audit','final-audit'):
            audit=load(directory/(label+'.json'));assert sorted(r['rank'] for r in audit)==[0,1]
            assert all(all(r[k]==0 for k in ('leases','owners','bindings','wrappers')) for r in audit)
        closed=load(directory/'measurement-close.json')
        assert all(r['retained_tensor_bytes']==0 and r['cleanup_complete'] for r in closed)
        checked.append(dict(mechanism=item['mechanism'],profile=run['profile'],status='PASSED',originals=sums))
    result=dict(status='PASSED_SHARED_PATHS',source_commit=job['source_commit'],implementation_sha256=job['implementation_sha256'],
        runtime_sha256=job['runtime_sha256'],items=checked,qualification_granted=False,isolation_removed=True)
    Path(output).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(status=result['status'],items=[r['mechanism'] for r in checked])))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--output',required=True)
    review(**vars(p.parse_args()))
