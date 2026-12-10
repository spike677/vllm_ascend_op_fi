"""Rebuild P3 role and daily conclusions from closed, hashed window originals."""
import argparse
import hashlib
import json
import sys
import types
from pathlib import Path
import review_daily_window as daily

ROOT=Path(__file__).resolve().parents[1]
read=daily.read
sha=daily.sha


def review_positions(reply,bindings,kind):
    assert reply['exit_code']==0 and reply['code']=='P3_ROLE_VALIDATED','ROLE_NOT_PASSED'
    assert reply['recovery_proven'] is True and not reply['recovery_required'],'ROLE_NOT_RECOVERED'
    rows=reply['positions']
    actual=[(r['rank'],r['site']) for r in rows]
    expected=[(r['rank'],t['site']) for r in bindings['results'] for t in r['value']['targets']]
    assert sorted(r['rank'] for r in bindings['results'])==[0,1],'ROLE_BINDING_RANKS'
    assert all(r['ok'] for r in bindings['results']),'ROLE_BINDING_RPC'
    assert actual and len(actual)==len(set(actual)) and sorted(actual)==sorted(expected),'ROLE_TARGET_COVERAGE'
    for r in rows:
        assert r['binding_progress']=='validated' and r['reason'] is None and r['recovery_proven'],'ROLE_POSITION'
        assert type(r['failed']) is int and r['failed']==0,'ROLE_FAILURE'
        assert r['consumed']>0,'ROLE_NO_READER'
        if r['guarded_nonowner']:
            assert kind=='weight' and r['applied']==0,'ROLE_INVALID_NONOWNER'
        else:
            assert r['applied']>0 and r['value_changed'],'ROLE_NO_CHANGE'
            if kind=='kv':
                raw=reply['inject']['ranks']
                assert sorted(v['rank'] for v in raw)==[0,1] and all(v['ok'] for v in raw),'ROLE_KV_RANKS'
                status=next(v['value'] for v in raw if v['rank']==r['rank'])
                targets=[t for t in status['targets'] if t['name']==r['site']]
                assert len(targets)==1,'ROLE_KV_TARGET'
                target=targets[0]
                assert [target[k] for k in ('applied','consumed','failed')]==[r[k] for k in ('applied','consumed','failed')],'ROLE_KV_COUNTS'
                assert any(e.get('changed_elements',0)>0 for e in target.get('effect',[])),'ROLE_KV_EFFECT'
                all_proofs=status['kv_restore_proofs'];proofs=[p for p in all_proofs if p['site']==r['site']]
                assert status['kv_proof_records_dropped']==0 and status['kv_proof_records_total']==len(all_proofs),'ROLE_KV_PROOF_COVERAGE'
                assert len(proofs)==r['applied'] and set(status['requests'])=={p['request_id'] for p in proofs},'ROLE_KV_WRITE_COVERAGE'
                for p in proofs:
                    assert p['generation'] and p['consumer_reads']>0 and p['bytes']>0,'ROLE_KV_READER'
                    assert p['boundary']=='ACTUAL_ENGINE_BEFORE_FREE' and len(p['before_sha256'])==64 and p['before_sha256']==p['restored_sha256'],'ROLE_KV_RESTORE'
                for rid in status['requests']:
                    assert len({p['generation'] for p in proofs if p['request_id']==rid})==1,'ROLE_KV_GENERATION'
            elif kind!='weight':assert r['applied']==r['consumed'],'ROLE_CONSUMPTION_COUNT'
    return len(actual)


def roles(root):
    from fault_injection.b3.recipes import recipe
    from p3_live_checks import physical_recovery
    results=[]
    summary=read(root/'p3-role-trials/summary.json')
    for entry in summary['results']:
        folder=root/'p3-role-trials'
        files=[]
        for path in folder.glob('*.json'):
            if path.stem.endswith(('-audit','-cache')):continue
            value=read(path)
            if isinstance(value,dict) and value.get('role')==entry['role']:files.append((path,value))
        assert len(files)==1,'ROLE_RECEIPT_AMBIGUOUS'
        path,reply=files[0];internal=path.stem
        definition,_=recipe(internal)
        assert definition['scope']==entry['role'],'ROLE_SCOPE'
        daily.audit(read(folder/(internal+'-audit.json')))
        if entry.get('recovery_mode')=='SERVICE_REBUILD':
            recovery=read(folder/entry['recovery_receipt'])
            assert recovery['recovered'] and recovery['recovery_mode']=='SERVICE_REBUILD','REBUILD_NOT_PROVEN'
            assert all(recovery['boot_ids'][k]!=v for k,v in recovery['previous_boot_ids'].items()),'REBUILD_WORKERS_REUSED'
            events=recovery['events']
            assert sum(e['action']=='rebuild_instance' for e in events)==1,'REBUILD_BUDGET'
            check=next(e['receipt'] for e in events if e['action']=='function_check')
            from dcatpfi_tools.b3_recovery_ladder import complete
            members=tuple(sorted(int(r) for r in recovery['boot_ids']))
            assert complete(check,members),'REBUILD_GROUP_OR_FUNCTION_CHECK'
            recovery_dir=folder/(internal+'-recovery')
            assert read(recovery_dir/'installed-before.json')==read(recovery_dir/'installed-after.json'),'REBUILD_ARTIFACT_CHANGED'
            from dcatpfi_tools.b3_window_recovery import assess
            envelope=reply['inject']['verification']['calibration']
            checked_output=assess(read(recovery_dir/'fresh.json')['result'],envelope,envelope['identity'],members,phase='restored')
            assert checked_output==check['output_check'] and checked_output['passed'],'REBUILD_OUTPUT_CHECK'
            results.append(dict(role=entry['role'],status='IN_PROCESS_RECOVERY_FAILED_SERVICE_REBUILT',
                recovery_mode='SERVICE_REBUILD',receipt_sha256=sha(path),recovery_receipt_sha256=sha(folder/entry['recovery_receipt']),
                injection_verification=entry.get('injection_verification')))
            continue
        if reply['exit_code']!=0:
            assert not reply.get('recovery_required'),'ROLE_REFUSAL_UNRECOVERED'
            results.append(dict(role=entry['role'],status='REFUSED',code=reply.get('code'),receipt_sha256=sha(path)))
            continue
        count=review_positions(reply,read(root/'p3-bindings'/(internal+'.json')),definition['kind'])
        cached=read(folder/(internal+'-cache.json'))
        assert cached.get('cache_hit') is True and cached['identity_sha256']==reply['identity_sha256'],'ROLE_CACHE_IDENTITY'
        assert cached['positions']==reply['positions'],'ROLE_CACHE_CHANGED'
        inject=reply['inject'];clean=reply['cleanup']
        assert inject['exit_code']==clean['exit_code']==0 and clean['health_check']['passed'],'ROLE_CLEAN_FAILED'
        proof=clean['verification']
        envelope=proof.get('calibration')
        if envelope is not None:
            from dcatpfi_tools.b3_window_recovery import calibrate,assess
            from dcatpfi_tools.b3_window_validation import identity
            from dcatpfi_tools.b3_validation_requests import ValidationRequests
            plan=ValidationRequests(root/'validation.json',sha(root/'validation.json'),None).plan(internal)
            control=types.SimpleNamespace(members=(0,1),catalogue=read(root/'bootstrap.json')['ranks'])
            expected_identity=identity(plan,control)
            rebuilt=calibrate(envelope['warmup'],envelope['baselines'],expected_identity,(0,1))
            assert rebuilt==envelope and envelope==inject['verification']['calibration'],'ROLE_CALIBRATION_REPLAY'
            assert proof['baseline']==envelope['baselines'][0],'ROLE_BASELINE_REFERENCE'
            output_check=assess(proof['restored'],envelope,expected_identity,(0,1),phase='restored')
            assert output_check==clean['health_check'] and output_check['passed'],'ROLE_OUTPUT_CHECK_FAILED'
            if envelope.get('criteria_version')=='PLAN-v1.1':
                state_receipt=clean.get('state_recovery',{})
                assert state_receipt.get('mode')=='STATE_RESET' and state_receipt.get('prefix_cache_reset') is True,'ROLE_STATE_RECOVERY_MISSING'
                workers=state_receipt.get('workers',[])
                assert sorted(r['rank'] for r in workers)==list(control.members),'ROLE_STATE_WORKER_COVERAGE'
                for r in workers:
                    v=r.get('value',{});ev=v.get('evidence',{})
                    assert r.get('ok') is True and v.get('request_state_resolved') is True,'ROLE_STATE_RESET_FAILED'
                    assert ev.get('all_views_zero_verified') is True and ev.get('old_snapshot_written') is False,'ROLE_STATE_RESET_EVIDENCE'
                    assert ev.get('layers') and ev.get('sources'),'ROLE_STATE_RESET_COVERAGE'

        else:
            assert clean['health_check']['bitwise_proven'],'ROLE_BITWISE_UNPROVEN'
            assert proof['baseline']['output_sha256']==proof['restored']['output_sha256'],'ROLE_OUTPUT_HASH_NOT_RESTORED'
            assert daily.flatten(proof['baseline']['output'])==daily.flatten(proof['restored']['output']),'ROLE_LOGITS_NOT_RESTORED'
        daily.audit(proof['audit']['ranks'])
        physical=physical_recovery(reply,definition['kind'])
        results.append(dict(role=entry['role'],status='PASSED',positions=count,physical=physical,recovery_method=clean['health_check']['method'],receipt_sha256=sha(path)))
    return dict(results=results,remaining_roles=summary['remaining_roles'],qualification_granted=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('window');a=p.parse_args()
    assert a.window.startswith('w') and a.window[1:].isdigit()
    folder=ROOT/'.codex-tmp/p3-live-20261210'/a.window;root=folder/'originals'/a.window
    state=read(root/'state.json');revision=state['candidate']
    assert revision.replace('-','').isalnum()
    candidate=ROOT/'.codex-tmp/contracts-candidates'/revision
    daily.MANIFEST=read(candidate/'prepare.json')['source_manifest_sha256']
    assert sha(candidate/'source-manifest.json')==daily.MANIFEST
    for name,h in read(candidate/'source-manifest.json').items():assert sha(candidate/'source'/name)==h,'SOURCE_DRIFT:'+name
    sys.path[:0]=[str(candidate/'source'),str(candidate/'source/experiments/v11_20261206')]
    # The candidate is an installed namespace fragment; a checkout __init__.py
    # otherwise wins over it even when source is first on sys.path.
    package=types.ModuleType('fault_injection')
    package.__path__=[str(candidate/'source/fault_injection')]
    assert not any(n.startswith('fault_injection.') for n in sys.modules),'CANDIDATE_IMPORT_ALREADY_LOADED'
    sys.modules['fault_injection']=package
    assert state['window_closed'] and state['isolation_removed']
    assert state['source_manifest_sha256']==daily.MANIFEST
    for name,h in read(root/'SHA256SUMS.json').items():
        path=root/name
        assert path.resolve().is_relative_to(root.resolve()) and sha(path)==h,'ORIGINAL_SHA:'+name
    result=dict(window=a.window,source_manifest_sha256=daily.MANIFEST,roles=roles(root),qualification_granted=False)
    if not state.get('role_only'):result['daily']=daily.review(root,allow_interrupted=True)
    else:
        assert state['status'] in ('PASSED','COMPLETED_WITH_ROLE_FAILURES') and not state['fault_active'] and not state.get('recovery_required')
        daily.audit(read(root/'audit-final.json'))
        result['teardown_failures']=[r for r in read(root/'restoration.json') if r['exit_code']!=0]
        result['role_executed_count']=len(result['roles']['results'])
        result['role_passed_count']=sum(r['status']=='PASSED' for r in result['roles']['results'])
        result['status']='PASSED' if result['role_passed_count']==result['role_executed_count'] and not result['teardown_failures'] else 'COMPLETED_WITH_ROLE_FAILURES'
    (folder/'independent-review.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(window=a.window,role_results=[(r['role'],r['status']) for r in result['roles']['results']],
        daily_passed=result.get('daily',{}).get('passed'),daily_failed=result.get('daily',{}).get('failed'))))


if __name__=='__main__':main()
