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


def review_positions(reply,bindings,kind,members=(0,1)):
    assert reply['exit_code']==0 and reply['code']=='P3_ROLE_VALIDATED','ROLE_NOT_PASSED'
    assert reply['recovery_proven'] is True and not reply['recovery_required'],'ROLE_NOT_RECOVERED'
    rows=reply['positions']
    actual=[(r['rank'],r['site']) for r in rows]
    expected=[(r['rank'],t['site']) for r in bindings['results'] for t in r['value']['targets']]
    assert members and len(set(members))==len(members),'ROLE_MEMBERS_INVALID'
    assert sorted(r['rank'] for r in bindings['results'])==sorted(members),'ROLE_BINDING_RANKS'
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
                assert sorted(v['rank'] for v in raw)==sorted(members) and all(v['ok'] for v in raw),'ROLE_KV_RANKS'
                status=next(v['value'] for v in raw if v['rank']==r['rank'])
                targets=[t for t in status['targets'] if t['name']==r['site']]
                assert len(targets)==1,'ROLE_KV_TARGET'
                target=targets[0]
                assert [target[k] for k in ('applied','consumed','failed')]==[r[k] for k in ('applied','consumed','failed')],'ROLE_KV_COUNTS'
                assert any(e.get('changed_elements',0)>0 for e in target.get('effect',[])),'ROLE_KV_EFFECT'
                all_proofs=status['kv_restore_proofs'];proofs=[p for p in all_proofs if p['site']==r['site']]
                assert status['kv_proof_records_dropped']==0 and status['kv_proof_records_total']==len(all_proofs),'ROLE_KV_PROOF_COVERAGE'
                records=reply['inject'].get('verification',{}).get('ranks',[])
                if records:
                    from review_kv_frames import check
                    check(records,status,r,proofs,members)
                else:
                    assert len(status['requests'])==1 and len(proofs)==r['applied'],'ROLE_KV_WRITE_COVERAGE'
                assert set(status['requests'])=={p['request_id'] for p in proofs},'ROLE_KV_WRITE_COVERAGE'
                for p in proofs:
                    assert p['generation'] and p['consumer_reads']>0 and p['bytes']>0,'ROLE_KV_READER'
                    assert p['boundary']=='ACTUAL_ENGINE_BEFORE_FREE' and len(p['before_sha256'])==64 and p['before_sha256']==p['restored_sha256'],'ROLE_KV_RESTORE'
                for rid in status['requests']:
                    assert len({p['generation'] for p in proofs if p['request_id']==rid})==1,'ROLE_KV_GENERATION'
            elif kind!='weight':assert r['applied']==r['consumed'],'ROLE_CONSUMPTION_COUNT'
    return len(actual)


def output_effect(reply):
    verification=reply.get('inject',{}).get('verification',{})
    baseline=verification.get('baseline',{}).get('output',{}).get('choices',[])
    fault=verification.get('fault',{}).get('output',{}).get('choices',[])
    if not baseline or not fault:return dict(status='NO_COMPARABLE_OUTPUT',nonfinite=verification.get('fault',{}).get('nonfinite'),task_correctness='NOT_SCORED')
    assert len({c['index'] for c in baseline})==len(baseline) and len({c['index'] for c in fault})==len(fault),'EFFECT_DUPLICATE_CHOICE'
    baseline={c['index']:c for c in baseline};fault={c['index']:c for c in fault}
    assert set(baseline)==set(fault),'EFFECT_CHOICE_COVERAGE'
    comparisons=[dict(index=i,baseline=baseline[i],fault=fault[i],
        answer_changed=(baseline[i].get('text'),baseline[i].get('message'))!=(fault[i].get('text'),fault[i].get('message'))) for i in sorted(baseline)]
    changed=sum(c['answer_changed'] for c in comparisons)
    return dict(status='OUTPUT_OBSERVED',comparisons=comparisons,
        changed_answers=changed,
        answer_assessment='ANSWER_CHANGED_CORRECTNESS_UNSCORED' if changed else 'NO_ANSWER_DEGRADATION_OBSERVED_IN_THIS_SAMPLE',
        nonfinite=verification.get('fault',{}).get('nonfinite'),
        task_correctness='NOT_SCORED; output change alone does not prove degradation',
        delta_nll=None,delta_nll_reason='No fixed-prefix score measurement in this role cohort; hashes are not NLL')


def role_receipt(folder,entry):
    files=[]
    for path in folder.glob('*.json'):
        if entry.get('internal_name') and path.stem!=entry['internal_name']:continue
        if path.stem.endswith(('-audit','-cache')):continue
        value=read(path)
        if not isinstance(value,dict):continue
        matches=value.get('role')==entry['role']
        # Pre-arm applicability rejection has no bound role. Accept only the
        # exact named receipt, matching the sealed summary's refusal code.
        refused=(entry.get('internal_name')==path.stem and value.get('role') is None
            and value.get('exit_code')==entry.get('exit_code')==4
            and value.get('state_unchanged') is True
            and value.get('code')==entry.get('code') and bool(value.get('code')))
        if matches or refused:files.append((path,value))
    assert len(files)==1,'ROLE_RECEIPT_AMBIGUOUS'
    return files[0]


def review_state_reset(clean,members):
    receipt=clean.get('state_recovery',{})
    assert receipt.get('mode')=='STATE_RESET' and receipt.get('prefix_cache_reset') is True,'ROLE_STATE_RECOVERY_MISSING'
    rows=receipt.get('workers',[])
    assert sorted(r['rank'] for r in rows)==sorted(members),'ROLE_STATE_WORKER_COVERAGE'
    for row in rows:
        value=row.get('value',{});evidence=value.get('evidence',{})
        assert row.get('ok') is True and value.get('request_state_resolved') is True,'ROLE_STATE_RESET_FAILED'
        assert evidence.get('all_views_zero_verified') is True and evidence.get('old_snapshot_written') is False,'ROLE_STATE_RESET_EVIDENCE'
        assert evidence.get('layers') and evidence.get('sources'),'ROLE_STATE_RESET_COVERAGE'


def review_cleanup(root,internal,reply,members,bootstrap_path,kind):
    from p3_live_checks import audit_members,physical_recovery
    inject=reply['inject'];clean=reply['cleanup']
    assert inject['exit_code']==clean['exit_code']==0 and clean['health_check']['passed'],'ROLE_CLEAN_FAILED'
    proof=clean['verification']
    envelope=proof.get('calibration')
    if envelope is not None:
        from dcatpfi_tools.b3_window_recovery import calibrate,assess
        from dcatpfi_tools.b3_window_validation import identity
        from dcatpfi_tools.b3_validation_requests import ValidationRequests
        plan=ValidationRequests(root/'validation.json',sha(root/'validation.json'),None).plan(internal)
        control=types.SimpleNamespace(members=members,catalogue=read(bootstrap_path)['ranks'])
        expected_identity=identity(plan,control)
        rebuilt=calibrate(envelope['warmup'],envelope['baselines'],expected_identity,members)
        assert rebuilt==envelope and envelope==inject['verification']['calibration'],'ROLE_CALIBRATION_REPLAY'
        assert proof['baseline']==envelope['baselines'][0],'ROLE_BASELINE_REFERENCE'
        output_check=assess(proof['restored'],envelope,expected_identity,members,phase='restored')
        assert output_check==clean['health_check'] and output_check['passed'],'ROLE_OUTPUT_CHECK_FAILED'
        if envelope.get('criteria_version')=='PLAN-v1.1':
            review_state_reset(clean,members)

    else:
        assert clean['health_check']['bitwise_proven'],'ROLE_BITWISE_UNPROVEN'
        assert proof['baseline']['output_sha256']==proof['restored']['output_sha256'],'ROLE_OUTPUT_HASH_NOT_RESTORED'
        assert daily.flatten(proof['baseline']['output'])==daily.flatten(proof['restored']['output']),'ROLE_LOGITS_NOT_RESTORED'
    if read(root/'state.json').get('prefix_caching',False):
        launch=read(root/'launch.json')
        assert '--enable-prefix-caching' in launch and '--no-enable-prefix-caching' not in launch,'ROLE_PREFIX_LAUNCH_MISMATCH'
        review_state_reset(clean,members)
    audit_members(proof['audit']['ranks'],members)
    physical=physical_recovery(reply,kind,members)
    return physical


def roles(root,summary=None):
    from fault_injection.b3.recipes import recipe
    from p3_live_checks import physical_recovery,actual_members,audit_members
    results=[]
    if summary is None:summary=read(root/'p3-role-trials/summary.json')
    if summary.get('coverage_kind')=='NAMED_VARIANTS_ISOLATED_SITES':
        from review_p3_isolated import review
        return review(root,summary)
    for entry in summary['results']:
        folder=root/'p3-role-trials'
        path,reply=role_receipt(folder,entry);internal=path.stem
        definition,_=recipe(internal)
        assert definition['scope']==entry['role'],'ROLE_SCOPE'
        group_path=folder/(internal+'-workers.json')
        if not group_path.exists():group_path=root/'actual-workers.json'
        # Archived TP2 windows predate group receipts; their sealed bootstrap
        # supplies the member list, never a guess from a partial audit reply.
        bootstrap_path=folder/(internal+'-bootstrap.json')
        if not bootstrap_path.exists():bootstrap_path=root/'bootstrap.json'
        members=actual_members(read(group_path)) if group_path.exists() else tuple(sorted(r['rank'] for r in read(bootstrap_path)['ranks']))
        audit_members(read(folder/(internal+'-audit.json')),members)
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
            results.append(dict(role=entry['role'],public_name=entry.get('public_name'),internal_name=internal,output_effect=output_effect(reply),status='IN_PROCESS_RECOVERY_FAILED_SERVICE_REBUILT',
                recovery_mode='SERVICE_REBUILD',receipt_sha256=sha(path),recovery_receipt_sha256=sha(folder/entry['recovery_receipt']),
                injection_verification=entry.get('injection_verification')))
            continue
        if reply['exit_code']!=0:
            assert not reply.get('recovery_required'),'ROLE_REFUSAL_UNRECOVERED'
            recovered=reply.get('cleanup',{}).get('exit_code')==0
            physical=review_cleanup(root,internal,reply,members,bootstrap_path,definition['kind']) if recovered else None
            results.append(dict(role=entry['role'],public_name=entry.get('public_name'),internal_name=internal,output_effect=output_effect(reply),status='REFUSED',code=reply.get('code'),receipt_sha256=sha(path),
                recovery_independently_proven=recovered,physical=physical,
                recovery_method=reply.get('cleanup',{}).get('health_check',{}).get('method'),
                unchanged_before_arm=reply.get('state_unchanged') is True,
                rank_rejections=[dict(rank=r['rank'],code=r.get('code')) for r in reply.get('ranks',[]) if not r.get('ok')]))
            continue
        binding_path=folder/(internal+'-bindings.json')
        if not binding_path.exists():binding_path=root/'p3-bindings'/(internal+'.json')
        count=review_positions(reply,read(binding_path),definition['kind'],members)
        cached=read(folder/(internal+'-cache.json'))
        assert cached.get('cache_hit') is True and cached['identity_sha256']==reply['identity_sha256'],'ROLE_CACHE_IDENTITY'
        assert cached['positions']==reply['positions'],'ROLE_CACHE_CHANGED'
        clean=reply['cleanup']
        physical=review_cleanup(root,internal,reply,members,bootstrap_path,definition['kind'])
        results.append(dict(role=entry['role'],public_name=entry.get('public_name'),internal_name=internal,output_effect=output_effect(reply),status='PASSED',positions=count,physical=physical,recovery_method=clean['health_check']['method'],receipt_sha256=sha(path)))
    return dict(results=results,coverage_kind=summary.get('coverage_kind','ROLE_REPRESENTATIVES'),remaining_roles=summary['remaining_roles'],qualification_granted=False)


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
    context_files=('installed-identity.json','launch.json','validation.json','controller-identity.json',
                   'actual-workers.json','output-calibration.json')
    interrupted=state['status']=='FAILED'
    partial=None;unfinished=[]
    if interrupted:
        from fault_injection.b3.entry_contract_catalog import REGISTRY
        from fault_injection.b3.recipes import recipe
        partial=dict(results=[],remaining_roles={},coverage_kind='INTERRUPTED_ROLE_WINDOW')
        for internal,entry in REGISTRY['recipes'].items():
            path=root/'p3-role-trials'/(internal+'.json')
            if not path.exists():continue
            reply=read(path);role=recipe(internal)[0]['scope']
            prearm=(reply.get('exit_code')==4 and reply.get('state_unchanged') is True
                    and not reply.get('recovery_required')
                    and (root/'p3-role-trials'/(internal+'-audit.json')).exists())
            if reply.get('exit_code')==0 or prearm:
                partial['results'].append(dict(role=role,internal_name=internal,public_name=entry['public_name'],
                    exit_code=reply.get('exit_code'),code=reply.get('code')))
            else:unfinished.append(dict(internal_name=internal,public_name=entry['public_name'],
                exit_code=reply.get('exit_code'),code=reply.get('code'),
                recovery_required=reply.get('recovery_required'),receipt_sha256=sha(path),status='NOT_PASSED'))
    result=dict(window=a.window,source_manifest_sha256=daily.MANIFEST,candidate=revision,
        context=dict(profile=state['profile'],model=state.get('model','Qwen3.8 original artifact; profile qwen4 selects the image, not the model'),
            criteria=state.get('output_recovery_policy','historical candidate criteria preserved'),
            files={name:dict(sha256=sha(root/name),archive_path=name) for name in context_files if (root/name).exists()},
            request_set='installed validation.json per recipe; not interchangeable with historical daily 16-request cycles'),
        roles=roles(root,partial),qualification_granted=False)
    if interrupted:
        result.update(status='INTERRUPTED_PARTIAL_EVIDENCE',first_error=state.get('first_error'),
            role_executed_count=len(result['roles']['results'])+len(unfinished),
            role_passed_count=sum(r['status']=='PASSED' for r in result['roles']['results']),not_passed=unfinished,
            final_service_recovery_proven=False,remaining_execution_required=True)
    elif not state.get('role_only'):result['daily']=daily.review(root,allow_interrupted=True)
    else:
        assert state['status'] in ('PASSED','COMPLETED_WITH_ROLE_FAILURES','WINDOW_BUDGET_CHECKPOINT') and not state['fault_active'] and not state.get('recovery_required')
        from p3_live_checks import actual_members,audit_members
        group_path=root/'actual-workers.json'
        members=actual_members(read(group_path)) if group_path.exists() else tuple(sorted(r['rank'] for r in read(root/'bootstrap.json')['ranks']))
        audit_members(read(root/'audit-final.json'),members)
        result['teardown_failures']=[r for r in read(root/'restoration.json') if r['exit_code']!=0]
        result['role_executed_count']=len(result['roles']['results'])
        result['role_passed_count']=sum(r['status']=='PASSED' for r in result['roles']['results'])
        result['status']=('CHECKPOINT_PENDING_REMAINDER' if state['status']=='WINDOW_BUDGET_CHECKPOINT' else
            'PASSED' if result['role_passed_count']==result['role_executed_count'] and not result['teardown_failures'] else 'COMPLETED_WITH_ROLE_FAILURES')
    if state.get('prefix_caching') and not interrupted:
        from review_prefix_cache import check
        result['prefix_business']=check(root,members)
    (folder/'independent-review.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(window=a.window,role_results=[(r['role'],r['status']) for r in result['roles']['results']],
        daily_passed=result.get('daily',{}).get('passed'),daily_failed=result.get('daily',{}).get('failed'))))


if __name__=='__main__':main()
