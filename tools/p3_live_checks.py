"""Host-only P3 live binding and bounded role trials for a sealed candidate."""
import json
import urllib.error
from pathlib import Path


def actual_members(rows):
    assert rows and all(r.get('ok') is True for r in rows),'P3_GROUP_RPC_REJECTED'
    members=tuple(rows[0]['value']['members'])
    assert members and len(set(members))==len(members),'P3_GROUP_MEMBERS_INVALID'
    assert sorted(r['rank'] for r in rows)==sorted(members),'P3_GROUP_MEMBER_MISSING'
    assert all(tuple(r['value']['members'])==members for r in rows),'P3_GROUP_MEMBERS_DIVERGED'
    return members


def audit_members(rows,members):
    assert members and len(set(members))==len(members),'P3_AUDIT_MEMBERS_INVALID'
    assert sorted(r['rank'] for r in rows)==sorted(members),'P3_AUDIT_MEMBER_MISSING'
    for row in rows:
        assert row.get('ok') is True,'P3_AUDIT_RPC'
        value=row['value'].get('audit',row['value'])
        assert value['owner'] is None and value['recovery_required'] is False,'P3_AUDIT_OWNER'
        for key in ('active_hooks','kv_leases','method_pins','snapshots','native_regions','hccl_state','hccl_buffer_bytes','pending'):
            assert type(value[key]) is int and value[key]==0,'P3_AUDIT_PENDING:'+key


def failure_snapshot(w,m,label):
    """Read-only diagnostics; never replace the first error or retry control."""
    if m is None:return
    for action in ('audit','status','evidence'):
        try:w.save(label+'-'+action+'.json',m.rpc(action,{}))
        except Exception as error:
            w.save(label+'-'+action+'-error.json',dict(error=type(error).__name__+':'+str(error)))


def role_request(w,m,internal,role,owner):
    label='p3-role-trials/'+internal
    try:
        return w.request('/b3/control',dict(action='trial_role',payload=dict(name=internal,role=role,owner=owner)),timeout=300)
    except urllib.error.HTTPError as error:
        raw=error.read()
        path=Path(w.ROOT)/(label+'-http-error.bin')
        path.write_bytes(raw)
        import hashlib
        w.save(label+'-http-error.json',dict(status=error.code,body_sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw)))
        failure_snapshot(w,m,label+'-after-error')
        raise
    except Exception:
        failure_snapshot(w,m,label+'-after-error')
        raise


def fixed_batch_warmup(w,m,q,root):
    """One prospectively fixed B8 warmup for the new-image validation profile."""
    from contract_foundation_window import zero
    state=Path(root)/'state.json'
    if not state.exists() or json.loads(state.read_bytes()).get('profile')!='qwen4':return
    body=json.loads((Path(root)/'validation.json').read_bytes())['profiles']['b8']['request']
    assert isinstance(body.get('prompt'),list) and len(body['prompt'])==8,'B8_WARMUP_FIXED_COHORT'
    label='p3-role-trials/b8-fixed-warmup'
    w.save(label+'-plan.json',dict(warmup_runs=1,adaptive_retries=False,
        reason='w13 cold first batch differed; w15 one fixed warmup plus three baselines and strict clean passed',
        recovery_check='bitwise',qualification_granted=False))
    zero(m.rpc('audit'))
    q.generate(Path(root)/'p3-role-trials','b8-fixed-warmup',body)
    audits=m.rpc('audit');w.save(label+'-audit.json',audits);zero(audits)


def physical_recovery(reply,kind,members=(0,1)):
    if kind not in ('weight','kv') or (reply.get('exit_code')!=0 and reply.get('cleanup',{}).get('exit_code')!=0):
        return dict(required=kind in ('weight','kv'),checked=False)
    ranks=reply['cleanup']['ranks']
    assert sorted(r['rank'] for r in ranks)==sorted(members),'P3_PHYSICAL_RECOVERY_RANKS'
    result=[]
    for row in ranks:
        value=row['value'];final=value['final']
        assert row['ok'] and value['restored'] is True,'P3_PHYSICAL_RECOVERY_FAILED'
        proofs=value['snapshots'] if kind=='weight' else final['kv_restore_proofs']
        wrote=any(t['applied']>0 for t in final['targets'])
        if wrote:assert proofs,'P3_PHYSICAL_PROOFS_MISSING'
        if kind=='kv':assert final.get('kv_proof_records_dropped')==0,'P3_PHYSICAL_PROOF_TRUNCATED'
        for proof in proofs:
            assert proof['bytes']>0 and len(proof['before_sha256'])==64 and proof['before_sha256']==proof['restored_sha256'],'P3_PHYSICAL_BYTES_DIFFER'
            if kind=='kv':assert proof['consumer_reads']>0 and proof['boundary']=='ACTUAL_ENGINE_BEFORE_FREE','P3_KV_LIFECYCLE_UNPROVEN'
        result.append(dict(rank=row['rank'],proofs=len(proofs),bytes=sum(p['bytes'] for p in proofs)))
    return dict(required=True,checked=True,ranks=result)


def compare_bindings(reference, observed):
    rows=[]
    for old in reference['qwen38']['rows']:
        for variant in old['variants']:
            internal=variant['internal_name']
            matches=[r for r in observed[internal]['results'] if r['rank']==old['rank']]
            assert len(matches)==1,'P3_BINDING_RANK_MISSING'
            row=matches[0]; value=row.get('value',{})
            targets=[t['site'] for t in value.get('targets',[])]
            previous=variant.get('original_targets',variant.get('targets',[]))
            rows.append(dict(rank=old['rank'],public_name=old['public_name'],internal_name=internal,
                expected=previous,actual=targets,targets_equal=targets==previous,
                rpc_ok=row.get('ok') is True,reason=row.get('error'),
                live_identity_sha256=value.get('identity_sha256'),
                comparison_scope='same-process object/function identities retained separately; addresses are not cross-process comparable'))
    return dict(rows=rows,public_names=len({r['public_name'] for r in rows}),
        exact_target_rows=sum(r['rpc_ok'] and r['targets_equal'] for r in rows),
        differing_rows=[r for r in rows if not r['rpc_ok'] or not r['targets_equal']],qualification_granted=False)


def run(w,m,q,registry,names,first,save,root,reference_path,*,per_variant=False,model='qwen38'):
    from fault_injection.b3.recipes import recipe
    from contract_foundation_window import zero
    (Path(root)/'p3-bindings').mkdir(parents=True,exist_ok=False)
    (Path(root)/'p3-role-trials').mkdir(parents=True,exist_ok=False)
    group_rows=m.rpc('group',{})
    members=actual_members(group_rows)
    w.save('actual-workers.json',group_rows)
    observed={}
    save('P3_BINDING_CHECK',phase='live_binding')
    for internal in registry:
        value=w.request('/collective_rpc',dict(method='demoncat_b3',args=['role_bindings',{'name':internal}],timeout=170),timeout=180)
        assert sorted(r['rank'] for r in value['results'])==sorted(members),'P3_BINDING_RANK_SET'
        observed[internal]=value
        w.save('p3-bindings/'+internal+'.json',value)
    reference=json.loads(Path(reference_path).read_bytes())
    comparison=(compare_bindings(reference,observed) if model=='qwen38' else
        dict(status='NOT_COMPARABLE_DIFFERENT_MODEL',model=model,reference_model='qwen38',
             public_names=len({v['public_name'] for v in registry.values()}),
             exact_target_rows=None,differing_rows=[],qualification_granted=False,
             reason='No cross-model target-name equality score; use frozen model predictions and live bindings.'))
    w.save('p3-live-target-comparison.json',comparison)
    representatives={};pending={}
    for internal,entry in registry.items():
        definition,_=recipe(internal);role=definition['scope']
        if entry['public_name'] in names:
            representatives.setdefault(internal if per_variant else role,(internal,entry['public_name']))
        else:pending.setdefault(role,[]).append(entry['public_name'])
    config=json.loads((Path(root)/'validation.json').read_bytes())
    calibrated=all(p.get('recovery_check')=='engineering_observed_clean' for p in config['profiles'].values())
    if not calibrated and 'quant.batch_scale_crowding' in names:fixed_batch_warmup(w,m,q,root)
    baseline=None if calibrated else q.generate(root/'p3-role-trials','baseline',first)
    results=[]
    for _,(internal,public) in representatives.items():
        definition,_=recipe(internal);role=definition['scope']
        save('P3_ROLE_TRIAL',phase='role_trial',item=public)
        # A prior case may have rebuilt the complete instance. Bind this case
        # to the current boot, preserving the initial census separately.
        current_bootstrap=w.request('/b3/control',dict(action='list',payload={}),timeout=180)
        current_group=m.rpc('group',{})
        assert actual_members(current_group)==members,'P3_TRIAL_GROUP_CHANGED'
        w.save('p3-role-trials/'+internal+'-workers.json',current_group)
        current_bindings={'results':m.rpc('role_bindings',dict(name=internal))}
        assert sorted(r['rank'] for r in current_bindings['results'])==sorted(members),'P3_TRIAL_BINDING_WORKERS'
        w.save('p3-role-trials/'+internal+'-bootstrap.json',current_bootstrap)
        w.save('p3-role-trials/'+internal+'-bindings.json',current_bindings)
        reply=role_request(w,m,internal,role,'p3-role-'+str(len(results)))
        w.save('p3-role-trials/'+internal+'.json',reply)
        if reply.get('exit_code')!=0:failure_snapshot(w,m,'p3-role-trials/'+internal+'-after-refusal')
        if reply.get('recovery_required'):
            from p3_instance_recovery import rebuild_after_trial
            recovery=rebuild_after_trial(w,m,reply,internal,current_bindings,w.restart_for_recovery)
            assert recovery['recovered'],'P3_ROLE_INSTANCE_RECOVERY_FAILED'
            # Preserve the failed role receipt. Rebuild proves service recovery,
            # not that the original in-process recovery passed.
            audits=m.rpc('audit');audit_members(audits,members)
            w.save('p3-role-trials/'+internal+'-audit.json',audits)
            results.append(dict(role=role,public_name=public,internal_name=internal,code=reply.get('code'),
                exit_code=reply['exit_code'],original_recovery_required=True,
                recovery_mode='SERVICE_REBUILD',recovery_receipt=internal+'-recovery/result.json',
                injection_verification=reply.get('inject',{}).get('verification',{}).get('status'),
                positions=reply.get('positions',[])))
            w.save('p3-role-trials/summary.json',dict(results=results,remaining_roles=pending,qualification_granted=False))
            continue
        audits=m.rpc('audit');audit_members(audits,members)
        w.save('p3-role-trials/'+internal+'-audit.json',audits)
        if not calibrated:
            restored=q.generate(root/'p3-role-trials',internal+'-restored',first)
            assert baseline==restored,'P3_ROLE_OUTPUT_NOT_RESTORED'
        elif reply.get('exit_code')==0:
            assert reply['cleanup']['health_check']['passed'] and reply['recovery_proven'],'P3_ROLE_ENGINEERING_RECOVERY_REQUIRED'
        if reply.get('exit_code')==0:
            cached=w.request('/b3/control',dict(action='trial_role',payload=dict(name=internal,role=role,owner='p3-role-cache')),timeout=180)
            w.save('p3-role-trials/'+internal+'-cache.json',cached)
            assert cached.get('cache_hit') is True and cached.get('identity_sha256')==reply.get('identity_sha256'),'P3_ROLE_CACHE_IDENTITY'
        definition,_=recipe(internal)
        physical=physical_recovery(reply,definition['kind'],members)
        results.append(dict(role=role,public_name=public,internal_name=internal,code=reply.get('code'),exit_code=reply.get('exit_code'),physical_recovery=physical,
            positions=reply.get('positions',[]),output_bitwise_restored=(reply.get('cleanup',{}).get('health_check',{}).get('bitwise_proven') if calibrated else True),
            recovery_method=reply.get('cleanup',{}).get('health_check',{}).get('method','bitwise' if not calibrated else None),all_rank_audit_zero=True))
    w.save('p3-role-trials/summary.json',dict(results=results,
        coverage_kind='NAMED_VARIANTS' if per_variant else 'ROLE_REPRESENTATIVES',
        remaining_roles={r:n for r,n in pending.items() if r not in {recipe(i)[0]['scope'] for i,_ in representatives.values()}},
        remaining_reason='Needs its request profile and physical restoration evidence; not validated by R1',qualification_granted=False))
    save('P3_ROLE_CHECKS_COMPLETE',phase='R1_PENDING',role_trials_completed=len(results),
        role_validated_count=sum(r['exit_code']==0 for r in results),
        role_rebuilt_count=sum(r.get('recovery_mode')=='SERVICE_REBUILD' for r in results))
