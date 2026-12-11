"""Test idempotent activation recipes one discovered site at a time, unchanged product."""
import json,re,time
from pathlib import Path
from p3_live_checks import actual_members,audit_members

def sites_from_bindings(bindings,members):
    assert sorted(r['rank'] for r in bindings['results'])==sorted(members),'ISOLATED_BINDING_RANKS'
    sets=[]
    for row in bindings['results']:
        assert row['ok'] is True,'ISOLATED_BINDING_REFUSED'
        names=[t['site'] for t in row['value']['targets']]
        assert names and len(set(names))==len(names),'ISOLATED_TARGET_SET'
        assert all(re.fullmatch(r'[A-Za-z0-9_.]+',n) for n in names),'ISOLATED_EXACT_FILTER_REQUIRED'
        sets.append(names)
    assert all(s==sets[0] for s in sets),'ISOLATED_TARGETS_DIFFER'
    return sets[0]

def remaining_sites(all_sites,plan):
    assert set(all_sites)==set(plan['all_sites']),'ISOLATED_PRIOR_TARGETS_CHANGED'
    pending=plan['pending_sites'];proven=plan['prior_proven_sites']
    assert len(set(pending))==len(pending) and not set(pending)&set(proven),'ISOLATED_PLAN_OVERLAP'
    assert set(pending)|set(proven)==set(all_sites),'ISOLATED_PLAN_INCOMPLETE'
    return pending

def run(w,m,registry,names,save,root,plan_path):
    from dcatpfi_tools.b3_role_trial import position_results
    from fault_injection.b3.recipes import recipe
    root=Path(root);(root/'p3-role-trials').mkdir(exist_ok=False)
    (root/'p3-isolated-trials').mkdir(exist_ok=False)
    group=m.rpc('group',{});members=actual_members(group);w.save('actual-workers.json',group)
    plan=json.loads(Path(plan_path).read_bytes())
    assert plan['source_manifest_sha256']==w.STATE['source_manifest_sha256'],'ISOLATED_PLAN_CANDIDATE'
    w.save('p3-isolated-trials/plan.json',plan)
    results=[];all_remaining={}
    for internal,definition in registry.items():
        if definition['public_name'] not in names:continue
        assert internal in ('generic.activation.nan','generic.activation.zero'),'ISOLATED_RECIPE_SCOPE'
        bindings={'results':m.rpc('role_bindings',dict(name=internal))}
        all_sites=sites_from_bindings(bindings,members)
        sites=remaining_sites(all_sites,plan['recipes'][internal])
        w.save('p3-isolated-trials/'+internal+'-bindings.json',bindings)
        entries=[]
        for i,site in enumerate(sites):
            if time.monotonic()-w.START>6600:
                all_remaining[internal]=sites[i:];break
            audit_members(m.rpc('audit'),members)
            save('P3_ISOLATED_TRIAL',phase='isolated_site',item=definition['public_name'],isolated_site=site,
                 isolated_completed=i,isolated_total=len(sites))
            label='p3-isolated-trials/'+internal+'/'+str(i).zfill(3)
            (root/label).mkdir(parents=True,exist_ok=False)
            w.save(label+'/bootstrap.json',dict(ranks=[dict(rank=r['rank'],value=dict(boot_id=r['value']['boot_id'])) for r in bindings['results']]))
            request=dict(name=internal,owner='p3-isolated-'+str(i),target_filter=dict(module_glob=site))
            w.save(label+'/request.json',request)
            injected=w.request('/b3/control',dict(action='enable',payload=request),timeout=300)
            w.save(label+'/inject.json',injected)
            if injected['exit_code']==0:
                cleanup=w.request('/b3/control',dict(action='clean',payload={}),timeout=300)
            else:
                cleanup=dict(exit_code=injected['exit_code'],recovery_proven=injected.get('recovery_proven'),
                    recovery_required=injected.get('recovery_required'),automatic_clean=injected.get('automatic_clean'))
            w.save(label+'/clean.json',cleanup)
            rebuilt=None
            if cleanup.get('recovery_required'):
                from p3_instance_recovery import rebuild_after_trial
                current={'results':m.rpc('role_bindings',dict(name=internal))}
                rebuilt=rebuild_after_trial(w,m,dict(inject=injected,cleanup=cleanup),internal,current,w.restart_for_recovery,
                    recovery_label=internal+'-site-'+str(i))
                w.save(label+'/rebuild.json',rebuilt)
                assert rebuilt['recovered'],'ISOLATED_RECOVERY_REQUIRED'
                bindings={'results':m.rpc('role_bindings',dict(name=internal))}
            audits=m.rpc('audit');audit_members(audits,members);w.save(label+'/audit.json',audits)
            recovered=cleanup.get('exit_code')==0 and cleanup.get('recovery_proven') is True
            positions=position_results(injected.get('ranks',[]),members,kind='module',recovery_proven=recovered) if injected['exit_code']==0 else []
            expected={(rank,site) for rank in members}
            assert injected['exit_code']!=0 or {(p['rank'],p['site']) for p in positions}==expected,'ISOLATED_FILTER_COVERAGE'
            passed=bool(positions) and all(p['binding_progress']=='validated' for p in positions)
            result=dict(index=i,site=site,status='PASSED' if passed else 'REFUSED',positions=positions,
                enable_exit_code=injected['exit_code'],recovery_proven=recovered,
                code=injected.get('code'),receipt_folder=label,rebuild=rebuilt)
            w.save(label+'/review.json',result);entries.append(result)
            w.save('p3-isolated-trials/'+internal+'-progress.json',dict(results=entries,remaining=sites[i+1:]))
        passed=len(entries)==len(sites) and all(e['status']=='PASSED' for e in entries)
        results.append(dict(internal_name=internal,public_name=definition['public_name'],role=recipe(internal)[0]['scope'],
            exit_code=0 if passed else 4,code='ISOLATED_SITES_VALIDATED' if passed else 'ISOLATED_INCOMPLETE_OR_REFUSED',
            sites=len(sites),all_sites=len(all_sites),prior_proven_sites=plan['recipes'][internal]['prior_proven_sites'],
            executed=len(entries),passed=sum(e['status']=='PASSED' for e in entries),
            entries=entries,scope='One exact target per request cohort; not simultaneous-all-target qualification'))
    w.save('p3-role-trials/summary.json',dict(results=results,remaining_roles=all_remaining,
        coverage_kind='NAMED_VARIANTS_ISOLATED_SITES',qualification_granted=False))
    save(remaining_names=list(all_remaining),role_trials_completed=len(results))
