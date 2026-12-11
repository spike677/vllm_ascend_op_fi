"""Independently replay isolated-site evidence; never overwrite simultaneous failures."""
import copy,json,hashlib
from pathlib import Path
from p3_live_checks import actual_members,audit_members
from p3_isolated_trials import sites_from_bindings,remaining_sites

def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def review(root,summary):
    from dcatpfi_tools.b3_role_trial import position_results
    from review_p3_live import review_positions,review_cleanup,output_effect,ROOT
    from fault_injection.b3.recipes import recipe
    members=actual_members(read(root/'actual-workers.json'))
    plan=read(root/'p3-isolated-trials/plan.json');results=[]
    assert plan['source_manifest_sha256']==read(root/'state.json')['source_manifest_sha256']
    for group in summary['results']:
        internal=group['internal_name'];definition,_=recipe(internal)
        bindings=read(root/'p3-isolated-trials'/(internal+'-bindings.json'))
        all_sites=sites_from_bindings(bindings,members);p=plan['recipes'][internal]
        pending=remaining_sites(all_sites,p)
        prior_root=ROOT/'.codex-tmp/p3-live-20261210'/plan['prior_window']/'originals'/plan['prior_window']
        prior_file=prior_root/'p3-role-trials'/(internal+'.json')
        assert sha(prior_file)==p['prior_receipt_sha256'],'ISOLATED_PRIOR_SHA'
        assert read(prior_root/'state.json')['source_manifest_sha256']==plan['source_manifest_sha256'],'ISOLATED_PRIOR_CANDIDATE'
        prior=read(prior_file)
        good={s for s in all_sites if all(x['binding_progress']=='validated' for x in prior['positions'] if x['site']==s)
            and {x['rank'] for x in prior['positions'] if x['site']==s}==set(members)}
        assert set(p['prior_proven_sites'])<=good,'ISOLATED_PRIOR_PASS_UNPROVEN'
        entries=[]
        for entry in group['entries']:
            site=entry['site'];assert site in pending,'ISOLATED_UNPLANNED_SITE'
            folder=root/entry['receipt_folder'];assert folder.resolve().is_relative_to(root.resolve())
            request=read(folder/'request.json')
            assert request['name']==internal and request['target_filter']==dict(module_glob=site),'ISOLATED_EXACT_REQUEST'
            inject=read(folder/'inject.json');clean=read(folder/'clean.json')
            audit_members(read(folder/'audit.json'),members)
            recovered=clean.get('exit_code')==0 and clean.get('recovery_proven') is True
            positions=position_results(inject.get('ranks',[]),members,kind='module',recovery_proven=recovered) if inject['exit_code']==0 else []
            assert positions==entry['positions'],'ISOLATED_POSITION_REPLAY'
            passed=bool(positions) and all(x['binding_progress']=='validated' for x in positions)
            assert (entry['status']=='PASSED')==passed,'ISOLATED_RESULT_REPLAY'
            if passed:
                selected=copy.deepcopy(bindings)
                for r in selected['results']:r['value']['targets']=[t for t in r['value']['targets'] if t['site']==site]
                reply=dict(inject=inject,cleanup=clean,exit_code=0,code='P3_ROLE_VALIDATED',positions=positions,
                    recovery_proven=True,recovery_required=False)
                review_positions(reply,selected,definition['kind'],members)
                review_cleanup(root,internal,reply,members,folder/'bootstrap.json',definition['kind'])
            entries.append(dict(site=site,status=entry['status'],positions=len(positions),
                inject_sha256=sha(folder/'inject.json'),clean_sha256=sha(folder/'clean.json'),
                output_effect=output_effect(dict(inject=inject))))
        assert len({r['site'] for r in entries})==len(entries),'ISOLATED_DUPLICATE_SITE'
        complete=set(pending)=={r['site'] for r in entries} and all(r['status']=='PASSED' for r in entries)
        results.append(dict(role=group['role'],public_name=group['public_name'],internal_name=internal,
            status='PASSED' if complete else 'REFUSED',scope=group['scope'],isolated_sites=entries,
            prior_proven_sites=p['prior_proven_sites'],all_sites=len(all_sites),
            positions=sum(r['positions'] for r in entries),recovery_method='STATE_RESET_AND_FRESH_REQUEST_PER_SITE'))
    return dict(results=results,coverage_kind=summary['coverage_kind'],remaining_roles=summary['remaining_roles'],qualification_granted=False)
