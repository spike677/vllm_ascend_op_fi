"""Review installed formal profile originals; never changes registry records."""
import argparse,hashlib,json
from pathlib import Path
from tools.b2_business.server_queue import formal_check
from tools.b2_business.admission_demo import validate_show,REPRESENTATIVES

load=lambda p:json.loads(Path(p).read_bytes())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def review(roots,registry,plan,output,text_only=False):
    registry,plan,output=map(Path,(registry,plan,output))
    if output.exists():raise ValueError('NEW_REVIEW_OUTPUT_REQUIRED')
    reg,planned=load(registry),load(plan);digest=sha(registry)
    expected={r['mechanism']:r['profile'] for r in planned['items']};seen={};windows=[]
    if len(expected)!=49 or reg['implementation_sha256']!=planned['implementation_sha256']:raise ValueError('EXACT_FORMAL_PLAN_REQUIRED')
    if text_only:
        expected={n:p for n,p in expected.items() if p=='text_1024_tokens4'}
        if len(expected)!=36 or len(roots)!=1:raise ValueError('TEXT_36_SINGLE_WINDOW_REQUIRED')
    representatives={'18.api_half','external.row14_int8_token_post'} if text_only else REPRESENTATIVES
    for root in map(Path,roots):
        job,summary,ready=load(root/'source/job.json'),load(root/'summary.json'),load(root/'service/ready.json')
        if summary['status']!='PASSED_AWAIT_INDEPENDENT_REVIEW' or summary.get('isolation_removed') is not True:raise ValueError('FORMAL_CLOSED_WINDOW_REQUIRED')
        if job.get('formal_admission') is not True or job.get('formal_registry_sha256')!=digest:raise ValueError('FORMAL_REGISTRY_CHANGED')
        if job['implementation_sha256']!=planned['implementation_sha256'] or job['runtime_sha256']!=planned['runtime_sha256']:raise ValueError('FORMAL_IDENTITY_CHANGED')
        if sha(root/'source/formal-registry.json')!=digest:raise ValueError('FORMAL_SOURCE_REGISTRY_CHANGED')
        if ready.get('inference_transport')!='DIRECT_VLLM_HTTP' or set(ready['product_sockets'])!=set(job['mechanisms']) or ready.get('unavailable'):raise ValueError('FORMAL_ROUTES_INCOMPLETE')
        configured=load(root/'service/configured.json')
        if sorted(r['rank'] for r in configured)!=[0,1] or any(r['deployment']['max_model_len']!=8192 or r['deployment']['max_num_batched_tokens']!=8192 for r in configured):raise ValueError('LARGE_SERVICE_NOT_OBSERVED')
        for item in job['demos']:
            name=item['mechanism']
            if name in seen or expected.get(name)!=job['profile']:raise ValueError('EXACT_ONCE_FORMAL_PROFILE_REQUIRED')
            checked=formal_check(root,item);case=root/('row-'+str(item['row'])+'-'+name.replace('.','_'))
            show,run,audit=load(case/'show.json'),load(case/'run.json'),load(case/'formal-audit.json')
            validate_show(show,name)
            # L3 retains its validated source identity under an explicit reviewed
            # transition; installed runtime is pinned separately by the registry.
            source_impl=reg['transition']['source_implementation_sha256']
            if show['registration']['implementation_sha256']!=source_impl:raise ValueError('SHOW_L3_SOURCE_IDENTITY_CHANGED')
            if reg['transition']['target_implementation_sha256']!=planned['implementation_sha256']:raise ValueError('TRANSITION_TARGET_CHANGED')
            if any(r.get('mode')!='PRODUCT_REGISTERED' or r.get('registry_sha256')!=digest for r in audit['formal']):raise ValueError('LIVE_FORMAL_REGISTRY_CHANGED')
            if name in REPRESENTATIVES:
                if run['status']!='PASSED_AWAIT_ORIGINAL_REVIEW' or not run.get('health_text_exact') or not run.get('audit_zero') or run.get('active_at_end') is not False:raise ValueError('REPRESENTATIVE_REAL_CLI_REQUIRED')
                for phase in ('show','inject','query','clean','baseline','fault','health'):
                    commands=[r for r in run['commands'] if r['label']==phase]
                    if len(commands)!=1 or commands[0]['exit_code']!=0:raise ValueError('REPRESENTATIVE_COMMAND_MISSING:'+phase)
                request=load(case/'request.json')
                tokens=16 if job['profile']=='text_1024_tokens16' else 4
                if request['max_tokens']!=tokens or request['seed']!=42 or request['temperature']!=0:raise ValueError('FORMAL_REQUEST_PARAMETERS')
                if job.get('combined_equivalence'):
                    from tools.b2_business.measurement_equivalence import compare_measurement
                    reference=load(root/'source/measurement-expected.json')
                    if sha(root/'source/measurement-expected.json')!=job['equivalence_expected_sha256']:raise ValueError('EQUIVALENCE_REFERENCE_CHANGED')
                    expected_phase=reference[name]
                    if expected_phase['source']['implementation_sha256']!=source_impl:raise ValueError('EQUIVALENCE_SOURCE_IDENTITY_CHANGED')
                    measured=load(case/'measurement-report.json')
                    if measured['exit_code']!=0:raise ValueError('PACKAGED_MEASUREMENT_NOT_COMPLETE')
                    verified=compare_measurement(measured['result']['record'],expected_phase['record'])
                    if run.get('equivalence')!=verified:raise ValueError('REVIEWED_EQUIVALENCE_DIFFERS')
                    if name=='external.row14_int8_token_post':
                        refused=load(case/'repeat-inject.json');reply=load(case/'post-refusal-request.json');paused=load(case/'post-refusal-scheduler.json')
                        if refused['exit_code']!=4 or not refused.get('service_healthy') or not refused.get('state_unchanged') or not reply.get('choices') or paused.get('is_paused') is not False:raise ValueError('POST_REFUSAL_SERVICE_NOT_PROVEN')
            elif run['status']!='PASSED_FORMAL_ENTRY_ONLY':raise ValueError('FORMAL_ENTRY_STATUS')
            seen[name]=dict(profile=job['profile'],case=str(case),sums_sha256=checked['sums_sha256'],injection_smoke=name in REPRESENTATIVES,
                equivalence_verified=bool(name in REPRESENTATIVES and job.get('combined_equivalence')))
        windows.append(dict(root=str(root),summary_sha256=sha(root/'summary.json'),job_sha256=sha(root/'source/job.json')))
    if set(seen)!=set(expected):raise ValueError('MISSING_FORMAL_ITEMS:'+','.join(sorted(set(expected)-set(seen))))
    result=dict(status='TEXT_FORMAL_MIGRATION_VERIFIED' if text_only else 'ALL_FORMAL_PROFILES_VERIFIED',implementation_sha256=planned['implementation_sha256'],registry_sha256=digest,
        mechanisms=sorted(seen),items=seen,windows=windows,qualification_scope_expanded=False,latest_switched=False)
    if reg['transition']['source_implementation_sha256']!=planned['implementation_sha256']:
        if {n for n,r in seen.items() if r['equivalence_verified']}!=representatives:raise ValueError('COMPLETE_TRANSITION_EQUIVALENCE_REQUIRED')
        result['reviewed_migration']=dict(source_implementation_sha256=reg['transition']['source_implementation_sha256'],
            target_implementation_sha256=planned['implementation_sha256'],review_sha256=reg['transition']['review_sha256'],representatives=sorted(representatives))
    if text_only:result.update(deferred_profiles=sorted({r['profile'] for r in planned['items']}-{'text_1024_tokens4'}),scope_decision='e1d5a92a-text-only-host-migration',source49_registration_retained=True)
    output.write_text(json.dumps(result,indent=2)+'\n');return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--text-only',action='store_true');p.add_argument('--roots',nargs='+',required=True)
    for n in ('registry','plan','output'):p.add_argument('--'+n,required=True)
    result=review(**vars(p.parse_args()));print(json.dumps(dict(status=result['status'],count=len(result['mechanisms']))))
