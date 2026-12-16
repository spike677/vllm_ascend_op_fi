"""Hash-bound projection gates. Keep historical gates under their original deployment."""
import ast
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from q4_compare19 import pack
from q4_preflight19 import read, check, sha
from review_admission21 import replay
from service_accept20 import (ROOT, GATES, CPU, ROWS, SHARED, receipt, deployed,
                              documented_command, linux_checks, originals, stress)
from service_reuse20 import contents, NATIVE, can_correlate
from service_trial21 import WHEEL, CONTRACT_WHEEL
from source_review21 import associate


PREV=Path('.codex-tmp/install-20-dev3-graph')
CONTRACT=Path('.codex-tmp/wheel22-g')
NEXT=Path('.codex-tmp/wheel21-e')
CHANGED={
    'dcatpfi_tools/b3_cli.py':'过滤器输入与真实部署提示',
    'dcatpfi_tools/service_api.py':'启动时选用的部署配置',
    'dcatpfi_tools/service_control.py':'成员、候选、授权、过滤和启停。新回执逐项核对',
    'dcatpfi_tools/service_native.py':'通过实际接口识别部署',
    'fault_injection/b3/service_admission.py':'新增模型、Runner、布局、授权检查',
    'fault_injection/b3/service_position_ops.py':'未在本批目录注册。核实未加载',
    'fault_injection/b3/service_profiles.py':'角色和部署预期分离',
    'fault_injection/b3/service_worker.py':'重新选择并核对真实对象，执行绑定主体未变',
}
SAME={'fault_injection/b3/service_worker.py':('Binding','fingerprint','software'),
      'dcatpfi_tools/service_api.py':('Admission','attach'),
      'dcatpfi_tools/service_native.py':('initialize','register','Middleware')}


def comparison():
    old,a=contents(PREV,NATIVE)
    new,b=contents(NEXT,WHEEL)
    check({k for k in a.keys()|b.keys() if a.get(k)!=b.get(k)}==set(CHANGED),'UNREVIEWED_CHANGE')
    def objects(folder,build):
        hashes={}
        with ZipFile(folder/build['wheel']) as z:
            for path,names in SAME.items():
                parts={t.name:t for t in ast.parse(z.read(path)).body if hasattr(t,'name')}
                for name in names:
                    hashes[path+'#'+name]=sha(ast.dump(parts[name]).encode())
        return hashes
    checks=objects(PREV,old)
    check(checks==objects(NEXT,new),'BINDING_CHANGED')
    return dict(before=NATIVE,after=WHEEL,same_ast=checks,
        changed={k:dict(before=a.get(k),after=b[k],role=v) for k,v in CHANGED.items()},
        identical=len(set(b)-set(CHANGED)), qualification_granted=False)


def artifact_info(wheel):
    check(wheel in (WHEEL,CONTRACT_WHEEL),'UNREVIEWED_INSTALL')
    return ('dev7',CONTRACT) if wheel==CONTRACT_WHEEL else ('dev5',NEXT)


def installation(wheel=WHEEL):
    version,folder=artifact_info(wheel)
    targets=('q2','q3','v2','v3') if wheel==CONTRACT_WHEEL else ('q2','q3','v3')
    return installed_evidence(wheel,version,folder,ROWS,targets)


def installed_evidence(wheel,version,folder,rows_expected,targets):
    """Verify the exact installed distribution before applying batch-specific checks."""
    install=read(ROOT/f'install-{version}.json')
    build=read(ROOT/f'build-{version}.json')
    cpu=read(ROOT/f'cpu-{version}.json')
    cases=read(ROOT/f'cpu-{version}-groups.json')
    catalog=read(ROOT/f'catalogue-{version}.json')
    check(build==read(folder/'build.json') and all(install[k]==v for k,v in build.items())
          and build['sha256']==cases['artifact']==cpu['artifact']==catalog['build']==wheel
          and not any(x['qualification_granted'] for x in (build,cpu,cases,install)), 'BUILD')
    check(install['no_pythonpath'] and not install['devices_used'] and cpu['isolated'] and
          build['clean_builds']==2 and build['dependencies']['inventory_sha256']==sha((ROOT/'modules.tsv').read_bytes())
          and all(install['legacy'][m]['rollback']['version']=='0.4.0rc8'
                  and install['residue'][m]['reason']=='SERVICE_OVERLAY_PRESENT' for m in ('q4','v41')),
          'INSTALLATION')
    files=contents(folder,wheel)[1]
    check(cpu['checked']==len(files)==install['fresh']['files']==build['verified_sources']
          and all(k['loaded'] and k['loaded'].items()<=files.items() for k in (cpu,install['fresh']))
          and catalog['installed_files'].items()<=files.items(),'FILES')
    check(CPU<=set(cpu['passed']) and not cpu['devices_used'] and not cases['devices_used'] and
          set(cpu['skipped'])<={'test_service_native20.SocketCases.test_lifecycle'}, 'ISOLATION')
    for tp in (2,8):
        for ep in (False,True):
            rows=[t for t in cases['tests'] if t['tp']==tp and t['expert_parallel']==ep]
            normal,=[r for r in rows if r['exit']==0]
            check(normal['case']=='normal' and normal['distinct_processes']==tp and normal['restored'] and
                  normal['trial_revoked_before_clean'] and len(set(normal['ranks']))==tp,'CPU_TRIAL')
            needed={'missing':5,'unknown':5,'reject':4,'recovery':5,'timeout':5,'stale':4,
                    'geometry':4,'wrong_model':4,'unknown_runner':4,'expired':4,'wrong_target':4}
            check(needed.items()<={t['case']:t['exit'] for t in rows}.items()
                  and all(t.get('isolated') for t in rows if t['exit']==5),'CPU_FAILURES')
    names={p:x for p,x in catalog['public'].items() if x.get('semantic')}
    service_only={k for k,v in catalog['public'].items() if v.get('service_only')}
    check(len(catalog['public'])==65+len(service_only) and service_only<=names.keys() and
          all(not names[k]['legacy'] and names[k]['status']=='development' for k in service_only)
          and Counter(x['semantic']['row'] for x in names.values())==rows_expected,'CATALOGUE')
    usage=(ROOT/f'native-{version}.md').read_text(encoding='utf-8')
    check(wheel in usage and build['wheel'] in usage and 'DCAT_SERVICE_TRIAL_FILE' in usage,'USAGE')
    images=read(ROOT/'source-index21.json')['images']
    for target in targets:
        test=read(ROOT/f'tp8-{target}-{version}.json')
        check(test['wheel']==wheel and test['image']==images[target]['image']
              and test['image'] in usage and test['plugin'] and
              set(test['sites'])=={v['source'] for v in names.values()} and test['cfe']==len(names) and
              test['parsed']['role']==('index_query' if target in ('v2','v3') else 'qkv') and
              not any(test[k] for k in ('devices_used','measurement','qualified','loaded_model',
                                        'actual_field_parameters_verified','trial')),'TARGET_IMAGE')
    return names,usage

def case_passed(item, contract, ranks):
    sem=contract['semantic']
    check(item['mode'] in ('dcat','cfe','reopen') and not item['real_elf'] and item['native_serve']
          and not item['measured_native'] and
          (item['primitive'],item['row'],item['semantic'],item['adapter'],item['consumer'])==
          (sem['mode'],sem['row'],sem['semantic_version'],sem['adapter_version'],sem['consumer']),
          'VARIANT_MISMATCH')
    check(sorted(r['rank'] for r in item['ranks'])==sorted(ranks),'RANKS')
    return (item['passed'] and item['injection_result']=='verified' and item['recovered'] and item['audit']
            and all(r['idle_audit'] and len(r['waves'])>=2 and all(w['matched'] and not w['failed']
                    and w['attempts']==w['consumed']>0 for w in r['waves']) for r in item['ranks']))


def matrix_record(model, run, variant, key, variant_rows, signature, public):
    """Only correlate the historical computation; do not inherit historic qualification."""
    h=sha((ROOT/(key+'-review.json')).read_bytes())
    current=[dict(file=key+'-review.json',sha256=h,image=run['device']['image'],
                  profiles=run['profiles'],model_identity=run['model'],**route) for route in variant_rows]
    check(variant['contract']==signature['semantic'] and variant['public']==public
          and not variant['registration'],'SEMANTIC_DRIFT')
    routes=[r['mode'] for r in current if case_passed(r,signature, [x['rank'] for x in run['profiles']])]
    allowed=bool(variant['reuse'] and can_correlate(variant['evidence'],dict(evidence=current)))
    if allowed:
        check(variant['mechanism']['receipt_sha256'] and
              variant['mechanism']['review_sha256']==sha((ROOT/'projection-review.tsv').read_bytes())
              and all(r['site']==variant['mechanism']['site'] for r in current),'SOURCE_DIFFERENCE')
    records=[dict(route=r['mode'],accepted=r['mode'] in routes,stage=r['stage'],
                  recovered=r['recovered'],audit=r['audit'],recovery=r['recovery_result'],
                  token_delta=r['changed_tokens'],text_delta=r['changed_text'],
                  off_token_delta=r['off_token_difference'],site=r['site'],consumer=r['consumer'],
                  per_rank=[dict(rank=rank['rank'],persistent_writes=rank['physical_writes'],
                                 hits=[w['hits'] for w in rank['waves']],
                                 consumed=[w['consumed'] for w in rank['waves']],
                                 max_batch=[w['observed_max'] for w in rank['waves']])
                            for rank in r['ranks']]) for r in current]
    return dict(public=public,row=signature['semantic']['row'],model=model,window=key,source_sha256=h,
                routes=sorted(routes),observations=records,calculation_reuse=allowed,
                mechanism_reference=variant['mechanism']['receipt_sha256'] if allowed else None,
                mechanism=variant['mechanism']['level'] if allowed else '证据不足',
                limit=run['closed'].get(public),qualification_granted=False)


def load_result(model,run,load):
    if load:
        return stress(load,run)
    # The single-sequence V4.1 sample cannot attest concurrent scheduling.
    return False if model=='q4' or any(p['capacity']>1 for p in run.get('profiles',[])) else None


def evidence(model, rev, plain, load, *, wheel=WHEEL):
    version,_=artifact_info(wheel)
    names,usage=installation(wheel)
    run=receipt(rev)
    scope=replay(rev,model,artifact=wheel)
    group=scope['group']
    deployed(run,wheel)
    linux=linux_checks(rev,run)
    check(run['build']==read(ROOT/f'build-{version}.json') and
          all(x['profile'].split('-')[0]==model for x in run['profiles']),'BUILD_PROFILE')
    capacity=run['profiles'][0]['capacity']
    check(documented_command(usage,model,capacity)==run['native_preflight']['launch']
          and run['device']['image'] in usage,'USER_LAUNCH')
    matrix=read(ROOT/(model+'-41.json'))
    original=pack(matrix)
    check(matrix['source_review21']==associate(model,matrix['rows']) and pack(matrix)==original,'REVIEW')
    entries=[v for x in matrix['rows'] for v in x['product']]
    by_name={v['public']:v for v in entries}
    check(len(entries)==len(names) and set(names)==set(by_name),'PROGRAMS')
    restrictions={SHARED} if capacity==1 else set()
    check(set(run['closed'])==restrictions and
          all('SERVICE_SINGLE_SEQUENCE' in reason for reason in run['closed'].values()),'LIMIT')
    expected=set(names)-restrictions
    check({v['public'] for v in run['validated']}==expected and
          {names[p]['source'] for p in expected}==set(scope['targets']),'DECLARED_SCOPE')
    if wheel==CONTRACT_WHEEL:
        from contract_review22 import checked_contracts
        checked_contracts(model,rev,by_name,names)
    records=[]
    for name in sorted(names,key=lambda k:(names[k]['semantic']['row'],k)):
        actual=[v for v in run['validated'] if v['public']==name]
        variant=by_name[name]
        if wheel==CONTRACT_WHEEL:
            # checked_contracts verifies all fields and the single recovery wording delta.
            variant=dict(variant,contract=names[name]['semantic'])
        records.append(matrix_record(model,run,variant,rev,actual,names[name],name))
    passed={mode:[item['public'] for item in records if mode in item['routes']]
            for mode in ('dcat','cfe','reopen')}
    measured={item['public'] for item in records if item['calculation_reuse']}
    ctrl=originals(rev,plain,run)
    pressure=load_result(model,run,load)
    scenario=replay(load,model,artifact=wheel) if pressure else None
    if scenario:
        check(scenario['group']['deployment_sha256']==group['deployment_sha256'],'PRESSURE_PROFILE')
    success=set(passed['dcat'])==expected
    return dict(model=model,window=rev,archive=run['archive'],build=wheel,scope=scope,records=records,
                limits=run['closed'],commands=passed,linux=linux,
                pressure=pressure,load=load,representatives=scenario,control=ctrl,baseline=plain,
                checked_routes=len(run['validated']),passed_routes=sum(len(v) for v in passed.values()),
                changed=sum(any(v['text_delta'] for v in r['observations']) for r in records),
                drift=sum(v['off_token_delta'] for r in records for v in r['observations']),
                activation=success,linked=sorted(measured),contract=set(passed['cfe'])==expected,
                reuse=expected==measured,installation=True,isolated_tests=True,unique_catalogue=True,
                native=bool(success and ctrl and pressure is not False and passed['reopen']==['quant.scale_overestimate']),
                field_elf=False,a3_hardware=False,qualification_granted=False)

def baseline_artifact(model, run):
    # Existing names are deliberately pinned to the original capacity. New
    # configurations have separate evidence, even on the exact same wheel.
    cap={'q4':8,'v41':1}[model]
    check(run['profiles'] and all(p['capacity']==cap and p['profile'].split('-')[0]==model
          for p in run['profiles']) and not run['listener']['measure'], 'SEPARATE_DEPLOYMENT')
    return run['build']['sha256']


def save_case(model, window, original, load=None):
    wheel=baseline_artifact(model,receipt(window))
    version,_=artifact_info(wheel)
    result=evidence(model,window,original,load,wheel=wheel)
    filename=f'{model}-{version}.json'
    (ROOT/filename).write_bytes(pack(result))
    print(filename,result['passed_routes'],result['checked_routes'],len(result['linked']),result['control'],
          result['pressure'],result['drift'])


if __name__=='__main__':
    import sys
    check(len(sys.argv) in (4,5) and sys.argv[1] in ('q4','v41'), 'MODEL_WINDOW_CONTROL_OPTIONAL_LOAD')
    save_case(*sys.argv[1:])
