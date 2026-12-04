"""Review closed B.2 final-cycle originals with the existing release-chain gate."""
import argparse,hashlib,json,sys
from pathlib import Path


def selected_jobs(window,job,mechanisms=None):
    if window.get('isolation_removed') is not True or window.get('status') not in ('PASSED_AWAIT_INDEPENDENT_REVIEW','FAILED'):
        raise ValueError('CLOSED_WINDOW_REQUIRED')
    if window['status']=='FAILED' and not mechanisms:
        raise ValueError('FAILED_WINDOW_EXPLICIT_COMPLETE_ITEMS_REQUIRED')
    available={r['mechanism'] for r in job['demos']}
    if mechanisms is not None and (not mechanisms or len(mechanisms)!=len(set(mechanisms)) or not set(mechanisms)<=available):
        raise ValueError('EXPLICIT_WINDOW_MECHANISMS_REQUIRED')
    return [r for r in job['demos'] if mechanisms is None or r['mechanism'] in mechanisms]


def review(root,semantics,host_environment,output,mechanisms=None):
    root=Path(root).resolve();output=Path(output).resolve();output.mkdir(exist_ok=False)
    repo=Path(__file__).resolve().parents[2]
    sys.path.insert(0,str(repo/'experiments/q38_a2_full_20261201'))
    from collect_effect_run import selected_receipts
    from profile_environment import facts
    from final_release_bundle import build
    load=lambda p:json.loads(Path(p).read_bytes())
    def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def save(p,value):p.write_text(json.dumps(value,indent=2)+'\n')
    window=load(root/'summary.json');job=load(root/'source/job.json')
    jobs=selected_jobs(window,job,mechanisms)
    source=load(semantics)
    if source['implementation_sha256']!=job['implementation_sha256']:raise ValueError('SOURCE_REVIEW_CANDIDATE_CHANGED')
    specs={r['mechanism']:r for r in source['items']};items=[]
    configured=load(root/'service/configured.json')
    for index,item in enumerate(jobs):
        name=item['mechanism'];case=root/('row-'+str(item['row'])+'-'+name.replace('.','_'))
        run=load(case/'run.json');sums=load(case/'SHA256.json')
        for filename,digest in sums.items():
            if sha(case/filename)!=digest:raise ValueError('CASE_ORIGINAL_CHANGED:'+filename)
        if run['status']!='COLLECTED_AWAIT_FINAL_CHAIN_REVIEW':raise ValueError('FINAL_CASE_NOT_COMPLETE:'+name)
        if run['negative']['exit_code']!=4 or sorted(r.get('rank',-1) for r in run['negative_audit'])!=[0,1]:
            raise ValueError('FINAL_CASE_NEGATIVE_MISSING')
        for key in ('negative_audit','final_audit'):
            if any(any(r.get(k)!=0 for k in ('leases','owners','bindings','wrappers')) for r in run[key]):raise ValueError('FINAL_CASE_AUDIT_NOT_ZERO')
        if sorted(r['rank'] for r in run['installed'])!=[0,1] or any(r['implementation_runtime_sha256']!=job['runtime_sha256'] for r in run['installed']):
            raise ValueError('FINAL_CASE_ACTUAL_RUNTIME_CHANGED')
        effects=[]
        for p in case.glob('effect_*.json'):
            value=load(p)
            if value.get('schema')=='dcat.effect.raw.v1' and not p.name.endswith(('.pending.json','.completed.json')):effects.append(p)
        if len(effects)!=1:raise ValueError('SINGLE_FINAL_EFFECT_REQUIRED')
        effect=effects[0];raw=load(effect)
        if raw['identity']['mechanism']!=name:raise ValueError('FINAL_EFFECT_MECHANISM_CHANGED')
        directory=output/str(index);directory.mkdir();mapping={}
        for number,(filename,p) in enumerate(sorted(selected_receipts(case,effect.name).items())):
            data=p.read_bytes();local='r'+str(number)+'.json';(directory/local).write_bytes(data)
            mapping[filename]=dict(local=local,sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))
        save(directory/'sources.json',dict(files=mapping,source_case=str(case),source_window=str(root),collection_mode='CLOSED_VERIFIED_WINDOW'))
        scalar=load(case/Path(raw['scopes'][0]['effect_raw']['path']).name)
        report=dict(configuration=configured,profile=job['profile'],configured_mechanisms=job['mechanisms'],implementation_sha256=job['implementation_sha256'])
        env=facts(report,scalar,load(host_environment),source_manifest={})
        env['originals']=[dict(path=str(p),sha256=sha(p)) for p in (root/'source/job.json',root/'service/configured.json',Path(host_environment),case/'run.json')]
        envpath=directory/'environment.json';save(envpath,env)
        spec=specs[name]
        result=build(acceptance=spec['acceptance_bundle'],final_directory=directory,final_effect=effect.name,
            before_environment=spec['before_environment'],final_environment=envpath,
            semantic_review=spec['semantic_review'],source_comparison=spec['source_comparison'],output=directory/'final')
        items.append(dict(mechanism=name,bundle=str(directory/'final'),result=result,originals_sha256=sums))
        save(output/'progress.json',dict(status='REVIEW_IN_PROGRESS',items=items,qualification_granted=False))
        print(json.dumps(dict(mechanism=name,status=result['status'])),flush=True)
    result=dict(status='B2_FINAL_CHAINS_VERIFIED',implementation_sha256=job['implementation_sha256'],items=items,
        window_status=window['status'],checked_mechanisms=[r['mechanism'] for r in jobs],
        omitted_mechanisms=[r['mechanism'] for r in job['demos'] if r not in jobs],
        acceptance_mode=True,qualification_granted=False,formal_registration_pending=True)
    save(output/'review.json',result)
    return dict(status=result['status'],count=len(items))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('root','semantics','host-environment','output'):p.add_argument('--'+n,required=True)
    p.add_argument('--mechanisms',nargs='+',help='Explicit completed items only; mandatory for a failed closed window')
    print(json.dumps(review(**vars(p.parse_args()))))
