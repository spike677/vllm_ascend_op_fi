"""Hash-bound gate evidence for the first projection batch. Never publishes or registers."""
from collections import Counter
from pathlib import Path
import re
import shlex
from zipfile import ZipFile

from q4_preflight19 import O,check,read,sha
from q4_compare19 import pack
from service_review20 import read_archive
from source_review21 import associate,group_identity,validate_routes

ROOT=O/'service20'
GATES=('同一实现与生命周期','离库安装与回退','单项隔离','能力目录唯一','CFE 和 registry',
       '两张完整 41 行表','原生用户入口')
ROWS=Counter([2,9,10,10,11,20,21,31,37])
SHARED='quant.batch_scale_crowding'
CPU={'test_service20.Controls.'+k for k in ('test_lazy_failure_is_local','test_missing_rank',
    'test_single_refusal_rolls_back','test_residual_prefix','test_uncertain_timeout','test_foreign_pause',
    'test_drain','test_persistent_reopen','test_pre_pause_timeout')}


def receipt(rev):
    return read(ROOT/(rev+'-review.json'))


def finished(doc):
    return bool(doc.get('device',{}).get('result')=='FINISHED' and doc['guard_ended'] and
                doc['no_process_after']==[2,5] and doc['release']['exit']==0 and doc['release']['removed'])


def linux_checks(rev,doc):
    folder=Path('.codex-tmp')/('dcat-blue-1215-service-'+rev)
    data,hashes,raw=read_archive(folder)
    check(raw['archive']==doc['archive'] and raw['inputs']==doc['inputs'],'WINDOW_ARCHIVE')
    tests=data['check/trial.log']
    check(re.search(rb'Ran 7 tests in [0-9.]+s\s+OK(?:\s|$)',tests),'LINUX_NATIVE_TESTS')
    return dict(log_sha256=hashes['check/trial.log'],suite='test_service_native20',passed=7)


def deployed(doc,wheel):
    check(doc['build']['sha256']==wheel and doc['check']['result']=='FINISHED' and
          doc['native_preflight']['plugin'] and not doc['native_preflight']['measure'] and
          not doc['qualification_granted'],'CANDIDATE')
    check(finished(doc) and doc['release']['reason']=='completed' and
          doc['listener']['business_status']==404 and not doc['listener']['measure'] and
          doc['listener']['socket_only'] and doc['stream']['done'] and doc['stream']['inflight']==0 and
          doc['stream']['disconnect_after']==1,'WINDOW_COMPLETION')
    ranks=[r['rank'] for r in doc['profiles']]
    check(ranks==[r['rank'] for r in doc['workers']] and len(set(ranks))==2 and
          all(r['tp']==ranks and r['eager'] for r in doc['profiles']),'WORKER_SET')


def check_route(r,entry):
    c=entry['contract']
    check(not r['real_elf'] and r['native_serve'] and not r.get('measured_native') and
          r['row']==c['row'] and r['semantic']==c['semantic_version'] and
          r['adapter']==c['adapter_version'] and r['consumer']==c['consumer'] and
          r['public']==entry['public'],'CONTRACT')
    check(r['command_and_result_sha256'] and all(re.fullmatch('[a-f0-9]{64}',h)
          for h in r['command_and_result_sha256'].values()),'SHA')
    return bool(r['passed'] and r['audit'] and r['recovered'] and r['injection_result']=='verified'
        and len(r['ranks'])==2 and {x['rank'] for x in r['ranks']}=={0,1}
        and all(x['idle_audit'] and len(x['waves'])>=2 and all(w['matched'] and
                w['consumed']==w['attempts']>0 and not w['failed'] for w in x['waves']) for x in r['ranks']))


def documented_command(usage,model,capacity):
    lines=usage.replace('\\\n',' ').splitlines()
    commands=[shlex.split(line) for line in lines if line.startswith('vllm serve ')]
    name='micro41' if model=='v41' else 'acceptance'
    command,=[args for args in commands if args[args.index('--served-model-name')+1]==name]
    i=command.index('--max-num-seqs')+1
    if model=='v41' and capacity==8 and command[i]=='1':
        check(command[i]=='1' and '多请求小样把容量设为 8' in usage,'MULTI_INSTRUCTIONS')
        command[i]='8'
    check(command[i]==str(capacity),'DOCUMENTED_CAPACITY')
    return command


def originals(rev,source,doc):
    path=ROOT/(rev+'-control.json')
    if not path.exists():return False
    x=read(path)
    check(x['original']==receipt(source)['archive'] and x['enabled']==doc['archive'] and
          x['model']==doc['model'] and x['image']==doc['device']['image'] and
          x['original_cli']+x['added_arguments']==doc['native_preflight']['launch'],'PLAIN_MATCH')
    return bool(x['cancelled'] and x['control_absent_before_install'] and x['socket_removed']
                and x['same_chat'] is not False and x['same_stream_token_ids'] and x['same_stream_text']
                and all(x[k]['same_tokens'] and x[k]['same_text'] for k in ('warm','idle')))


def stress(rev,doc):
    p=ROOT/(rev+'-review.json')
    if not p.exists():return False
    run=read(p)
    if not finished(run):return False
    deployed(run,doc['build']['sha256'])
    check(run['profiles']==doc['profiles'] and run['model']==doc['model'] and
          run['device']['image']==doc['device']['image'] and
          run['native_preflight']['launch']==doc['native_preflight']['launch'],'LOAD_TARGET')
    items=run.get('representatives',[])
    return bool(len(items)==3 and {x['public'] for x in items}=={SHARED,
                'quant.scale_overestimate','weight.scale_corruption'} and
                all(x['passed'] and x['audit'] and all(x['conditions'].values()) for x in items))


def summarize(model,rev,plain,capacity,load=None):
    mats={m:read(ROOT/(m+'-41.json')) for m in ('q4','v41')}
    for model_key,x in mats.items():
        before=pack(x)
        check(x['source_review21']==associate(model_key,x['rows']) and before==pack(x),'STALE_ROW_REVIEW')
        check([r['row'] for r in x['rows']]==list(range(1,42)) and all(
              not r['qualification_granted'] and r['field_validation'] is None and
              all(k in r for k in ('requirement','change','consumer','mechanism','effect','development_recovery'))
              for r in x['rows']),'MATRIX')
    install=read(ROOT/'install-dev3.json')
    wheel=install['sha256']
    cpu=read(ROOT/'cpu-dev3.json')
    cat=read(ROOT/'catalogue.json')
    doc=receipt(rev)
    deployed(doc,wheel)
    check(all(r['capacity']==capacity and r['profile'].split('-')[0]==model for r in doc['profiles']),'PROFILE')
    usage=(ROOT/'native-usage.md').read_text(encoding='utf8')
    check(documented_command(usage,model,capacity)==doc['native_preflight']['launch']
          and install['wheel'] in usage and wheel in usage and doc['device']['image'] in usage,'README')
    multi=model=='v41' and capacity>1
    single=model=='v41' and capacity==1
    restricted={SHARED} if single else set()
    check(set(doc['closed'])==restricted and all('SERVICE_SINGLE_SEQUENCE' in v
          for v in doc['closed'].values()),'SINGLE_SEQUENCE')
    entries=[p for row in mats[model]['rows'] for p in row['product']]
    wanted={p['public']:p for p in entries}
    check(len(wanted)==len(entries) and Counter(p['contract']['row'] for p in entries)==ROWS,'BATCH')
    check(cat['build']==wheel and {k for k,v in cat['public'].items() if v.get('semantic')}==set(wanted)
          and all(v['contract']==cat['public'][k]['semantic'] and not v['registration']
                  and v['implementation']==wheel for k,v in wanted.items()),'DIRECTORY')
    expected=set(wanted)-restricted
    by_route={k:set() for k in ('dcat','cfe','reopen')}
    for r in doc['validated']:
        name=r['public']
        check(name in expected and r['mode'] in by_route and name not in by_route[r['mode']],'UNEXPECTED_ITEM')
        if check_route(r,wanted[name]):by_route[r['mode']].add(name)
    measured={k for k,p in wanted.items() if (p['multi_sample'] if multi else p)['reuse']}
    artifact=Path('.codex-tmp')/('dcat-blue-1215-service-'+rev)/'in'/install['wheel']
    check(sha(artifact.read_bytes())==wheel and cpu['artifact']==wheel and cpu['isolated']
          and cpu['checked']==install['verified_sources'],'CPU_INSTALL')
    with ZipFile(artifact) as z:
        sources={p:sha(z.read(p)) for p in z.namelist() if p.endswith('.py')}
        for sample in [cpu,install['fresh'],*doc['workers']]:
            check(sample['loaded'] and set(sample['loaded'].items())<=sources.items(),'LOADED_MODULES')
    linux=linux_checks(rev,doc)
    installation=bool(install['clean_builds']==2 and install['no_pythonpath'] and
          install['dependencies']['inventory_sha256']==sha((ROOT/'modules.tsv').read_bytes()) and
          all(install['legacy'][m]['rollback']['version']=='0.4.0rc8' and
              install['residue'][m]['reason']=='SERVICE_OVERLAY_PRESENT' for m in mats))
    point=bool(by_route['dcat']==expected and expected<=measured)
    same=originals(rev,plain,doc)
    pressure=stress(load,doc) if load else None
    controls=by_route['cfe']==expected
    checks=[point,installation,CPU<=set(cpu['passed']),True,controls,True,
            same and pressure is not False and by_route['reopen']=={'quant.scale_overestimate'}
            and by_route['dcat']==expected]
    identity=group_identity(doc)
    validate_routes(doc,identity)
    ledger=read(ROOT/'batch1.json')['deployments']
    check([x['group'] for x in ledger if x['windows']==rev]==[identity],'DEPLOYMENT_DRIFT')
    files=['review-q4.md','review-v41.md','source-review21.md','q4-41.md','v41-41.md','batch1.md',
           'catalogue.json','cpu-dev3.json','install-dev3.json','q4-41.json','v41-41.json','native-usage.md',
           rev+'-review.json','measurement-reuse.json','batch1.json','projection-review.tsv','projection-review.md','source-index21.json']
    for key in (rev+'-control',plain+'-review',(load or '')+'-review','vme1-review' if multi else ''):
        if key and (ROOT/(key+'.json')).exists():files.append(key+'.json')
    return dict(model=model,capacity=capacity,window=rev,archive=doc['archive'],build=wheel,linux=linux,
                scope='A2 TP2 real' if model=='q4' else 'A2 TP2 EP2 dummy',profile=doc['profiles'],
                restricted=doc['closed'],commands={k:sorted(v) for k,v in by_route.items()},
                missing_measurement=sorted(expected-measured),control=same,under_load=pressure,
                gates=[dict(index=i+1,name=k,complete=bool(ok)) for i,(k,ok) in enumerate(zip(GATES,checks))],
                evidence={k:sha((ROOT/k).read_bytes()) for k in files},
                complete=all(checks),site_elf=False,a3_hardware=False,qualification_granted=False)


def main():
    reports=[summarize('q4','n2','plainq2',8,'nload1'),summarize('v41','vn2','plainv2',1)]
    if (ROOT/'vm1-review.json').exists() and finished(receipt('vm1')):
        reports.append(summarize('v41','vm1','plainvm1',8))
    from join_admission21 import gates
    combined=dict(deployments=reports,published=False,qualification_granted=False)
    active=gates(GATES)
    if active:
        combined['admission21']=active
        for entry in active:
            print(entry['window'],[g['index'] for g in entry['gates'] if g['complete']])
    import join_contract22
    latest=join_contract22.gates(GATES)
    if latest:
        combined['contract22']=latest
        for entry in latest:
            print(entry['window'],[g['index'] for g in entry['gates'] if g['complete']])
    if (ROOT/'qt8-state-review.json').exists():
        from role_gates24 import reports as role_reports
        combined['roles24']=role_reports()
    (ROOT/'gates.json').write_bytes(pack(combined))
    for x in reports:
        print(x['window'],[g['index'] for g in x['gates'] if g['complete']],x['missing_measurement'])


if __name__=='__main__':main()
