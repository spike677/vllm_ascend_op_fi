"""Correlate isolated S3 measurements to formal installed routes. No qualification decisions."""
import copy
import json
from zipfile import ZipFile
from pathlib import Path
import sys

from q4_compare19 import pack
from q4_preflight19 import check, sha, read
from service_review20 import OUTPUT, read_archive
from service_audit20 import validate_archive
from service_trial21 import REPLAY_OUTPUT_WHEEL, OUTPUT_BUILDS, ROLE_WHEEL, ROLE_BUILDS, SWA_WHEEL, ALIAS_WHEEL, CACHE_WHEEL, JOINT_WHEEL, KEY_WHEEL, MLP_WHEEL, MOE_WHEEL, TAIL_WHEEL, REPLAY_WHEEL, GATE_WHEEL, VOCAB_WHEEL, ORDER_WHEEL, OUTPUT_WHEEL, SAMPLING_WHEEL, RANGE_WHEEL, RANGE_V41_WHEEL, RANGE_BUILDS, DESTINATION_WHEEL, MASS_WHEEL, attention_checks, sampling_checks, reduction_checks, output_checks, range_checks


def load(tag,measure):
    raw,hashes,proof=read_archive(Path('.codex-tmp/dcat-blue-1215-service-'+tag))
    def get(name):
        return json.loads(raw['device/'+name+'.json'])
    info=read(OUTPUT/(tag+'-review.json'))
    scope=read(OUTPUT/(tag+'-scope.json'))
    check(proof['archive']==info['archive'] and proof['guard_ended'] and
          info['build']['sha256']==scope['artifact'] in ROLE_BUILDS and
          info['listener']['measure']==scope['measures_enabled']==measure and
          info['release']['removed'] and info['release']['exit']==0 and
          info['no_process_after']==[2,5] and not info['qualification_granted'],'PROFILE')
    check(not scope['unavailable'] and scope['verified_routes']==scope['route_count']
          ==len(info['validated']) and not scope['real_elf'],'SCOPE')
    for path,digest in scope['sha256'].items():
        check(hashes['device/'+path+'.json']==digest,'SCOPE_SHA')
    validate_archive(raw,get,hashes,proof)
    check(proof['validated']==info['validated'] and proof['profiles']==info['profiles'],'AUDIT_REPLAY')
    roles={}
    for row in info['validated']:
        check(row['audit'] and row['recovered'] and row['passed'] and row['native_serve']
              and row['measured_native']==measure and not row['real_elf'],'FORMAL_PROOF')
        folder='attempt-0/'+row['primitive']+'-'+row['mode']+'/'
        out=get(folder+'result')
        check(row['public']==out['public'] and not out['qualification_granted'],'NAME')
        view=get(folder+'query-3')
        recipe=view['ranks'][0]['value']['recipe']
        check(all(v['value']['recipe']==recipe for v in view['ranks']),'RECIPE')
        discovery=get('initial')['sites'][recipe['name']]['discovery']
        dispatch={r:{k:v for k,v in x.items() if k not in ('witness','permit')} for r,x in discovery.items()}
        counts={str(v['rank']):v['value']['report']['attempts'] for v in view['ranks']}
        if recipe.get('role')=='shared_gate':
            from service_trial21 import gate_wave
            result=gate_wave({x['rank']:x['value']['report'] for x in view['ranks']},
                             {0:{},1:{}},micro=scope['profile']['model']=='v41')
            check(result['verified'],'GATE_NO_WRITES')
        remote=recipe.get('role')=='expert_capacity' and scope['profile']['model']=='v41'
        sampling=recipe.get('role')=='sampler'
        if sampling:
            checker=sampling_checks()
            micro=scope['profile']['model']=='v41'
            check(scope['artifact']==SAMPLING_WHEEL and row['public']==checker.PUBLIC
                  and checker.recipe_check(recipe)==micro,'SAMPLER_ARTIFACT')
            checker.site_check(discovery,micro)
            reports={v['rank']:v['value']['report'] for v in view['ranks']}
            randomized=sum(checker.request(get(folder+'work-'+str(i))) for i in range(4))
            sample_result=checker.wave(reports,{0:{},1:{}},micro=micro,random=randomized)
        proxy=recipe.get('role')=='projection_output'
        if proxy:
            checker=output_checks()
            micro=scope['profile']['model']=='v41'
            check(scope['artifact'] in OUTPUT_BUILDS and row['public']==checker.PUBLIC
                  and checker.recipe_check(recipe)==micro,'OUTPUT_ARTIFACT')
            checker.site_check(discovery,micro)
            reports={v['rank']:v['value']['report'] for v in view['ranks']}
            conclusion=checker.wave(reports,{0:{},1:{}},micro=micro)
        reduction=recipe.get('role')=='head_reduction'
        if reduction:
            checker=reduction_checks()
            micro=scope['profile']['model']=='v41'
            check(scope['artifact']==ORDER_WHEEL and row['public']==checker.PUBLIC,'ORDER_ARTIFACT')
            checker.recipe_check(recipe)
            checker.site_check(discovery,micro)
            reports={v['rank']:v['value']['report'] for v in view['ranks']}
            conclusion=checker.wave(reports,{0:{},1:{}},micro=micro)
        cancellation=recipe.get('role')=='matmul_inputs'
        if cancellation:
            micro=scope['profile']['model']=='v41'
            checker=range_checks(micro)
            check(scope['artifact']==(RANGE_V41_WHEEL if micro else RANGE_WHEEL) and row['public']==checker.PUBLIC,'RANGE_ARTIFACT')
            checker.recipe_check(recipe)
            checker.site_check(discovery,micro)
            reports={v['rank']:v['value']['report'] for v in view['ranks']}
            conclusion=checker.wave(reports,{0:{},1:{}},micro=micro)
        attention=recipe.get('role') in ('residual_destination','attention_key_mass')
        if attention:
            checker=attention_checks(recipe['role'])
            destination=recipe['role']=='residual_destination'
            micro=scope['profile']['model']=='v41'
            check(scope['artifact']==(DESTINATION_WHEEL if destination else MASS_WHEEL) and row['public']==checker.PUBLIC and
                  checker.recipe_check(recipe)==micro,'ATTENTION_ARTIFACT')
            checker.site_check(discovery,micro,permit=get('initial')['sites'][recipe['name']]['permit'])
            reports={v['rank']:v['value']['report'] for v in view['ranks']}
            conclusion=checker.wave(reports,{0:{},1:{}},micro=micro)
        if proxy or reduction or cancellation or attention:
            by_rank=conclusion['by_rank']
            check(set(by_rank)=={0,1} and all(type(r) is int for r in by_rank),'TP2_READER_GROUP')
            conclusion['by_rank']={str(rank):by_rank[rank] for rank in (0,1)}
        vocabulary=recipe.get('role')=='vocabulary'
        if vocabulary:
            from vocabulary_trial75 import wave,recipe_check,site_check
            micro=scope['profile']['model']=='v41'
            check(scope['artifact']==VOCAB_WHEEL,'VOCAB_ARTIFACT')
            recipe_check(recipe)
            site_check(discovery,micro)
            reports={v['rank']:v['value']['report'] for v in view['ranks']}
            result=wave(reports,{0:{},1:{}},micro=micro)
            check(result['verified'] and reports[0]['vocabulary']['patch']['source']==
                  dispatch['0']['operands']['weight']['sha256'],'VOCAB_SOURCE_SEAL')
        if recipe.get('role') in ('expert_capacity','expert_routing'):
            from moe_review50 import group_wave
            joined,_=group_wave(view['ranks'],{0:{},1:{}},recipe['role'],scope['profile']['model']=='v41')
            check(joined['verified'],'MOE_NO_WRITES')
        check(set(counts)==set(dispatch) and all((c['hits']>0 or remote or (vocabulary and rank=='1')) and c['attempts']==c['consumed']>0
              and not c['failed'] for rank,c in counts.items()),'CONSUMED')
        item=roles.setdefault(row['public'],dict(recipe=recipe,dispatch=dispatch,routes={}))
        check(recipe==item['recipe'] and dispatch==item['dispatch'] and row['mode'] not in item['routes'],'SITE')
        prompts=sha(pack([get(folder+k)['prompts'] for k in ('base','work-0','work-1','work-2','work-3','restored')]))
        check(item.setdefault('inputs',prompts)==prompts,'INPUT')
        item['routes'][row['mode']]=dict(counts=counts,token_change=row['changed_tokens'],
            text_change=row['changed_text'],off_change=row['off_token_difference'],recovery=row['recovery_result'],
            audit=row['audit'],proof=hashes['device/'+folder+'result.json'],
            query=hashes['device/'+folder+'query-3.json'])
        if scope['artifact']==CACHE_WHEEL or (scope['artifact'] in (KEY_WHEEL,TAIL_WHEEL) and scope['profile']['model']=='q4'):
            item['routes'][row['mode']]['main_cache']={str(v['rank']):
                {k:v['value']['report'][k] for k in ('cache','main_writes','gbsa','batches')}
                for v in view['ranks']}
        if sampling:
            item['routes'][row['mode']]['sampling']=sample_result
        if proxy:
            item['routes'][row['mode']]['nonfinite']=conclusion
        if attention:
            item['routes'][row['mode']]['destination' if destination else 'key_mass']=conclusion
        if cancellation:
            item['routes'][row['mode']]['cancellation']=conclusion
        if reduction:
            item['routes'][row['mode']]['reduction']=conclusion
        if vocabulary:
            item['routes'][row['mode']]['vocabulary']={str(i):r['vocabulary'] for i,r in reports.items()}
        if recipe.get('role')=='shared_gate':
            item['routes'][row['mode']]['gate_rows']={str(r):facts for r,facts in result['by_rank'].items()}
        if scope['artifact'] in (MOE_WHEEL,REPLAY_WHEEL):
            from moe_review50 import domain_counts
            item['routes'][row['mode']]['logical_dispatch']=domain_counts(
                [get(folder+'query-'+str(i))['ranks'] for i in range(4)],
                recipe['role'],scope['profile']['model']=='v41')
            item['routes'][row['mode']]['routing']={str(v['rank']):v['value']['report']['routing']
                                                   for v in view['ranks']}
        if scope['artifact']==ALIAS_WHEEL:
            item['routes'][row['mode']]['readback']={str(v['rank']):v['value']['report']['readback']
                                                      for v in view['ranks']}
        if scope['artifact']==JOINT_WHEEL or (scope['artifact'] in (KEY_WHEEL,TAIL_WHEEL) and scope['profile']['model']=='v41'):
            item['routes'][row['mode']]['swa']={str(v['rank']):
                {k:v['value']['report'][k] for k in ('swa_band','batches','joint_cache')
                 if k in v['value']['report']} for v in view['ranks']}
        if scope['artifact']==SWA_WHEEL:
            from role_review24 import checked_band
            item['routes'][row['mode']]['band']={str(v['rank']):checked_band(v['value']['report'])
                                                  for v in view['ranks']}
        if measure:
            item['sample_by_rank']={str(x['rank']):x['metrics'] for x in row['ranks']}
            check(all(item['sample_by_rank'].values()),'MISSING_WITNESS')
            if sampling:
                a,b=(item['sample_by_rank'][str(i)] for i in (0,1))
                check(a.keys()==b.keys() and all(a[k][f]==b[k][f] for k in a
                      for f in ('step','valid','selected','changed','data','operand','chosen')),
                      'SAMPLER_RANK_DIVERGENCE')
            if proxy:
                checker.cross_samples(item['sample_by_rank'],reports,micro)
            if attention:
                checker.cross_samples(item['sample_by_rank'])
            if cancellation:
                checker.cross_samples(item['sample_by_rank'],reports)
            if reduction:
                a,b=(item['sample_by_rank'][str(i)] for i in (0,1))
                check(a.keys()==b.keys() and all(a[k][f]==b[k][f] for k in a
                      for f in ('valid','rows','hidden','groups','dtype')), 'ORDER_REFERENCE_ROWS')
                for i,samples in enumerate((a,b)):
                    width=reports[i]['reduction']['partition']['weight_rows']
                    for f in samples.values():
                        check(checker.sample_check(f,width)==f['comparison'],'ORDER_FOLDS')
            if vocabulary:
                a,b=(item['sample_by_rank'][str(i)] for i in (0,1))
                check(a.keys()==b.keys() and all(
                    a[k][f]==b[k][f] for k in a
                    for f in ('rows','valid','selected','columns','tokens','hidden')),
                    'VOCAB_SAMPLE_AGREEMENT')
    identity=get('initial')['identity']
    stable=[{k:v for k,v in x.items() if k not in ('boot','pid','measure')} for x in identity]
    environment=dict(image=info['device']['image'],model=info['model'],wheel=info['build']['sha256'],
                     install=info['installed'],argv=get('identity')['entry'],workers=stable)
    trace={}
    if measure and info['profiles'][0]['profile']=='q4-tp2':
        for rank in identity:
            key=str(rank['rank'])
            root='device/logits-rank-'+key+'/'
            entries=[json.loads(s) for s in raw[root+'index.jsonl'].splitlines()]
            check(len(entries)>0 and len(entries)==sum(k.startswith(root) and k.endswith('.bin')
                                                        for k in hashes),'TRACE_FILES')
            for n,v in enumerate(entries,1):
                check(v['step']==n and v['sha256']==hashes[root+f'{n:05d}.bin']
                      and len(v['shape'])==2 and all(i>0 for i in v['shape']),'TRACE_HASH')
            last=get('last-state')
            final=last['folder']+'/idle'
            check(last['proof']['idle']==hashes['device/'+final+'.json'],'FINAL_AUDIT')
            finals=[r['value']['trace'] for r in get(final)['ranks'] if str(r['rank'])==key]
            check(len(finals)==1 and finals[0]['calls']==len(entries) and not finals[0]['failed']
                  and finals[0]['dropped']==0,'TRACE_END')
            trace[key]=dict(index=hashes[root+'index.jsonl'],calls=len(entries),
                            total_rows=sum(x['shape'][0] for x in entries),
                            widths=sorted({x['shape'][1] for x in entries}),
                            dtypes=sorted({x['dtype'] for x in entries}))
    return environment,roles,info['archive'],trace


def expected_environment(env, extra):
    expected=copy.deepcopy(env)
    for worker in expected['workers']:
        actual=worker['software']['loaded']
        check(not actual.keys() & extra.keys(),'OBSERVER_IN_FORMAL')
        actual.update(extra)
    return expected


def compare_rotary_capacity(row,other,env,archive,source):
    # Only a reviewed pair of boots may correlate SWA observations. No change to
    # the runtime discovery, page/offset checks, grants, or deployment identity.
    check(env['wheel'] in ROLE_BUILDS,'SWA_ARTIFACT')
    joint=env['wheel'] in (KEY_WHEEL,TAIL_WHEEL)
    review=read(OUTPUT/('vt41-pool.json' if env['wheel']==TAIL_WHEEL else
                        'swa-pool43.json' if joint else
                        'swa-pool24.json' if env['wheel']==ROLE_WHEEL else 'swa-pool28.json'))
    found=[x for x in review['pairs'] if x['formal_archive']==archive
             and x['measurement_archive']==source]
    check(len(found)==1,'BINDING_DRIFT')
    record=found[0]
    recipe=row['recipe']
    if joint:
        expected=record['methods'].get(recipe['name'])
        check(expected and recipe['semantic_version']==expected[2] and recipe==other['recipe']
              and recipe['role'] in ('alias','main_cache'),'JOINT_REVIEW')
        adapter,method=expected[:2]
    else:
        check(recipe['name']==record['source'],'SWA_SOURCE')
        adapter,method='rotary.1','V41Rotary'
    check(env['wheel']==review['wheel'] in ROLE_BUILDS and env['image']==review['image']
          and recipe['consumer']=='npu_sparse_flash_mla'
          and recipe['adapter_version']==adapter and recipe['scope']=='language_model.model.layers.0.self_attn'
          and not record['transfer_physical_slots'] and not record['qualification_granted'],'SWA_SCOPE')
    left,right=row['dispatch'],other['dispatch']
    check(left.keys()==right.keys()==other['sample_by_rank'].keys()=={'0','1'},'SWA_RANKS')
    check(len(env['workers'])==2 and all(
            w['runtime']['max_model_len']==w['runtime']['max_batched_tokens']==record['limit']
            and w['runtime']['capacity']==8 and w['runtime']['runner']=='v1'
            and not any(w['runtime'][k] for k in ('prefix','external_kv','speculative','asynchronous'))
            for w in env['workers']),'SWA_CONFIG')
    facts={}
    for r in sorted(left):
        original,measured=left[r],right[r]
        a,b=(x['replica']['geometry'] for x in (original,measured))
        check(a==[record['formal_pages'],128,1,512] and b==[record['measured_pages'],128,1,512]
              and a[0]!=b[0] and min(a[0],b[0])>8*((record['limit']+127)//128)
              and original['method']==method and original['replica']['dtype']=='torch.bfloat16'
              and original['dispatch']['sources']['vllm_ascend.attention.dsa_v41']==review['dsa']
              and dict(original,replica=dict(original['replica'],geometry=b))==measured,'SWA_IDENTITY')
        samples=other['sample_by_rank'][r]
        if joint:
            from joint_review36 import pool_evidence
            facts[r]=pool_evidence(recipe,row['routes'],other['routes'],r,samples,a,b,record['limit'])
            continue
        check(samples and all(s['geometry']==b and s['reader']==recipe['consumer'] and
              s['mapping'] and s['overlap']==original['dispatch']['overlap'] and
              len(s['cache_read'])==64 for s in samples.values()),'SWA_RECORDED_SHAPE')
        points=[coord for sample in samples.values() for coord in sample['mapping']]
        check(all(0<=pos<record['limit'] and 0<page<b[0] and offset==pos%128
                  for pos,_,page,offset in points),'SWA_POOL_WITNESS')
        facts[r]=dict(formal_geometry=a,measured_geometry=b,measured_samples=len(points),
                      measured_page_min=min(x[2] for x in points),measured_page_max=max(x[2] for x in points))
    return dict(comparison='logical_role_only',formal_and_measurement_identical=False,
                review_sha256=sha(pack(record)),measurement_dispatch=right,geometry=facts,
                transfer_physical_slots=False)


def join(formal,measured):
    env,actual,archive,_=load(formal,False)
    menv,details,source,trace=load(measured,True)
    extra={}
    if trace:
        observer='fault_injection/b3/service_logits.py'
        wheel=Path('.codex-tmp/dcat-blue-1215-service-'+measured)/'in'
        file=wheel/read(wheel/'build.json')['wheel']
        check(sha(file.read_bytes())==env['wheel']==menv['wheel'] and env['wheel'] in (ROLE_WHEEL,ALIAS_WHEEL,CACHE_WHEEL,KEY_WHEEL,MLP_WHEEL,MOE_WHEEL,TAIL_WHEEL,GATE_WHEEL,VOCAB_WHEEL,ORDER_WHEEL,OUTPUT_WHEEL,SAMPLING_WHEEL,REPLAY_OUTPUT_WHEEL,DESTINATION_WHEEL,MASS_WHEEL,*RANGE_BUILDS),'MEASUREMENT_WHEEL')
        with ZipFile(file) as z:
            check(z.namelist().count(observer)==1,'OBSERVER_COUNT')
            extra={observer:sha(z.read(observer))}
    check(expected_environment(env,extra)==menv,'ENVIRONMENT_DRIFT')
    check(actual.keys()==details.keys(),'PUBLIC_SET')
    for name,row in actual.items():
        other=details[name]
        check(all(row[k]==other[k] for k in ('recipe','inputs')),'BINDING_DRIFT')
        if row['dispatch']!=other['dispatch']:
            row['comparison']=compare_rotary_capacity(row,other,env,archive,source)
        check({'dcat','cfe'}<=row['routes'].keys() and other['routes'].keys()=={'dcat'},'ROUTES')
        row['measurement']=other['routes']['dcat']
        row['samples']=other['sample_by_rank']
    if env['wheel'] in (MOE_WHEEL,REPLAY_WHEEL):
        from moe_review50 import compare_first
        actual['moe.router_round']['selection_control']=compare_first(actual)
    return dict(formal=formal,formal_archive=archive,measured=measured,measurement_archive=source,
                image=env['image'],model=env['model'],install=env['install'],artifact=env['wheel'],
                environment_sha256=sha(pack(env)),measurement_environment_sha256=sha(pack(menv)),
                measurement_only=extra,variants=actual,measured_logits=trace,
                real_elf=False,qualification_granted=False)


if __name__=='__main__':
    doc=join(*sys.argv[1:3])
    (OUTPUT/(doc['formal']+'-join.json')).write_bytes(pack(doc))
    if doc['artifact'] in RANGE_BUILDS:
        (OUTPUT/(doc['formal']+'-range.json')).write_bytes(pack(range_checks(doc['artifact']==RANGE_V41_WHEEL).report(doc)))
    if doc['artifact']==ORDER_WHEEL:
        checker=reduction_checks()
        comparison=checker.report(doc)
        (OUTPUT/(doc['formal']+'-reduction.json')).write_bytes(pack(comparison))
        (OUTPUT/(doc['formal']+'-reduction.md')).write_bytes(checker.markdown(comparison).encode())
    print(doc['formal'],list(doc['variants']),doc['measured_logits'])
