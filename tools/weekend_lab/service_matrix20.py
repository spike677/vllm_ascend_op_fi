"""Join B.3, two frozen field baselines, installed contracts and per-window evidence."""
from collections import Counter
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from field_baseline19 import review_fact, LEVELS
from projection_review21 import judgment
from service_reuse20 import pair,can_correlate
from q4_preflight19 import O, D, sha, read, check
from q4_compare19 import pack
ROOT=D.parents[1]
sys.path.insert(0,str(ROOT))
from dcatpfi_tools.b3_public_names import service_public_names
from fault_injection.b3.catalogue import LIBRARY
from fault_injection.b3.generic_catalogue import MODES
from fault_injection.b3.service_catalogue import CONTRACTS,describe,PROJECTION,SERVICE_ONLY
from fault_injection.b3.service_profiles import Q4,V41

OUT=O/'service20'
GRADES={v:k for k,v in LEVELS.items()}


def catalog(build,folder,*,output='catalogue.json'):
    # The old catalogue is a reviewed input for replay. Never assign current
    # profile semantics to a wheel whose binding code has since changed.
    if build['sha256']=='7927a37d70666073fee89c797bf868ca55aa2eb0310f60b937d0495b5067ae32':
        src=OUT/'catalogue.json'
        check(sha(src.read_bytes())=='77a250d8313c4d99bd2c3d45f08c0e3d80d7d3ece9cc299e8bfaf19d55803355',
              'FROZEN_DEV3_CATALOGUE')
        frozen=read(src)
        check(frozen['build']==build['sha256'] and len(frozen['public'])==65,'CATALOGUE_ARTIFACT')
        with ZipFile(folder/build['wheel']) as z:
            check(all(sha(z.read(p))==h for p,h in frozen['installed_files'].items()),'FROZEN_SOURCE')
        return frozen['public']
    generic={'generic.'+k+'.'+v for k,modes in MODES.items() for v in modes}
    public=service_public_names()
    internal=[i for v in public.values() for i in v['internal_names']]
    check(len(internal)==len(set(internal))==len(LIBRARY)+len(generic)+len(SERVICE_ONLY) and
          set(internal)==set(LIBRARY)|generic|SERVICE_ONLY.keys(),'INTERNAL_ROUTES')
    check(len(public)==65+len(SERVICE_ONLY) and len(LIBRARY)==47 and len(generic)==20,'B3_COUNT')
    with ZipFile(folder/build['wheel']) as z:
        for part in ('fault_injection/b3/catalogue','fault_injection/b3/generic_catalogue',
                     'fault_injection/b3/service_catalogue','fault_injection/b3/service_profiles',
                     'dcatpfi_tools/b3_public_names'):
            check(z.read(part+'.py')==(ROOT/(part+'.py')).read_bytes(),'CATALOGUE_SOURCE')
        projection={name:sha(z.read(name)) for name in z.namelist()
                    if name.endswith('.py') and (name.startswith(('fault_injection/b3/service_',
                       'fault_injection/b3/quant_squeeze','dcatpfi_tools/service_')) or
                       name.endswith(('physical_storage_witness.py','primitives.py','storage.py')))}
    variants={}
    for name,v in public.items():
        source=v['internal_name']
        check(source in v['internal_names'],'MISSING_CANONICAL')
        item=dict(source=source,sources=v['internal_names'],source_rows=v['source_rows'],
                  legacy=[LIBRARY.get(n,dict(handler='generic',name=n)) for n in v['internal_names']])
        if source in SERVICE_ONLY:
            item.update(service_only=True,legacy=[])
        if source in CONTRACTS:
            contract=CONTRACTS[source]
            selected=describe(source)
            selected.pop('scope')
            if contract.role==PROJECTION:
                profiles={'q4':Q4.__dict__,'v41':V41.__dict__}
            else:
                # Actual site, ownership and dispatch come only from a matching group discovery.
                profiles={m:dict(role=contract.role.key,version=contract.role.version,
                                 method='fault_injection.b3.service_text.text_candidate',
                                 role_reader=contract.role.reader(m),site=None,requires_discovery=True)
                          for m in ('q4','v41')}
            if contract.role.key in ('expert_capacity','expert_routing'):
                for detail in profiles.values():
                    detail['method']='fault_injection.b3.service_moe.moe_candidate'
            if contract.role.key=='shared_gate':
                for detail in profiles.values():
                    detail['method']='fault_injection.b3.service_gate.gate_candidate'
            if contract.role.key=='sampler':
                for key,detail in profiles.items():
                    detail['method']='fault_injection.b3.service_sampling_site.candidate'
                    detail['contract']=describe(source,key)
            if contract.role.key=='projection_output':
                profiles['q4']['method']='fault_injection.b3.service_reduction_site.candidate'
                profiles['q4']['contract_name']=source
                profiles['v41']['method']='fault_injection.b3.service_nonfinite_shared.candidate'
                for key, detail in profiles.items():
                    detail['contract']=describe(source,key)
            if contract.role.key in ('attention_key_mass','image_patches'):
                visual=contract.role.key=='image_patches'
                adapter='service_visual_site' if visual else 'service_replay_site'
                check('fault_injection/b3/'+adapter+'.py' in projection,'ROLE_FACTORY_ABSENT')
                for key,detail in profiles.items():
                    detail.update(method='fault_injection.b3.'+adapter+'.candidate',
                                  contract_name=source,contract=describe(source,key))
                    if visual:
                        detail.update(requires_image=True,projection='conv3d' if key=='q4' else 'linear')
                        if key=='v41' and contract.mode in ('patch_truncate_fp16','patch_asymmetric'):
                            detail.update(method=None,restriction='PATCH_CONV_REQUIRED')
            if contract.role.key=='residual_destination':
                for key,detail in profiles.items():
                    detail.update(method='fault_injection.b3.service_destination_site.candidate',
                                  contract_name=source,contract=describe(source,key))
            if contract.role.key=='matmul_inputs':
                profiles['q4'].update(method='fault_injection.b3.service_reduction_site.candidate',
                                      contract_name=source,contract=describe(source,'q4'))
                if 'fault_injection/b3/service_matmul_v41.py' in projection:
                    profiles['v41'].update(method='fault_injection.b3.service_matmul_site.candidate',
                                           contract_name=source,contract=describe(source,'v41'))
                else:
                    profiles['v41'].update(method=None,restriction='RANGE_REDUCE_UNBOUND')
            if contract.role.key=='head_reduction':
                for detail in profiles.values():
                    detail['method']='fault_injection.b3.service_reduction_site.candidate'
            if contract.role.key=='vocabulary':
                for detail in profiles.values():
                    detail['method']='fault_injection.b3.service_vocabulary_site.candidate'
            if contract.role.key=='mlp_output':
                for detail in profiles.values():
                    detail['method']='fault_injection.b3.service_mlp.mlp_candidate'
            if contract.role.key=='main_cache':
                profiles['q4']['method']='fault_injection.b3.service_qsa_cache.cache_candidate'
                if 'fault_injection/b3/service_v41_cache.py' in projection:
                    deployed=describe(source,'v41')
                    deployed.pop('scope')
                    profiles['v41'].update(method='fault_injection.b3.service_v41_cache.joint_candidate',
                                           semantic=deployed)
                else:
                    profiles['v41'].update(method=None,restriction='MAIN_CACHE_ADAPTER_UNAVAILABLE')
            if contract.role.key=='alias':
                profiles['q4']['method']='fault_injection.b3.service_gdn.select_gdn'
                if 'fault_injection/b3/service_v41_alias.py' in projection:
                    profiles['v41']['method']='fault_injection.b3.service_v41_alias.alias_candidate'
                else:
                    profiles['v41'].update(method=None,restriction='ALIAS_ADAPTER_UNAVAILABLE')
            item.update(semantic=selected,profiles=profiles,
                        implementation=build['sha256'],status='development',qualification_granted=False)
        else:
            item.update(status='legacy-frozen',version='B.3',reason='未迁入本批，不输出到服务 CFE')
        variants[name]=item
    check({v['source'] for v in variants.values() if 'semantic' in v}==set(CONTRACTS),'SERVICE_NAMES')
    check(output!='catalogue.json','PROTECT_FROZEN_DEV3')
    (OUT/output).write_bytes(pack(dict(public=variants,installed_files=projection,build=build['sha256'])))
    return variants


def table(m,variants,build,development):
    prior = read(O/'upgrade19'/(m+'-baseline.json'))
    check(sha((O/'field18'/prior['name']).read_bytes())==prior['sha256'],'BASELINE')
    facts=read(O/('active41-'+m+'.json'))['rows']
    lines=['# '+('Qwen4' if m=='q4' else 'DeepSeek V4.1')+' · 41 行复核','',
           '最新双入口结果见[当前判据和各批实测回执](#当前判据和各批实测回执)。前面的历史快照保留当时的待迁移和未测记录。','',
           '开发证据来自 '+prior['tag']+' 对应的现场验证驱动和蓝区实测。机理和效果均绑定原版本。'
           '专项列对应已安装的 .dev2026121501 与专用启动器。原生列对应 .dev2026121503 的 vllm serve 和独立控制通道。真实 ELF、A3 设备和闭源路径待现场验证。'
           '专项机理仅对应[已逐项审查的原件](projection-review.md)。逐行原文、时机、消费者、差异及 SHA 见 [JSON]('+m+'-41.json)。','',
           '|库行|旧包注入|旧包机理|范围|旧包效果|主线接线|专项 dcat 与 CFE|原生 dcat 与 CFE|专项机理及效果|配置及现场|',
           '|---:|---|---|---|---|---|---|---|---|---|']
    results=[]
    for i,(old,a) in enumerate(zip(prior['rows'],facts),1):
        check(a['row']==old['row']==i,'ORDER')
        receipt=review_fact(m,a,a.get('field_validation'),old['version'],prior['sha256'])
        grade=GRADES.get(receipt['grade'] if receipt else None,'证据不足')
        scope='A2 TP2 真实权重' if m=='q4' else 'A2 TP2 EP2 小样'
        status='已验证' if receipt else ('旧包待核' if old['version'] else '未入包')
        calc=a['calculation']
        items=[]
        for public,v in variants.items():
            if v.get('semantic',{}).get('row')!=i:continue
            spec=v['semantic']
            role=v['profiles'][m]
            test=service_result(m,public,development,False)
            native=service_result(m,public,build,True)
            eligible=can_correlate(test,native)
            multi=None
            if m=='v41':
                run=service_result(m,public,build,True,multi=True)
                measure=service_result(m,public,build,True,multi=True,observation=True)
                multi=dict(evidence=run,measurement=measure,mechanism=judgment(m,public,spec,measure),
                           reuse=can_correlate(measure,run),registration=False)
            items.append(dict(public=public,contract=spec,role=role,implementation=v['implementation'],
                              evidence=test,mechanism=judgment(m,public,spec,test),native_serve=native,multi_sample=multi,
                              registration=False,site='待现场',reuse=eligible,
                              reason=('仅关联同一部署与契约的量化配对测量。原生入口独立复验，见 measurement-reuse.json'
                                      if eligible else '缺同部署、同契约和同站点的双份回执')))
        changed='E'+str(receipt['effect']) if receipt else '—'
        same=[v['public'] for v in items]
        result=' / '.join(v['evidence']['status'] for v in items) or '未测'
        settled=' / '.join(v['native_serve']['status'] for v in items) or '未迁入'
        if m=='v41' and items:
            settled='容量 1 '+settled+'。容量 8 '+' / '.join(v['multi_sample']['evidence']['status'] for v in items)
        finding=' / '.join(v['mechanism']['level']+' · '+v['mechanism']['effect'] for v in items) or '—'
        reason=old['excluded'] or calc.get('difference') or a['gap']
        if not items and old['experimental_entry']:reason='下一迁移批次。'+(reason or '')
        results.append(dict(row=i,original=old['original'],requirement=calc['requirement'],
                   criteria=calc['criteria'],change=calc['modified'],timing=calc['timing'],
                   consumer=calc['consumer'],difference=calc['difference'],legacy_version=old['version'],
                   legacy_receipt=receipt,legacy_injection=status,mechanism=grade,effect=changed,
                   historical_reproduction=False,verification=old['blue_scope'],reason=reason,
                   original_entry=old['stages'],deployment=old['validation_profile'],
                   original_recovery=old['recovery'],checks=old['checks'],product=items,
                   development_injection=a['injection_proven'],development_recovery=a['recovery_proven'],
                   field_validation=None,qualification_granted=False))
        config=('双卡测试配置' if m=='q4' else '独立小样') if items else '—'
        lines.append(f"|{i}|{status}|{grade}|{scope if receipt else '—'}|{changed}|"
                     +('、'.join(same) or '待迁移' if old['experimental_entry'] or same else '—')+
                     f'|{result}|{settled}|{finding}|{config}，现场待核|')
    check(len(results)==41,'ROWS')
    (OUT/(m+'-41.md')).write_bytes(('\n'.join(lines)+'\n').encode())
    (OUT/(m+'-41.json')).write_bytes(pack(dict(source=prior['sha256'],tag=prior['tag'],rows=results)))
    print(m,Counter(x['mechanism'] for x in results if x['legacy_receipt']))


def service_result(model,public,build,native,*,multi=False,observation=False):
    records=[]
    restricted=[]
    for path in sorted(OUT.glob('*-review.json')):
        doc=read(path)
        if not doc.get('profiles') or doc['build']['sha256']!=build['sha256']:continue
        if doc['profiles'][0].get('profile','').split('-')[0]!=model:continue
        if model=='v41' and any(r['capacity']!=(8 if multi else 1) for r in doc['profiles']):continue
        if 'SERVICE_SINGLE_SEQUENCE' in doc.get('closed',{}).get(public,''):
            restricted.append(path.name)
        for item in doc.get('validated',[]):
            if bool(item.get('native_serve'))!=native or bool(item.get('measured_native'))!=observation:continue
            if item['public']==public and item['mode'] in ('dcat','cfe'):
                records.append(dict(file=path.name,sha256=sha(path.read_bytes()),image=doc['device']['image'],
                                    profiles=doc['profiles'],model_identity=doc['model'],**item))
    modes={r['mode'] for r in records if r['passed']}
    if 'dcat' in modes:
        status='已通过' if 'cfe' in modes else 'dcat 通过，CFE 待核'
    elif records:status='未通过或待补证'
    else:status='待实测'
    if any(r.get('reassessed') and r['passed'] for r in records):
        status+='（状态复核，保留首错）'
    if restricted and not modes:status='单序列受限，多请求待验'
    return dict(status=status,evidence=records,real_elf=False,restrictions=restricted,
                implementation=build['sha256'],passed=sorted(modes))


def main(folder,previous):
    matching=pair(previous,folder)
    (OUT/'measurement-reuse.json').write_bytes(pack(matching))
    build=read(folder/'build.json')
    development=read(previous/'build.json')
    check(sha((folder/build['wheel']).read_bytes())==build['sha256'],'WHEEL')
    variants=catalog(build,folder)
    for m in ('q4','v41'):
        table(m,variants,build,development)
    from source_review21 import add_to_tables
    add_to_tables()
    from join_admission21 import attach
    from impact22 import add_review
    import join_contract22
    import role_export24
    for model in ('q4','v41'):
        attach(model)
        add_review(model)
        join_contract22.attach(model)
        role_export24.attach(model)


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
