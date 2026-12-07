"""Offline observation coverage. Never creates live bindings or qualifications.

Compare only fields actually present in sealed readonly evidence. Missing
control/write/recovery evidence remains explicit even when observed schemas
match. A keyword selector identifies evidence to inspect, not an allowlist.
"""
import argparse
import collections
import hashlib
import json
import pathlib
import tarfile
import tempfile

from fault_injection.b3.entry_contract_catalog import REGISTRY
from fault_injection.b3.contract_dataflow import DataflowIndex
from fault_injection.b3.module_contracts import RULES
from fault_injection.b3.environment import fingerprint

SELECTORS={
    'C03':('gated_delta','gdn'), 'C04':('npu_dynamic_quant','npu_quant_matmul'),
    'C05':('npu_dynamic_quant','npu_quant_matmul'), 'C06':('prepare_input_for_overlap',),
    'C07':('npu_quant_matmul',), 'C08':('aten::mm','aten::addmm'),
    'C09':('softmax','argmax','multinomial'), 'C10':('convolution','conv3d'),
    'C11':('npu_fusion_attention',), 'C12':('npu_fused_infer_attention',),
    'C13':('rotary',), 'C14':('rotary',), 'C15':(),
    'C16':('reshape_and_cache',), 'C17':(), 'C18':('npu_fused_infer_attention',),
    'C19':('paged_attention',), 'C20':(), 'C21':(),
    'C22':('aten::div','exponential_'), 'C23':(), 'C24':('vllm::all_reduce',),
    'C25':(), 'C26':(), 'C27':(), 'C28':(), 'C29':('npu_fused_infer_attention',),
    'C30':(), 'C31':(), 'C32':(), 'C33':(), 'C34':(), 'C35':(),
    'C37':(), 'C38':(),
}


def read(path):return json.loads(path.read_bytes())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_root(root):
    root=pathlib.Path(root).resolve()
    manifests=list(root.rglob('SHA256SUMS.json'))
    if not manifests:raise ValueError('SURVEY_RAW_MANIFEST_REQUIRED')
    sealed=set()
    for path in manifests:
        for name,digest in read(path).items():
            target=(path.parent/name).resolve()
            if not target.is_relative_to(root) or sha(target)!=digest:raise ValueError('SURVEY_RAW_SHA:'+name)
            sealed.add(target)
    candidates=[p for p in root.rglob('capture-page-*.json')]
    parents={p.parent for p in candidates}
    if len(parents)!=1:raise ValueError('ONE_REQUEST_CAPTURE_REQUIRED')
    capture=next(iter(parents))
    files=sorted(capture.glob('capture-page-*.json'));pages=collections.defaultdict(list)
    for path in files:
        if path.resolve() not in sealed:raise ValueError('SURVEY_UNSEALED_CAPTURE')
        packet=read(path)
        for page in packet['ranks']:
            # Unequal ranks can produce repeated terminal empty pages. They
            # do not supply more evidence and are excluded from concatenation.
            if page['events']:pages[page['rank']].append(page)
    survey_files=[capture/'survey.json',capture/'survey-before.json']
    survey_path=next((p for p in survey_files if p.exists()),None)
    if survey_path is None:raise ValueError('SURVEY_METADATA_REQUIRED')
    if survey_path.resolve() not in sealed:raise ValueError('SURVEY_UNSEALED_METADATA')
    survey=read(survey_path)
    members=survey['members']
    if not members or len(set(members))!=len(members):raise ValueError('SURVEY_MEMBER_SET')
    if sorted(row['rank'] for row in survey['ranks'])!=sorted(members):raise ValueError('SURVEY_METADATA_RANK_SET')
    if sorted(pages)!=sorted(survey['members']):raise ValueError('SURVEY_RANK_SET')
    indices={rank:DataflowIndex(value,RULES) for rank,value in pages.items()}
    for row in survey['ranks']:
        if row['sha256']!=fingerprint({k:v for k,v in row.items() if k!='sha256'}):raise ValueError('SURVEY_RANK_SHA')
    return dict(root=root,capture=capture,survey=survey,indices=indices,
                manifests={p.relative_to(root).as_posix():sha(p) for p in manifests})


def module_proofs(data,role_sites):
    targets={site for sites in role_sites.values() for site in sites};rows=[]
    for rank,index in data['indices'].items():
        counts=collections.Counter();failures=[];reads=set()
        for event in index.events:
            if event['kind']!='module_output' or event['site'] not in targets:continue
            notices=index.frames[event['frame']].get('scheduler_notices',[])
            output=event.get('outputs',[])
            if (len(notices)!=1 or not notices[0] or not output or len(output[0]['shape'])!=2 or
                output[0]['shape'][0]!=sum(notices[0].values())):
                failures.append(dict(site=event['site'],reason='VALID_ROWS_OR_RETURN_UNPROVEN'));continue
            counts[event['site']]+=1
            joined=index.consumers(event['sequence'],stop_at_first_numeric=True)
            if joined['status']!='OBSERVED':failures.append(dict(site=event['site'],reason='NUMERIC_JOIN_UNPROVEN',details=joined['blockers']))
            else:reads.add(joined['consumers'][0]['consumer']['schema'])
        rows.append(dict(rank=rank,targets=len(targets),observed_sites=len(counts),
            missing_sites=sorted(targets-set(counts)),failures=failures,numeric_schemas=sorted(reads),
            complete=not failures and set(counts)==targets))
    return rows


def assess(reference,target,role_sites):
    if not role_sites or not all(role_sites.values()):raise ValueError('REFERENCE_TARGETS_EMPTY')
    results={};proofs=module_proofs(target,role_sites);reference_proofs=module_proofs(reference,role_sites)
    for cid,contract in sorted(REGISTRY['contracts'].items()):
        scopes=[];differences=[];seen=False
        if cid in ('C01','C02'):
            seen=any(row['observed_sites'] for row in proofs)
            for row in proofs:
                if row['missing_sites'] or row['failures']:differences.append(row)
            scopes=['actual module returns','scheduled valid rows']+(['first numeric consumer with full schema'] if cid=='C02' else [])
            if cid=='C01':
                reference_ranks={r['rank']:r for r in reference['survey']['ranks']}
                targets={site for paths in role_sites.values() for site in paths}
                for row in target['survey']['ranks']:
                    prior=reference_ranks.get(row['rank'])
                    if prior is None:
                        differences.append(dict(rank=row['rank'],reason='NO_MATCHING_REFERENCE_RANK'));continue
                    old={m['path']:m for m in prior['model_capabilities']['modules']}
                    new={m['path']:m for m in row['model_capabilities']['modules']}
                    changes=[dict(site=site,old_type=old.get(site,{}).get('type'),new_type=new.get(site,{}).get('type'))
                             for site in sorted(targets) if site not in old or site not in new or old[site]['type']!=new[site]['type']]
                    if changes:differences.append(dict(rank=row['rank'],module_type_changes=changes))
        elif cid=='C36':
            scopes=['execute/sample boundary and stored request rows; no host control protocol']
            for rank,index in target['indices'].items():
                frames=list(index.frames.values());seen|=bool(frames)
                unknown=[f['frame'] for f in frames if f.get('rows',{}).get('status')!='OBSERVED']
                if unknown:differences.append(dict(rank=rank,request_rows_unproven=unknown))
        else:
            selectors=SELECTORS.get(cid,())
            old={e['schema'] for index in reference['indices'].values() for e in index.events
                 if e['kind']=='operator' and any(s in e['name'] for s in selectors)}
            rank_counts={}
            for rank,index in target['indices'].items():
                calls=[e for e in index.events if e['kind']=='operator' and any(s in e['name'] for s in selectors)]
                rank_counts[rank]=len(calls)
                seen|=bool(calls)
                schemas={e['schema'] for e in calls}
                if schemas-old:differences.append(dict(rank=rank,new_or_changed_schemas=sorted(schemas-old)))
                if calls and old-schemas:differences.append(dict(rank=rank,reference_schemas_not_observed=sorted(old-schemas)))
            if seen and any(n==0 for n in rank_counts.values()):
                differences.append(dict(ranks_without_observation=[r for r,n in rank_counts.items() if n==0]))
            scopes=['observed full operator schemas only'] if selectors else []
        state='未走到' if not seen else '有差异' if differences else '一致'
        results[cid]=dict(title=contract['title'],observation=state,compared_fields=scopes,differences=differences,
            full_contract_proven=False,missing_evidence=(['live all-rank binding','fault consumption and exact recovery'] if seen
            else ['this readonly request did not execute the required boundary/protocol']),binding_granted=False)
        if cid in ('C04','C05','C06','C07'):
            results[cid]['missing_evidence']+=['scheme.apply / Prepared producer boundaries and actual scalar options absent from kit-a4']
    comparable=(all(r['complete'] for r in proofs) and all(r['complete'] for r in reference_proofs)
                and results['C01']['observation']=='一致' and results['C02']['observation']=='一致')
    names={}
    for public in sorted({r['public_name'] for r in REGISTRY['recipes'].values()}):
        definitions=[r for r in REGISTRY['recipes'].values() if r['public_name']==public]
        first_group=all('C01' in r['required_contract_ids'] and all(role in role_sites for role in r['roles']) for r in definitions)
        unavailable=[r['deployment']['public_names'][public]['reason'] for r in target['survey']['ranks']
                     if r['deployment']['public_names'][public]['state']=='unavailable']
        names[public]=dict(assessment='现场前提不满足' if unavailable else '可进入现场绑定验证' if first_group and comparable else '需补观测或适配评估',
                          reasons=unavailable,allowed=False,qualification_granted=False)
    return dict(schema='dcat.offline-contract-observation.v1',status='OBSERVATION_ASSESSED',
        observation_counts=dict(collections.Counter(v['observation'] for v in results.values())),contracts=results,
        c01_c02_target_proofs=proofs,c01_c02_reference_proofs=reference_proofs,public_names=names,
        actual_forward_observed=True,metadata_inventory_actual_forward_observed={str(row['rank']):
            row['model_capabilities']['actual_forward_observed'] for row in target['survey']['ranks']},
        reference_manifests=reference['manifests'],target_manifests=target['manifests'],
        injection_allowed=False,qualification_granted=False,
        limitation='一致只覆盖 compared_fields；不表示完整契约通过，控制/写入/恢复不能由只读事件证明。')


def unpack(path,expected,directory):
    if sha(path)!=expected:raise ValueError('SURVEY_ARCHIVE_SHA')
    with tarfile.open(path) as archive:
        names=set();total=0
        for member in archive.getmembers():
            name=pathlib.PurePosixPath(member.name)
            if name.is_absolute() or '..' in name.parts or str(name) in names or not (member.isfile() or member.isdir()):
                raise ValueError('SURVEY_ARCHIVE_PATH_OR_TYPE')
            names.add(str(name));total+=member.size
            if total>2*1024**3:raise ValueError('SURVEY_ARCHIVE_SIZE_BOUND')
        archive.extractall(directory,filter='data')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reference',required=True);p.add_argument('--input',required=True)
    p.add_argument('--archive-sha256');p.add_argument('--binding-summary',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();binding=read(pathlib.Path(a.binding_summary));roles=binding[0]['value']['roles']
    if any(row['value']['roles']!=roles for row in binding):raise ValueError('REFERENCE_ROLES_DIVERGED')
    reference=checked_root(a.reference)
    with tempfile.TemporaryDirectory() as temp:
        source=pathlib.Path(a.input)
        if source.is_file():
            if not a.archive_sha256:raise ValueError('SURVEY_ARCHIVE_EXPECTED_SHA_REQUIRED')
            unpack(source,a.archive_sha256,temp);source=pathlib.Path(temp)
        result=assess(reference,checked_root(source),roles)
        result['binding_summary_sha256']=sha(pathlib.Path(a.binding_summary))
        pathlib.Path(a.output).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print(json.dumps({k:result[k] for k in ('status','observation_counts','injection_allowed','qualification_granted')},ensure_ascii=False))
