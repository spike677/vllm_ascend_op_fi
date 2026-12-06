"""Join sealed L3 originals with actual deployment identity; never changes admission."""
import hashlib,json,re
from pathlib import Path


def need(value,reason):
    if not value:raise ValueError('REGISTRATION_REVIEW_'+reason)


def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def environment(document,installed,launch,source):
    from rc1_environment_identity import group_rows
    from rc1_acceptance_review import audit_zero
    need(document['source_manifest_sha256']==installed['source_manifest_sha256']==source,'SOURCE')
    need(document['image'] in launch and re.fullmatch('sha256:[0-9a-f]{64}',document['image']),'IMAGE')
    group_rows({'results':document['actual_group']},[0,1])
    need(audit_zero(document['idle_audit'],[0,1]),'IDLE_AUDIT')
    cards=sorted(d['PathOnHost'] for d in document['devices'] if re.fullmatch('/dev/davinci[0-9]+',d['PathOnHost']))
    need(cards==['/dev/davinci2','/dev/davinci5'],'CARDS')
    need(document['npu_info']['returncode']==0 and '910B4' in document['npu_info']['stdout'],'HARDWARE')
    need(len(document['board'])==2 and all(v['returncode']==0 and v['stdout'].strip() for v in document['board']),'BOARD')
    boards=[]
    fields=('NPU ID','Chip Type','Chip Name','Chip Version','Board ID','Firmware Version')
    for index,record in enumerate(document['board']):
        data={key.strip():value.strip() for line in record['stdout'].splitlines() for key,sep,value in [line.partition(':')] if sep}
        need(all(data.get(k) for k in fields),'BOARD_FIELDS')
        need(data['NPU ID']==str((2,5)[index]) and data['Chip Name']=='910B4','BOARD_IDENTITY')
        boards.append({k:data[k] for k in fields})
    versions=document['versions']
    driver=versions['/usr/local/Ascend/driver/version.info']
    need(driver.get('sha256')==hashlib.sha256(driver['text'].encode()).hexdigest(),'DRIVER_BYTES')
    readonly={'/model','/candidate','/baseline','/usr/local/Ascend/driver'}
    mounts=document['mounts']
    need(readonly<={v['Destination'] for v in mounts},'MOUNTS_MISSING')
    need(all(v['RW'] is False for v in mounts if v['Destination'] in readonly),'WRITABLE_MOUNT')
    mapped={v['Destination']:v['sha256'] for v in mounts if 'sha256' in v}
    need(any(p.endswith('/libascendcl.so') for p in mapped) and any(p.endswith('/libruntime.so') for p in mapped),'CANN_OVERLAY_IDENTITY')
    native={k:v['sha256'] for k,v in document['native'].items()}
    need(native=={
        'NATIVE':'d9aa0d9488c5c1e8f7fca10c297e4968687ceb6a24866d8346bd33a58afce274',
        'HCCL':'379dd77ff495c68893cf991f9a31e8878ab7d4b76745382764f82d6a497d8c17'},'NATIVE')
    identity=dict(source_manifest_sha256=source,image=document['image'],hardware='Ascend 910B4',
                  driver=driver,firmware_file=versions['/usr/local/Ascend/firmware/version.info'],boards=boards,
                  physical_devices=cards,tp_members=[0,1],native=native,cann_mapped_files=mapped,
                  model_manifest_sha256=installed['model_artifact_manifest_sha256'],
                  software=installed['software'],python=installed['python'],platform=installed['platform'])
    return dict(identity=identity,identity_sha256=digest(identity),qualification_granted=False)


def review_window(window,negative_window,candidate):
    from rc1_l3_review import load,sha,review
    from rc1_daily_compare import deployment
    window=Path(window);candidate=Path(candidate)
    manifest=load(window/'SHA256SUMS.json')
    required={'window-state.json','actual-environment.json','installed-identity.json','launch.json','launch.sh','plan.json'}
    need(required<=set(manifest),'SEALED_IDENTITY_MISSING')
    for name,expected in manifest.items():
        path=(window/name).resolve()
        need(path.is_relative_to(window.resolve()),'MANIFEST_PATH')
        need(sha(path)==expected,'ORIGINAL_CHANGED:'+name)
    state=load(window/'window-state.json')
    need(state['phase']=='WINDOW_CLOSED' and state.get('final_cleanup_proven') is True and state.get('isolation_removed') is True,'CLOSED_CLEAN')
    need(not state.get('error'),'WINDOW_ERROR')
    plan=load(window/'plan.json');queue=load(window/plan['output']/'queue-state.json')
    need(plan['mode']=='acceptance' and plan['members']==[0,1],'MODE_OR_GROUP')
    names=[i['name'] for i in plan['items']]
    need(len(names)==len(set(names)) and set(queue['items'])==set(names),'ITEM_SET')
    deferred=[];incomplete={n for n,v in queue['items'].items() if v['status']!='COMPLETE'}
    if incomplete:
        need(window.name=='a11' and incomplete=={'matmul.accumulation_range','kv.misdirect.cross_block'},'ITEM_NOT_COMPLETE')
        from rc1_deferred_review import review as review_deferral,review_long
        deferred=[review_deferral(window),review_long(window)]
    source=sha(candidate/'source-manifest.json')
    env=environment(load(window/'actual-environment.json'),load(window/'installed-identity.json'),load(window/'launch.json'),source)
    result=[]
    for name in names:
        if name not in incomplete:result.append(review(window,negative_window,candidate,name))
    return dict(schema='dcat.b3.registration.window-review.v1',status='WINDOW_REVIEW_PASSED',
                window=str(window),source_manifest_sha256=source,environment=env,deployment=deployment(window),
                records=result,deferred_items=deferred,complete_original_plan=not deferred,
                original_manifest_sha256=sha(window/'SHA256SUMS.json'),qualification_granted=False)


def combine(windows,mapping,daily,source):
    need(daily['status']=='ALL_30_DAILY_BITWISE_EQUAL' and len(daily['records'])==30 and daily['source_manifest_sha256']==source,'DAILY_EQUIVALENCE')
    for r in daily['records']:
        need(r.get('status')=='BITWISE_DAILY_EQUIVALENCE_PASSED' and r.get('c23_source_manifest_sha256')==source and
             r.get('full_logits_compared') is True and r.get('normalization_used') is False,'DAILY_ITEM')
    need(len({r['name'] for r in daily['records']})==30,'DAILY_DUPLICATE')
    need(mapping['public_count']==65 and mapping['internal_count']==67,'PUBLIC_MAPPING')
    need(windows,'WINDOWS_MISSING')
    reference=windows[0];records={}
    for window in windows:
        need(window['status']=='WINDOW_REVIEW_PASSED' and window['source_manifest_sha256']==source,'WINDOW_IDENTITY')
        need(window['environment']['identity']==reference['environment']['identity'],'DEPLOYMENT_IDENTITY_CHANGED')
        need(window['deployment']==reference['deployment'],'LAUNCH_CHANGED')
        for record in window['records']:
            name=record['public_name']
            need(name not in records,'DUPLICATE_ITEM')
            need(record['status']=='REVIEW_PASSED' and record['source_manifest_sha256']==source,'ITEM_REVIEW')
            records[name]=record
    need(len(records)==65 and set(records)=={r['public_name'] for r in mapping['records']},'PUBLIC_COVERAGE')
    need({r['name'] for r in daily['records']}<=set(records),'DAILY_PUBLIC_NAMES')
    deferred_resolution=[]
    for window in windows:
        for deferred in window.get('deferred_items',[]):
            from rc1_deferred_review import replacement
            deferred_resolution.append(replacement(deferred,records[deferred['public_name']]))
    entries=[]
    for m in mapping['records']:
        r=records[m['public_name']]
        need(r['internal_name']==m['canonical_internal'],'INTERNAL_ROUTE')
        primary=next(i for i in m['internal'] if i['internal_name']==m['canonical_internal'])
        need(all(rank['recipe_sha256']==primary['recipe_sha256'] for cycle in r['cycles'] for rank in cycle['ranks']),'RECIPE_SHA')
        entries.append(dict(public_name=m['public_name'],review_sha256=digest(r),profile=r['profile'],internal=m['internal']))
    need(sum(len(r['internal']) for r in entries)==67,'INTERNAL_COVERAGE')
    return dict(schema='dcat.b3.registration.review-bundle.v1',status='READY_FOR_REGISTRATION_DECISION',
                source_manifest_sha256=source,environment=reference['environment'],deployment=reference['deployment'],
                entries=entries,public_count=65,internal_count=67,daily_review_sha256=digest(daily),
                windows=[dict(window=w['window'],review_sha256=digest(w),original_manifest_sha256=w['original_manifest_sha256']) for w in windows],
                deferred_resolution=deferred_resolution,qualification_granted=False,remaining=['reviewer registration decision'])


if __name__=='__main__':
    import sys
    value=review_window(*sys.argv[1:4]);Path(sys.argv[4]).write_text(json.dumps(value,indent=2)+'\n')
    print(json.dumps(dict(status=value['status'],items=len(value['records']),identity_sha256=value['environment']['identity_sha256'])))
