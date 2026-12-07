"""Text and actual B8 cases, compared by choice index to sealed c22 originals."""
import pathlib
import time
import uuid
from contract_b_module_window import load, sha, normalized, rpc, cli
import contract_readonly_window as w
from contract_foundation_window import zero

C22_SHA='72c1ace85d02c1f0ca25a9683b77d6e98fa925ff3e7cef0182a9cdab6b26f458'
NAMES=('projection.input_attenuation','quant.scale_overestimate','quant.activation_requant',
       'quant.saturation','quant.requant_path','quant.scale_transfer_corruption',
       'quant.rounding_bias','quant.batch_scale_crowding')
A19={'projection.input_attenuation','quant.scale_overestimate','quant.scale_transfer_corruption'}


def originals(names=NAMES,a19=A19):
    parent=w.BASE/'rc1-acceptance-20261206';result={};manifests={}
    for name in names:
        batch=name=='quant.batch_scale_crowding'
        source=parent/('a19' if name in a19 else 'a06')
        root=source/'daily-comparison'/name.replace('.','_')
        review=load(root/'review.json')
        assert review['status']=='PASSED' and review['mode']=='daily' and review['source_manifest_sha256']==C22_SHA,name
        manifest=source/'SHA256SUMS.json'
        if source.name not in manifests:
            values=load(manifest)
            # Different historical executors seal relative paths. A path must
            # resolve within this original window before its digest is used.
            if not isinstance(values,dict):raise ValueError('C22_MANIFEST_FORMAT')
            manifests[source.name]=dict(path=str(manifest),sha256=sha(manifest),entries=values)
        entries=manifests[source.name]['entries']
        for path in root.rglob('*.json'):
            key=str(path.relative_to(source));assert key in entries and sha(path)==entries[key],('C22_ORIGINAL_SHA',key)
        stages={};requests={}
        for stage in ('baseline','fault','restored'):
            stages[stage]=[normalized(row) for row in load(root/stage/'summary.json')]
            assert len(stages[stage])==16
            files=[str(n)+'.request.json' for n in (4,8)] if batch else [str(i)+'-'+str(n)+'.request.json' for i in range(8) for n in (4,8)]
            requests[stage]=[]
            for filename in files:
                body=load(root/stage/filename);body.pop('request_id',None)
                assert body['seed']==42 and body['temperature']==0 and body['max_tokens'] in (4,8)
                assert (isinstance(body['prompt'],list) and len(body['prompt'])==8) if batch else isinstance(body['prompt'],str)
                requests[stage].append(body)
        assert requests['baseline']==requests['fault']==requests['restored'],'C22_REQUEST_DRIFT'
        result[name]=dict(root=str(root),batch=batch,review_sha256=sha(root/'review.json'),requests=requests['baseline'],
            stages=stages,originals_sha256={str(p.relative_to(root)):sha(p) for p in root.rglob('*.json')})
    w.save('c22-original-manifests-review.json',{n:{k:v for k,v in row.items() if k!='entries'} for n,row in manifests.items()})
    return result


def flatten_output(body):
    """Normalized M2 output, keeping actual choice-to-request joins."""
    choices=body['choices'];result=[]
    assert sorted(r['rank'] for r in body['logits'])==[0,1], 'MISSING_RANK'
    indices=[r['index'][0] for r in body['logits'][0]['requests']]
    assert sorted(indices)==list(range(len(indices))) and indices, 'CHOICE_REQUEST_SET'
    if not body['nonfinite']:
        assert sorted(c['index'] for c in choices)==sorted(indices), 'CHOICE_SET'
    else:
        assert not choices or sorted(c['index'] for c in choices)==sorted(indices), 'PARTIAL_NONFINITE_CHOICES'
    for index in sorted(indices):
        choice=[c for c in choices if c['index']==index]
        hashes=[]
        for rank in body['logits']:
            matched=[r for r in rank['requests'] if r['index']==[index]]
            assert len(matched)==1,'CHOICE_REQUEST_JOIN'
            hashes.append(dict(rank=rank['rank'],steps=[s['logits_sha256'] for s in matched[0]['steps']]))
        assert sorted(r['rank'] for r in hashes)==[0,1] and hashes[0]['steps']==hashes[1]['steps'],'RANK_LOGITS_DIFFER'
        result.append(normalized(dict(choices=choice,hashes=hashes,nonfinite=body['nonfinite'])))
    return result


def generate(folder,label,original):
    folder.mkdir(parents=True,exist_ok=True);rpc('measurement',dict(enabled=True))
    body=dict(original,request_id='b-quant-'+uuid.uuid4().hex);rel=str(folder.relative_to(w.ROOT))+'/'
    w.save(rel+label+'.request.json',body);started=time.monotonic()
    response=w.request('/v1/completions',body,timeout=300);w.save(rel+label+'.response.json',response)
    prefix='cmpl-'+body['request_id'];rows=rpc('evidence',dict(request_id=prefix));w.save(rel+label+'.evidence.json',rows)
    from dcatpfi_tools.b3_inject_proof import output_fingerprint
    count=len(body['prompt']) if isinstance(body['prompt'],list) else 1
    proof=output_fingerprint(response,rows,(0,1),request_id=prefix,expected_choices=count)
    result=flatten_output(proof['result'])
    w.save(rel+label+'.review.json',dict(result=result,seconds=time.monotonic()-started))
    return result


def stop_capture(label):
    rows=rpc('quant_contract_stop');w.save(label+'-capture-summary.json',rows)
    maximum=max(r['value']['page_count'] for r in rows)
    for index in range(maximum):w.save(label+'-capture-page-%05d.json'%index,rpc('quant_contract_page',dict(index=index)))
    assert all(r['value']['review']['status']=='OBSERVED' for r in rows),[
        dict(rank=r['rank'],review=r['value']['review']) for r in rows]
    return rows


def checks(name,record):
    folder=w.ROOT/'items'/name.replace('.','_');folder.mkdir(parents=True)
    w.state('ITEM_RUNNING',item=name,phase='baseline');cli(folder,'show',name);stages={}
    stages['baseline']=[row for i,body in enumerate(record['requests']) for row in generate(folder/'baseline',str(i),body)]
    assert stages['baseline']==record['stages']['baseline'],'C22_BASELINE_DIFFER:'+name
    active=capturing=False
    try:
        w.state('ITEM_RUNNING',item=name,phase='inject')
        enabled=cli(folder,'inject',name);active=True;w.STATE['fault_active']=True
        assert enabled['verification']['status']=='HIT_AND_CONSUMER_PROVEN'
        stages['fault']=flatten_output(enabled['verification']['fault']['output'])
        assert stages['fault']==record['stages']['fault'][:len(stages['fault'])],'C22_INTERNAL_FIRST_FAULT_DIFFER:'+name
        rpc('quant_contract_start',dict(phase='fault'));capturing=True
        stages['fault']+=generate(folder/'fault','1',record['requests'][1])
        # Stop first, then review. A review refusal must not strand observer
        # wrappers during standard clean.
        capturing=False;stop_capture(name.replace('.','_')+'-fault')
        for i,body in enumerate(record['requests'][2:],2):
            w.state('ITEM_RUNNING',item=name,phase='fault',case=i)
            stages['fault']+=generate(folder/'fault',str(i),body)
        status=cli(folder,'query',name)
        for rank in status['ranks']:
            targets=rank['value']['targets']
            assert targets and rank['ok'] and not rank['value']['failure']
            assert all(t['applied']==t['consumed']>0 and t['failed']==0 for t in targets),'QUANT_CONSUMER_COUNTS'
        assert stages['fault']==record['stages']['fault'],'C22_FAULT_DIFFER:'+name
    finally:
        if capturing:
            rows=rpc('quant_contract_stop');w.save(name.replace('.','_')+'-failure-capture.json',rows)
        if active:cli(folder,'clean',name);w.STATE['fault_active']=False
    w.state('ITEM_RUNNING',item=name,phase='restored')
    stages['restored']=[row for i,body in enumerate(record['requests']) for row in generate(folder/'restored',str(i),body)]
    assert stages['restored']==stages['baseline']==record['stages']['restored'],'C22_RESTORED_DIFFER:'+name
    audit=rpc('audit');zero(audit);w.save(str(folder.relative_to(w.ROOT))+'/audit.json',audit)
    assert any(a!=b for a,b in zip(stages['baseline'],stages['fault'])),'NO_EFFECT'
    w.save(str(folder.relative_to(w.ROOT))+'/review.json',dict(status='PASSED',stages=stages,
        source_manifest_sha256=w.STATE['source_manifest_sha256'],c22_source_manifest_sha256=C22_SHA,
        actual_fault_recovery=True,full_logits_equal_to_c22=True,all_rank_audit_zero=True,qualification_granted=False))
    w.STATE.setdefault('completed',[]).append(name);w.state('ITEM_PASSED',item=name)
