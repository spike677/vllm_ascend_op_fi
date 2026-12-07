"""Actual exponential sampling faults compared with sealed c22 cases."""
from contract_b_module_window import rpc,cli,load,sha,normalized
from contract_b_quant_cases import generate,flatten_output,C22_SHA
from contract_foundation_window import zero
import contract_readonly_window as w

NAMES=('sampling.noise_bias',)
A19=set(NAMES)
def originals():
    source=w.BASE/'rc1-acceptance-20261206/a19';root=source/'daily-comparison/sampling_noise_bias'
    manifest=source/'SHA256SUMS.json'
    assert sha(manifest)=='5802adea0279e1501c5df1f6b533f4e96d6daa2677422ec4879a41ab6d0c8c3d'
    entries=load(manifest);review=load(root/'review.json')
    assert review['status']=='PASSED' and review['mode']=='daily' and review['source_manifest_sha256']==C22_SHA
    for path in root.rglob('*.json'):
        key=str(path.relative_to(source));assert key in entries and sha(path)==entries[key],('C22_ORIGINAL_SHA',key)
    stages={};requests={}
    for stage in ('baseline','fault','restored'):
        stages[stage]=[normalized(row) for row in load(root/stage/'summary.json')];assert len(stages[stage])==16
        requests[stage]=[]
        for i in range(8):
            for n in (4,8):
                body=load(root/stage/(str(i)+'-'+str(n)+'.request.json'));body.pop('request_id',None)
                assert body['seed']==42 and body['temperature']==1 and body['max_tokens']==n and isinstance(body['prompt'],str)
                requests[stage].append(body)
    assert requests['baseline']==requests['fault']==requests['restored'],'C22_REQUEST_DRIFT'
    w.save('c22-original-manifests-review.json',{'a19':dict(path=str(manifest),sha256=sha(manifest))})
    return {NAMES[0]:dict(root=str(root),batch=False,review_sha256=sha(root/'review.json'),requests=requests['baseline'],stages=stages,
        originals_sha256={str(p.relative_to(root)):sha(p) for p in root.rglob('*.json')})}

def stop_capture(label):
    rows=rpc('sampling_contract_stop');w.save(label+'-capture-summary.json',rows)
    for index in range(max(r['value']['page_count'] for r in rows)):
        w.save(label+'-capture-page-%05d.json'%index,rpc('sampling_contract_page',dict(index=index)))
    assert all(r['value']['review']['status']=='OBSERVED' for r in rows),[(r['rank'],r['value']['review']) for r in rows]
    return rows

def checks(name,record):
    folder=w.ROOT/'items'/name.replace('.','_');folder.mkdir(parents=True)
    w.state('ITEM_RUNNING',item=name,phase='baseline',case=None);cli(folder,'show',name);stages={}
    stages['baseline']=[row for i,body in enumerate(record['requests']) for row in generate(folder/'baseline',str(i),body)]
    assert stages['baseline']==record['stages']['baseline'],'C22_BASELINE_DIFFER:'+name
    active=capturing=False
    try:
        w.state('ITEM_RUNNING',item=name,phase='inject')
        enabled=cli(folder,'inject',name);active=True;w.state('ITEM_RUNNING',fault_active=True)
        assert enabled['verification']['status']=='HIT_AND_CONSUMER_PROVEN'
        stages['fault']=flatten_output(enabled['verification']['fault']['output'])
        assert stages['fault']==record['stages']['fault'][:len(stages['fault'])],'C22_INTERNAL_FIRST_FAULT_DIFFER:'+name
        rpc('sampling_contract_start',dict(phase='fault'));capturing=True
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
            rows=rpc('sampling_contract_stop');w.save(name.replace('.','_')+'-failure-capture.json',rows)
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
