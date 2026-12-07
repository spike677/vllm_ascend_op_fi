"""Actual C11 natural base and private writer compared with sealed c22 cases."""
from contract_b_module_window import rpc,cli,load,sha,normalized
from contract_b_quant_cases import generate,flatten_output,C22_SHA
from contract_foundation_window import zero
import contract_readonly_window as w

NAMES=('attention.alias_write_loss',)
A19=set(NAMES)
def originals():
    from contract_b_quant_cases import originals as load_originals
    result=load_originals(NAMES,set(NAMES))
    assert load(w.BASE/'rc1-acceptance-20261206/a19/SHA256SUMS.json')
    assert sha(w.BASE/'rc1-acceptance-20261206/a19/SHA256SUMS.json')=='5802adea0279e1501c5df1f6b533f4e96d6daa2677422ec4879a41ab6d0c8c3d'
    return result


def stop_capture(label):
    rows=rpc('alias_contract_stop');w.save(label+'-capture-summary.json',rows)
    for index in range(max(r['value']['page_count'] for r in rows)):
        w.save(label+'-capture-page-%05d.json'%index,rpc('alias_contract_page',dict(index=index)))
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
        rpc('alias_contract_start',dict(phase='fault'));capturing=True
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
        # An output comparison failure does not prevent collecting recovery
        # evidence after successful standard clean. It still fails this item.
        fault_matches_c22=stages['fault']==record['stages']['fault']
    finally:
        if capturing:
            rows=rpc('alias_contract_stop');w.save(name.replace('.','_')+'-failure-capture.json',rows)
        if active:cli(folder,'clean',name);w.STATE['fault_active']=False
    w.state('ITEM_RUNNING',item=name,phase='restored')
    stages['restored']=[row for i,body in enumerate(record['requests']) for row in generate(folder/'restored',str(i),body)]
    assert stages['restored']==stages['baseline']==record['stages']['restored'],'C22_RESTORED_DIFFER:'+name
    audit=rpc('audit');zero(audit);w.save(str(folder.relative_to(w.ROOT))+'/audit.json',audit)
    assert any(a!=b for a,b in zip(stages['baseline'],stages['fault'])),'NO_EFFECT'
    w.save(str(folder.relative_to(w.ROOT))+'/review.json',dict(status='PASSED' if fault_matches_c22 else 'FAILED',stages=stages,
        source_manifest_sha256=w.STATE['source_manifest_sha256'],c22_source_manifest_sha256=C22_SHA,
        actual_fault_recovery=True,full_logits_equal_to_c22=fault_matches_c22,
        baseline_restored_equal=True,all_rank_audit_zero=True,qualification_granted=False,
        failure=None if fault_matches_c22 else 'C22_FAULT_DIFFER:'+name))
    assert fault_matches_c22,'C22_FAULT_DIFFER:'+name
    w.STATE.setdefault('completed',[]).append(name);w.state('ITEM_PASSED',item=name)
