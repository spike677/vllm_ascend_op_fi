"""Actual parameter writes, original snapshot receipts and c22 case equality."""
from contract_b_module_window import rpc,cli
from contract_b_quant_cases import generate,flatten_output,originals as read_originals,C22_SHA
from contract_foundation_window import zero
import contract_readonly_window as w

NAMES=('weight.requant_bias','weight.sign_corruption','lm_head.vocabulary_collapse','weight.scale_corruption',
       'weight.bitflip_sign','weight.zero','weight.random','weight.precision')
A19=set(NAMES)-{'weight.scale_corruption','weight.precision'}

def originals():return read_originals(NAMES,A19)

def stop_capture(label):
    rows=rpc('parameter_contract_stop');w.save(label+'-capture-summary.json',rows)
    for index in range(max(r['value']['page_count'] for r in rows)):
        w.save(label+'-capture-page-%05d.json'%index,rpc('parameter_contract_page',dict(index=index)))
    assert all(r['value']['review']['status']=='OBSERVED' for r in rows),[(r['rank'],r['value']['review']) for r in rows]
    return rows

def recovery(before,clean):
    assert sorted(r['rank'] for r in before)==sorted(r['rank'] for r in clean['ranks'])==[0,1]
    for rank in before:
        assert rank['ok'];value=rank['value']
        after=next(r for r in clean['ranks'] if r['rank']==rank['rank'])
        assert after['ok'] and after['value']['restored']
        snapshots=value['snapshots'];restored=after['value']['snapshots']
        assert len(snapshots)==len(restored),'PARAMETER_SNAPSHOT_COUNT_CHANGED'
        if not snapshots:assert value['vocabulary_guards'] and set(value['vocabulary_guards'].values())=={'TARGET_VOCAB_ROWS_OWNED_BY_OTHER_RANK'}
        else:
            assert any(s['before_sha256']!=s['fault_sha256'] for s in snapshots),'NO_PARAMETER_BYTE_CHANGE'
            for a,b in zip(snapshots,restored):
                assert a['bytes']==b['bytes'] and a['before_sha256']==b['before_sha256']==b['restored_sha256'],'PARAMETER_BYTES_NOT_RESTORED'

def checks(name,record):
    folder=w.ROOT/'items'/name.replace('.','_');folder.mkdir(parents=True);stages={}
    w.state('ITEM_RUNNING',item=name,phase='baseline');cli(folder,'show',name)
    stages['baseline']=[row for i,body in enumerate(record['requests']) for row in generate(folder/'baseline',str(i),body)]
    assert stages['baseline']==record['stages']['baseline'],'C22_BASELINE_DIFFER:'+name
    active=capturing=False;snapshots=None
    try:
        w.state('ITEM_RUNNING',item=name,phase='inject')
        enabled=cli(folder,'inject',name);active=True;w.STATE['fault_active']=True
        assert enabled['verification']['status']=='HIT_AND_CONSUMER_PROVEN'
        snapshots=rpc('parameter_snapshot_state');w.save(str(folder.relative_to(w.ROOT))+'/physical-fault-snapshots.json',snapshots)
        stages['fault']=flatten_output(enabled['verification']['fault']['output'])
        assert stages['fault']==record['stages']['fault'][:1],'C22_INTERNAL_FIRST_FAULT_DIFFER:'+name
        rpc('parameter_contract_start',dict(phase='fault'));capturing=True
        stages['fault']+=generate(folder/'fault','1',record['requests'][1])
        capturing=False;stop_capture(name.replace('.','_')+'-fault')
        for i,body in enumerate(record['requests'][2:],2):
            w.state('ITEM_RUNNING',item=name,phase='fault',case=i)
            stages['fault']+=generate(folder/'fault',str(i),body)
        status=cli(folder,'query',name)
        for row in status['ranks']:
            assert row['ok'] and not row['value']['failure'] and row['value']['targets']
            for target in row['value']['targets']:
                assert target['consumed']>0 and target['failed']==0
                if target['applied']==0:assert name=='lm_head.vocabulary_collapse' and row['value']['vocabulary_guards']
                else:assert target['applied']>0
        assert stages['fault']==record['stages']['fault'],'C22_FAULT_DIFFER:'+name
    finally:
        if capturing:w.save(name.replace('.','_')+'-failed-capture.json',rpc('parameter_contract_stop'))
        if active:
            cleaned=cli(folder,'clean',name);w.STATE['fault_active']=False
            if snapshots is not None:recovery(snapshots,cleaned)
    w.state('ITEM_RUNNING',item=name,phase='restored')
    stages['restored']=[row for i,body in enumerate(record['requests']) for row in generate(folder/'restored',str(i),body)]
    assert stages['restored']==stages['baseline']==record['stages']['restored'],'C22_RESTORED_DIFFER:'+name
    audit=rpc('audit');zero(audit);w.save(str(folder.relative_to(w.ROOT))+'/audit.json',audit)
    assert any(a!=b for a,b in zip(stages['baseline'],stages['fault'])),'NO_EFFECT'
    w.save(str(folder.relative_to(w.ROOT))+'/review.json',dict(status='PASSED',stages=stages,
        source_manifest_sha256=w.STATE['source_manifest_sha256'],c22_source_manifest_sha256=C22_SHA,
        actual_fault_recovery=True,physical_snapshot_restoration=True,full_logits_equal_to_c22=True,
        all_rank_audit_zero=True,qualification_granted=False))
    w.STATE['completed'].append(name);w.state('ITEM_PASSED',item=name)
