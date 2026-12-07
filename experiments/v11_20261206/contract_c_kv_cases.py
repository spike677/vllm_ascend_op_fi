"""Real KV fault and byte-exact c22 regression; no manufactured cache inputs."""
from contract_b_module_window import rpc,cli,load,sha
from contract_b_quant_cases import generate,flatten_output,C22_SHA
from contract_foundation_window import zero
import contract_readonly_window as w

NAMES=('kv.key_quant.int4.token_post','kv.key_quant.int4.head_post',
       'kv.key_quant.fp8_coarse.token_post','kv.key_quant.fp8_coarse.head_post',
       'kv.bitflip_sign','kv.bitflip_exponent','kv.precision','kv.random','kv.zero','kv.nan')


def originals():
    from contract_b_quant_cases import originals as read_originals
    assert sha(w.BASE/'rc1-acceptance-20261206/a06/SHA256SUMS.json')=='6bf19fabcdbff0cbd33787ed6ad5708672c26de02968b00e9f79dd0ab8679907'
    return read_originals(NAMES,set())


def start_capture(phase):
    rpc('kv_release_contract_start',dict(phase=phase))
    rpc('kv_backend_contract_start',dict(phase=phase))


def stop_capture(label):
    for kind in ('kv_backend','kv_release'):
        rows=rpc(kind+'_contract_stop');w.save(label+'-'+kind+'-summary.json',rows)
        for i in range(max(r['value']['page_count'] for r in rows)):
            w.save(label+'-'+kind+'-page-%05d.json'%i,rpc(kind+'_contract_page',dict(index=i)))
        assert all(r['value']['complete'] for r in rows),'KV_CAPTURE_INCOMPLETE'
    reviewed=rpc('kv_backend_contract_review');w.save(label+'-review.json',reviewed)
    assert all(r['value']['status']=='OBSERVED' for r in reviewed),'KV_BACKEND_REVIEW_FAILED'
    return reviewed


def check_counts(status,fault):
    assert fault and sorted(r['rank'] for r in status['ranks'])==[0,1],'KV_COUNT_RANKS'
    for rank in status['ranks']:
        targets=rank['value']['targets'];steps=[]
        for row in fault:
            hashes=[r for r in row['hashes'] if r['rank']==rank['rank']]
            assert len(hashes)==1 and hashes[0]['steps'],'KV_COUNT_REQUEST_STEPS'
            steps.append(len(hashes[0]['steps']))
        assert targets and rank['ok'] and not rank['value']['failure']
        # Every request writes its prefill, while fresh prefill consumes direct
        # K/V rather than the cache. Decode consumes cache once per step.
        assert all(t['applied']==sum(steps) and t['consumed']==sum(n-1 for n in steps)>0
            and t['failed']==0 for t in targets),'KV_CONSUMER_COUNTS'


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
        assert len(stages['fault'])==1,'KV_INTERNAL_REQUEST_COUNT'
        start_capture('fault');capturing=True
        stages['fault']+=generate(folder/'fault','1',record['requests'][1])
        capturing=False;stop_capture(name.replace('.','_')+'-fault')
        for i,body in enumerate(record['requests'][2:],2):
            w.state('ITEM_RUNNING',item=name,phase='fault',case=i)
            stages['fault']+=generate(folder/'fault',str(i),body)
        status=cli(folder,'query',name)
        check_counts(status,stages['fault'])
    finally:
        if capturing:stop_capture(name.replace('.','_')+'-failure')
        if active:cli(folder,'clean',name);w.STATE['fault_active']=False
    w.state('ITEM_RUNNING',item=name,phase='restored')
    stages['restored']=[row for i,body in enumerate(record['requests']) for row in generate(folder/'restored',str(i),body)]
    assert stages['restored']==stages['baseline']==record['stages']['restored'],'C22_RESTORED_DIFFER:'+name
    audit=rpc('audit');zero(audit);w.save(str(folder.relative_to(w.ROOT))+'/audit.json',audit)
    matches=stages['fault']==record['stages']['fault'];effect=any(a!=b for a,b in zip(stages['baseline'],stages['fault']))
    passed=matches and effect
    w.save(str(folder.relative_to(w.ROOT))+'/review.json',dict(status='PASSED' if passed else 'FAILED',stages=stages,
        source_manifest_sha256=w.STATE['source_manifest_sha256'],c22_source_manifest_sha256=C22_SHA,
        actual_fault_recovery=True,full_logits_equal_to_c22=matches,all_rank_audit_zero=True,
        baseline_restored_equal=True,qualification_granted=False,effect_observed=effect,
        failure=None if passed else 'C22_FAULT_DIFFER' if not matches else 'NO_EFFECT'))
    w.STATE.setdefault('completed' if passed else 'failed_items',[]).append(name)
    w.state('ITEM_PASSED' if passed else 'ITEM_COMPARISON_FAILED_RECOVERED',item=name)
    return passed
