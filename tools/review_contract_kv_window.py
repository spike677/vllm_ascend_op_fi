"""Independent raw-output, Engine, head and actual KV consumer review."""
import json
import pathlib
import sys
from tools.review_contract_module_window import read,sha,audit,checked_hashes
from tools.review_contract_alias_window import raw_case
from tools.review_contract_kv_survey import reconstruct


def capture(root,label,internal_name=None):
    from fault_injection.b3.kv_backend_binding import review
    from fault_injection.b3.kv_head_contract import all_rank_heads
    reports=reconstruct(root,label+'-kv_backend-summary.json',label+'-kv_backend-page-')
    releases=reconstruct(root,label+'-kv_release-summary.json',label+'-kv_release-page-')
    proofs=[review(r,s) for r,s in zip(reports,releases)]
    assert all(r['recipe_name']==internal_name for r in reports)
    assert proofs[0]['io']['engine_proof_sha256']==proofs[1]['io']['engine_proof_sha256']
    heads={s:all_rank_heads(tuple(reports[0]['members']),[p['heads'][s] for p in proofs]) for s in proofs[0]['heads']}
    return dict(heads={s:h['owners'] for s,h in heads.items()},ranks=[dict(rank=r['rank'],calls=len(p['io']['calls']),
        cache_readers=sum(c['reader'].get('actual_cache_reader') is True for c in p['io']['calls']),
        report_sha256=r['sha256'],proof_sha256=p['sha256'],counts=r['counts']) for r,p in zip(reports,proofs)])


def review(root):
    from experiments.v11_20261206.contract_c_kv_cases import NAMES,check_counts
    from experiments.v11_20261206.contract_b_quant_cases import flatten_output
    from fault_injection.b3.entry_contract_catalog import REGISTRY
    state=read(root/'state.json')
    assert state['status'] in ('PASSED','COMPARISON_FAILED_RECOVERED') and state['window_closed'] and not state['fault_active']
    for name,digest in read(root/'SHA256SUMS.json').items():
        path=root/name;assert path.resolve().is_relative_to(root.resolve()) and sha(path)==digest,name
    originals=read(root/'c22-originals.json')
    assert set(originals)==set(NAMES)==set(state['completed'])|set(state.get('failed_items',[]))
    assert {k:v['sha256'] for k,v in read(root/'c22-original-manifests-review.json').items()}=={
        'a06':'6bf19fabcdbff0cbd33787ed6ad5708672c26de02968b00e9f79dd0ab8679907'}
    catalogue=read(root/'catalogue-after-binding.json');assert sorted(r['rank'] for r in catalogue['ranks'])==[0,1]
    for row in catalogue['ranks']:
        assert row['ok'];shared=row['value']['shared_contracts'];assert shared['bound_contracts']==8
        assert {n for n,v in shared['public_names'].items() if v['allowed']}==set(NAMES)
    proof={'baseline':capture(root,'kv-baseline')};results={}
    for name in NAMES:
        folder=root/'items'/name.replace('.','_');original=originals[name];receipts={}
        assert len(original['requests'])==16
        for verb in ('show','inject','query','clean'):
            packet=read(folder/(verb+'.json'));assert packet['returncode']==packet['response']['exit_code']==0
            receipts[verb]=packet['response']
        baseline=[v for i in range(16) for v in raw_case(folder/'baseline',i)]
        verified=receipts['inject']['verification'];assert verified['status']=='HIT_AND_CONSUMER_PROVEN'
        fault=flatten_output(verified['fault']['output'])+[v for i in range(1,16) for v in raw_case(folder/'fault',i)]
        restored=[v for i in range(16) for v in raw_case(folder/'restored',i)]
        assert len(baseline)==len(fault)==len(restored)==16
        for stage,indices in (('baseline',range(16)),('fault',range(1,16)),('restored',range(16))):
            for i in indices:
                request=read(folder/stage/(str(i)+'.request.json'));request.pop('request_id')
                assert request==original['requests'][i],'REQUEST_DRIFT:'+name
        assert baseline==restored==original['stages']['baseline']==original['stages']['restored']
        for row in baseline+fault+restored:checked_hashes(row['hashes'])
        check_counts(receipts['query'],fault);audit(read(folder/'audit.json'))
        internal=next(n for n,r in REGISTRY['recipes'].items() if r['public_name']==name)
        proof[name]=capture(root,name.replace('.','_')+'-fault',internal)
        effect=any(a!=b for a,b in zip(baseline,fault));matches=fault==original['stages']['fault']
        counts=[dict(rank=r['rank'],targets=len(r['value']['targets']),applied=sum(t['applied'] for t in r['value']['targets']),
            consumed=sum(t['consumed'] for t in r['value']['targets']),failed=0) for r in receipts['query']['ranks']]
        result=dict(status='PASSED' if effect and matches else 'FAILED',cases=16,counts=counts,
            full_logits_equal_to_c22=matches,baseline_restored_equal=True,effect_observed=effect,
            inject_seconds=read(folder/'inject.json')['seconds'],clean_seconds=read(folder/'clean.json')['seconds'])
        assert (name in state['completed'])==(result['status']=='PASSED')
        results[name]=result
    audit(read(root/'audit-final.json'))
    return dict(status='PASSED' if all(r['status']=='PASSED' for r in results.values()) else 'PARTIAL',
        results=results,capture_proofs=proof,bindings='8/38',open_names='10/65',
        source_manifest_sha256=state['source_manifest_sha256'],raw_manifest_sha256=sha(root/'SHA256SUMS.json'),
        seconds=state['elapsed_seconds'],qualification_granted=False)


if __name__=='__main__':
    root,output,source,manifest,baseline=(pathlib.Path(x).resolve() for x in sys.argv[1:])
    assert sha(manifest)==read(root/'state.json')['source_manifest_sha256']
    for name,digest in read(manifest).items():assert sha(source/name)==digest,name
    assert sha(baseline)=='bd501c769f88b52910f0173efea769c3d2b714520f75c6cb08d6de66532000a8'
    sys.path[:0]=[str(source),str(source/'experiments/v11_20261206')]
    import fault_injection,dcatpfi_tools,experiments
    fault_injection.__path__=[str(source/'fault_injection'),str(baseline)+'/fault_injection']
    dcatpfi_tools.__path__=[str(source/'dcatpfi_tools')];experiments.__path__=[str(source/'experiments')]
    result=review(root);output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('results','capture_proofs')}))
