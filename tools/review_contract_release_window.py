"""Review real Engine release receipts separately from KV mutation qualification."""
import pathlib
import sys
from tools.review_contract_module_window import read,sha,audit,raw_case,internal_case,capture_checks,NAMES

NAME='activation.swiglu_precision'


def release_capture(root,label):
    from fault_injection.b3.kv_release_contracts import review
    rows=read(root/(label+'-capture-summary.json'));assert sorted(r['rank'] for r in rows)==[0,1]
    results=[]
    for row in rows:
        assert row['ok']
        report={k:v for k,v in row['value'].items() if k not in ('page_count','total_events','review')}
        report['pages']=[]
        for i in range(row['value']['page_count']):
            values=read(root/(label+'-capture-page-%05d.json'%i))
            matched=[r for r in values if r['rank']==row['rank']]
            assert len(matched)==1 and matched[0]['ok'];report['pages'].append(matched[0]['value'])
        proof=review(report)
        results.append(dict(rank=row['rank'],requests=len(proof['calls']),proof_sha256=proof['sha256'],
            engine_id=report['engine_id'],report_sha256=report['sha256'],sources=report['sources']))
    assert results[0]['proof_sha256']==results[1]['proof_sha256']
    return results


def review(root):
    state=read(root/'state.json')
    assert state['status']=='PASSED' and state['window_closed'] and not state['fault_active']
    assert state['kv_mutation_recovery_tested'] is False
    for n,h in read(root/'SHA256SUMS.json').items():
        p=root/n;assert p.resolve().is_relative_to(root.resolve()) and sha(p)==h,n
    originals=read(root/'c22-originals.json');assert set(originals)=={NAME} and state['completed']==[NAME]
    sealed=read(root/'c22-original-manifests-review.json')
    assert {k:v['sha256'] for k,v in sealed.items()}=={'a19':'5802adea0279e1501c5df1f6b533f4e96d6daa2677422ec4879a41ab6d0c8c3d'}
    catalogue=read(root/'catalogue-after-binding.json')
    assert sorted(r['rank'] for r in catalogue['ranks'])==[0,1]
    for r in catalogue['ranks']:
        assert r['ok'];shared=r['value']['shared_contracts']
        assert shared['bound_contracts']==7
        assert {n for n,v in shared['public_names'].items() if v['allowed']}==set(NAMES)
    original=originals[NAME];folder=root/'items'/NAME.replace('.','_');receipts={}
    for verb in ('show','inject','query','clean'):
        packet=read(folder/(verb+'.json'));assert packet['returncode']==packet['response']['exit_code']==0
        receipts[verb]=packet['response']
    count=len(original['requests']);assert count==16
    baseline=[raw_case(folder/'baseline',i) for i in range(count)]
    fault=[internal_case(receipts['inject'])]+[raw_case(folder/'fault',i) for i in range(1,count)]
    restored=[raw_case(folder/'restored',i) for i in range(count)]
    assert baseline==restored and any(a!=b for a,b in zip(baseline,fault))
    for stage,values in (('baseline',baseline),('fault',fault),('restored',restored)):
        assert values==original['stages'][stage],stage
    assert [raw_case(root/'release-baseline',i) for i in range(count)]==baseline
    for r in receipts['query']['ranks']:
        assert r['ok'] and not r['value']['failure']
        assert r['value']['targets'] and all(t['applied']==t['consumed']>0 and t['failed']==0 for t in r['value']['targets'])
    audit(read(folder/'audit.json'));audit(read(root/'audit-final.json'))
    captures={label:release_capture(root,label) for label in ('release-baseline','release-regression')}
    assert all(r['requests']==16 for r in captures['release-baseline'])
    assert all(r['requests']>=48 for r in captures['release-regression'])
    module_proofs={label:capture_checks(root,label) for label in ('baseline',NAME.replace('.','_')+'-fault')}
    return dict(status='PASSED',source_manifest_sha256=state['source_manifest_sha256'],
        raw_manifest_sha256=sha(root/'SHA256SUMS.json'),seconds=state['elapsed_seconds'],
        bindings='7/38',open_names='13/65',release_captures=captures,module_proofs=module_proofs,
        existing_mechanism_regression=NAME,full_logits_equal_to_c22=True,
        kv_mutation_recovery_tested=False,qualification_granted=False)


if __name__=='__main__':
    import json
    root=pathlib.Path(sys.argv[1]);source=pathlib.Path(sys.argv[3]).resolve();manifest=pathlib.Path(sys.argv[4])
    assert sha(manifest)==read(root/'state.json')['source_manifest_sha256']
    for n,h in read(manifest).items():assert sha(source/n)==h,n
    sys.path[:0]=[str(source),str(source/'experiments/v11_20261206')]
    import fault_injection
    baseline=pathlib.Path(sys.argv[5]).resolve()
    assert sha(baseline)=='bd501c769f88b52910f0173efea769c3d2b714520f75c6cb08d6de66532000a8'
    fault_injection.__path__=[str(source/'fault_injection'),str(baseline)+'/fault_injection']
    result=review(root)
    pathlib.Path(sys.argv[2]).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('release_captures','module_proofs')}))
