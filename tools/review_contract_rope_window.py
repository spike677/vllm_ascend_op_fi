"""Rebuild fused-RoPE checks from sealed raw replies with pinned candidate code."""
import pathlib
import sys
from tools.review_contract_module_window import read,sha,audit,checked_hashes

NAMES=('rope.position_row_swap','rope.position_clip')
C22_MANIFESTS={'a19':'5802adea0279e1501c5df1f6b533f4e96d6daa2677422ec4879a41ab6d0c8c3d'}

def capture(root,label):
    from fault_injection.b3.rope_contracts import review
    rows=read(root/(label+'-capture-summary.json'));assert sorted(r['rank'] for r in rows)==[0,1]
    result=[]
    for row in rows:
        assert row['ok']
        report={k:v for k,v in row['value'].items() if k not in ('page_count','total_events','review')};report['pages']=[]
        for i in range(row['value']['page_count']):
            values=read(root/(label+'-capture-page-%05d.json'%i));values=[r for r in values if r['rank']==row['rank']]
            assert len(values)==1 and values[0]['ok'];report['pages'].append(values[0]['value'])
        proof=review(report)
        result.append(dict(rank=row['rank'],calls=len(proof['calls']),
            report_sha256=report['sha256'],counts=report['counts']))
    return result

def raw_case(folder,index):
    from dcatpfi_tools.b3_inject_proof import output_fingerprint
    from experiments.v11_20261206.contract_b_quant_cases import flatten_output
    request=read(folder/(str(index)+'.request.json'));response=read(folder/(str(index)+'.response.json'))
    evidence=read(folder/(str(index)+'.evidence.json'))
    count=len(request['prompt']) if isinstance(request['prompt'],list) else 1
    actual=output_fingerprint(response,evidence,(0,1),request_id='cmpl-'+request['request_id'],expected_choices=count)['result']
    flattened=flatten_output(actual)
    for row in flattened:checked_hashes(row['hashes'])
    return flattened

def review(root,tokenization_original):
    from experiments.v11_20261206.contract_b_quant_cases import flatten_output
    from tools.review_contract_module_window import NAMES as MODULE_NAMES
    from tools.review_contract_quant_window import NAMES as QUANT_NAMES
    from tools.review_contract_parameter_window import NAMES as PARAMETER_NAMES
    from tools.review_contract_logits_window import NAMES as LOGITS_NAMES
    from tools.review_contract_vision_window import NAMES as VISION_NAMES
    state=read(root/'state.json');assert state['status']=='PASSED' and state['window_closed'] and not state['fault_active']
    manifest=read(root/'SHA256SUMS.json')
    for name,value in manifest.items():
        path=root/name;assert path.resolve().is_relative_to(root.resolve());assert sha(path)==value,'RAW_SHA:'+name
    originals=read(root/'c22-originals.json');assert set(originals)==set(state['completed'])==set(NAMES)
    # The controller seals a pretty-printed copy; retain and verify the HTTP original too.
    assert sha(tokenization_original)=='0f94b041fd3cc4240568c9891e626c8bdec62963a160beb68782817ff999c551'
    assert read(root/'tokenize-response.json')==read(tokenization_original),'TOKENIZATION_CONTENT_CHANGED'
    tokens=read(root/'tokenize-response.json');assert tokens['count']==len(tokens['tokens'])==4659
    assert read(root/'tokenize-request.json')==dict(model=originals['rope.position_clip']['requests'][0]['model'],prompt=originals['rope.position_clip']['requests'][0]['prompt'],add_special_tokens=True)
    old_manifests=read(root/'c22-original-manifests-review.json')
    assert {k:v['sha256'] for k,v in old_manifests.items()}==C22_MANIFESTS
    catalogue=read(root/'catalogue-after-binding.json');assert sorted(r['rank'] for r in catalogue['ranks'])==[0,1]
    distributions=[]
    for row in catalogue['ranks']:
        assert row['ok'];shared=row['value']['shared_contracts']
        assert shared['bound_contracts']==17
        assert {n for n,v in shared['public_names'].items() if v['allowed']}==set(NAMES)|set(MODULE_NAMES)|set(QUANT_NAMES)|set(PARAMETER_NAMES)|set(LOGITS_NAMES)|set(VISION_NAMES)
        distributions.append(shared['name_states'])
    assert distributions[0]==distributions[1]
    capture_proofs={'baseline':capture(root,'rope-baseline')};results={}
    for name in NAMES:
        folder=root/'items'/name.replace('.','_');original=originals[name];count=len(original['requests']);receipts={}
        for verb in ('show','inject','query','clean'):
            packet=read(folder/(verb+'.json'));assert packet['returncode']==packet['response']['exit_code']==0
            receipts[verb]=packet['response']
        baseline=[row for i in range(count) for row in raw_case(folder/'baseline',i)]
        verification=receipts['inject']['verification'];assert verification['status']=='HIT_AND_CONSUMER_PROVEN'
        assert flatten_output(verification['baseline']['output'])==original['stages']['baseline'][:1],'M2_TOKENIZED_BASELINE_DIFFER'
        fault=flatten_output(verification['fault']['output'])+[row for i in range(1,count) for row in raw_case(folder/'fault',i)]
        restored=[row for i in range(count) for row in raw_case(folder/'restored',i)]
        assert len(baseline)==len(fault)==len(restored)==16
        assert baseline==restored and any(a!=b for a,b in zip(baseline,fault)),'RECOVERY_OR_EFFECT:'+name
        for stage,rows in (('baseline',baseline),('fault',fault),('restored',restored)):
            assert rows==original['stages'][stage],'C22_DIFFER:'+name+':'+stage
            for row in rows:checked_hashes(row['hashes'])
        counts=[]
        query=receipts['query']['ranks'];assert sorted(r['rank'] for r in query)==[0,1]
        for row in query:
            assert row['ok'] and not row['value']['failure'];targets=row['value']['targets'];assert targets
            assert all(t['applied']==t['consumed']>0 and t['failed']==0 for t in targets)
            counts.append(dict(rank=row['rank'],targets=len(targets),applied=sum(t['applied'] for t in targets),
                consumed=sum(t['consumed'] for t in targets),failed=0))
        audit(read(folder/'audit.json'));capture_proofs[name]=capture(root,name.replace('.','_')+'-fault')
        results[name]=dict(status='PASSED',cases=16,counts=counts,full_logits_equal_to_c22=True,
            baseline_restored_equal=True,inject_seconds=read(folder/'inject.json')['seconds'],clean_seconds=read(folder/'clean.json')['seconds'])
    audit(read(root/'audit-final.json'))
    return dict(status='PASSED',source_manifest_sha256=state['source_manifest_sha256'],raw_manifest_sha256=sha(root/'SHA256SUMS.json'),
        bindings='17/38',open_names='40/65',name_states=distributions[0],results=results,capture_proofs=capture_proofs,
        rope_scope='FUSED_MROPE_ACTUAL_OPTIONS_CACHE_LOOKUP',qualification_granted=False,seconds=state['elapsed_seconds'])

if __name__=='__main__':
    import json
    root=pathlib.Path(sys.argv[1]);source=pathlib.Path(sys.argv[3]).resolve();manifest=pathlib.Path(sys.argv[4])
    assert sha(manifest)==read(root/'state.json')['source_manifest_sha256']
    for name,value in read(manifest).items():assert sha(source/name)==value,'SOURCE_DRIFT:'+name
    sys.path[:0]=[str(source),str(source/'experiments/v11_20261206')]
    import fault_injection
    baseline=pathlib.Path(sys.argv[5]).resolve()
    assert sha(baseline)=='bd501c769f88b52910f0173efea769c3d2b714520f75c6cb08d6de66532000a8','BASELINE_WHEEL_CHANGED'
    fault_injection.__path__=[str(source/'fault_injection'),str(baseline)+'/fault_injection']
    import dcatpfi_tools
    dcatpfi_tools.__path__=[str(source/'dcatpfi_tools')]
    import experiments
    experiments.__path__=[str(source/'experiments')]
    result=review(root,pathlib.Path(sys.argv[6]))
    result['tokenization_original_sha256']=sha(pathlib.Path(sys.argv[6]))
    result['tokenization_sealed_copy_sha256']=sha(root/'tokenize-response.json')
    result['baseline_wheel_sha256']=sha(baseline)
    pathlib.Path(sys.argv[2]).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('results','capture_proofs')}))
