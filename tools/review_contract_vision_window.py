"""Rebuild visual checks from sealed raw replies with pinned candidate code."""
import pathlib
import sys
from tools.review_contract_module_window import read,sha,audit,checked_hashes

NAMES=('vision.compute_precision','vision.input_quant','vision.operand_quant','vision.spatial_padding','vision.output_gain')
C22_MANIFESTS={'a06':'6bf19fabcdbff0cbd33787ed6ad5708672c26de02968b00e9f79dd0ab8679907',
               'a19':'5802adea0279e1501c5df1f6b533f4e96d6daa2677422ec4879a41ab6d0c8c3d'}

def capture(root,label):
    from fault_injection.b3.vision_contracts import review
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
    from experiments.v11_20261206.contract_b_vision_originals import flatten_output
    request=read(folder/(str(index)+'.request.json'));response=read(folder/(str(index)+'.response.json'))
    evidence=read(folder/(str(index)+'.evidence.json'))
    import base64,hashlib
    assert request['chat_template_kwargs']=={'enable_thinking':False}
    images=[c['image_url']['url'] for m in request['messages'] for c in m['content'] if c['type']=='image_url']
    assert len(images)==1 and hashlib.sha256(base64.b64decode(images[0].split(',',1)[1])).hexdigest()=='ff724b9768113616b5f6265d58b92706c19ab397dcd6128f08b682074e3c66b8'
    reset=read(folder/(str(index)+'.cache-reset.json'));assert reset['status']==200
    assert len(reset['sha256'])==64
    count=1
    actual=output_fingerprint(response,evidence,(0,1),request_id='chatcmpl-'+request['request_id'],expected_choices=count)['result']
    flattened=flatten_output(actual)
    for row in flattened:checked_hashes(row['hashes'])
    return flattened

def review(root):
    from experiments.v11_20261206.contract_b_vision_originals import flatten_output
    from tools.review_contract_module_window import NAMES as MODULE_NAMES
    from tools.review_contract_quant_window import NAMES as QUANT_NAMES
    from tools.review_contract_parameter_window import NAMES as PARAMETER_NAMES
    from tools.review_contract_logits_window import NAMES as LOGITS_NAMES
    state=read(root/'state.json');assert state['status']=='PASSED' and state['window_closed'] and not state['fault_active']
    manifest=read(root/'SHA256SUMS.json')
    for name,value in manifest.items():
        path=root/name;assert path.resolve().is_relative_to(root.resolve());assert sha(path)==value,'RAW_SHA:'+name
    originals=read(root/'c22-originals.json');assert set(originals)==set(state['completed'])==set(NAMES)
    old_manifests=read(root/'c22-original-manifests-review.json')
    assert {k:v['sha256'] for k,v in old_manifests.items()}==C22_MANIFESTS
    catalogue=read(root/'catalogue-after-binding.json');assert sorted(r['rank'] for r in catalogue['ranks'])==[0,1]
    distributions=[]
    for row in catalogue['ranks']:
        assert row['ok'];shared=row['value']['shared_contracts']
        assert shared['bound_contracts']==16
        assert {n for n,v in shared['public_names'].items() if v['allowed']}==set(NAMES)|set(MODULE_NAMES)|set(QUANT_NAMES)|set(PARAMETER_NAMES)|set(LOGITS_NAMES)
        distributions.append(shared['name_states'])
    assert distributions[0]==distributions[1]
    capture_proofs={'baseline':capture(root,'vision-baseline')};results={}
    for name in NAMES:
        folder=root/'items'/name.replace('.','_');original=originals[name];count=len(original['requests']);receipts={}
        for verb in ('show','inject','query','clean'):
            packet=read(folder/(verb+'.json'));assert packet['returncode']==packet['response']['exit_code']==0
            receipts[verb]=packet['response']
        baseline=[row for i in range(count) for row in raw_case(folder/'baseline',i)]
        verification=receipts['inject']['verification'];assert verification['status']=='HIT_AND_CONSUMER_PROVEN'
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
        bindings='16/38',open_names='38/65',name_states=distributions[0],results=results,capture_proofs=capture_proofs,
        vision_scope='ACTUAL_CONV3D_FORWARD_OOT_AND_CONSUMER',qualification_granted=False,seconds=state['elapsed_seconds'])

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
    result=review(root)
    result['baseline_wheel_sha256']=sha(baseline)
    pathlib.Path(sys.argv[2]).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('results','capture_proofs')}))
