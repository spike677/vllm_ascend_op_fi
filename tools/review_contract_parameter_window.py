"""Independently rebuild real parameter-byte and numerical restoration proofs."""
import pathlib
import sys
from tools.review_contract_module_window import read,sha,audit,checked_hashes,NAMES as MODULE_NAMES
from tools.review_contract_quant_window import raw_case,C22_MANIFESTS,NAMES as QUANT_NAMES

NAMES=('weight.requant_bias','weight.sign_corruption','lm_head.vocabulary_collapse','weight.scale_corruption',
       'weight.bitflip_sign','weight.zero','weight.random','weight.precision')


def capture(root,label):
    from fault_injection.b3.parameter_contracts import review
    rows=read(root/(label+'-capture-summary.json'));assert sorted(r['rank'] for r in rows)==[0,1];results=[]
    for row in rows:
        assert row['ok'];report={k:v for k,v in row['value'].items() if k not in ('page_count','total_events','review')};report['pages']=[]
        for i in range(row['value']['page_count']):
            values=read(root/(label+'-capture-page-%05d.json'%i));values=[r for r in values if r['rank']==row['rank']]
            assert len(values)==1 and values[0]['ok'];report['pages'].append(values[0]['value'])
        proof=review(report);results.append(dict(rank=row['rank'],parameters=len(proof['parameters']),frames=proof['frames'],
            report_sha256=report['sha256'],counts=report['counts'],vocabulary_guards=report['vocabulary_guards']))
    return results


def review(root):
    from experiments.v11_20261206.contract_b_quant_cases import flatten_output
    from experiments.v11_20261206.contract_b_parameter_cases import recovery
    from fault_injection.b3.vocabulary_contract import review as review_vocab
    from fault_injection.b3.environment import fingerprint
    state=read(root/'state.json');assert state['status']=='PASSED' and state['window_closed'] and not state['fault_active']
    manifest=read(root/'SHA256SUMS.json')
    for name,value in manifest.items():
        path=root/name;assert path.resolve().is_relative_to(root.resolve());assert sha(path)==value,'RAW_SHA:'+name
    originals=read(root/'c22-originals.json');assert set(originals)==set(state['completed'])==set(NAMES)
    assert {k:v['sha256'] for k,v in read(root/'c22-original-manifests-review.json').items()}==C22_MANIFESTS
    catalogue=read(root/'catalogue-after-binding.json');assert sorted(r['rank'] for r in catalogue['ranks'])==[0,1]
    distributions=[]
    for row in catalogue['ranks']:
        assert row['ok'];shared=row['value']['shared_contracts'];assert shared['bound_contracts']==13
        assert {n for n,v in shared['public_names'].items() if v['allowed']}==set(NAMES)|set(MODULE_NAMES)|set(QUANT_NAMES)
        distributions.append(shared['name_states'])
    assert distributions[0]==distributions[1]
    probe=read(root/'parameter-probe.json');assert probe['exit_code']==0
    descriptors=[]
    for row in probe['ranks']:
        assert row['ok'];v=row['value'];assert v['sha256']==fingerprint({k:value for k,value in v.items() if k!='sha256'})
        assert not v['live_parameter_mutation_recovery_tested'];descriptors.append(v['local_vocabulary'])
        for parameter in v['parameters']:
            if 'probe' not in parameter:
                local=review_vocab([r['value']['local_vocabulary'] for r in probe['ranks']],[0,1],[10,11,12])
                assert parameter['site']=='language_model.lm_head' and parameter['parameter']=='weight'
                assert parameter['zero_write_proven'] is True and parameter['local_rows']==[]
                assert local['by_rank'][str(row['rank'])]['zero_write_proven']
                continue
            p=parameter['probe'];assert p['original_bytes_unchanged'] and p['status']=='PRIVATE_ROUNDTRIP_PASSED'
            assert p['private_recovery']['before_sha256']==p['private_recovery']['restored_sha256']!=p['private_changed_sha256']
    ownership=review_vocab(descriptors,[0,1],[10,11,12])
    captures={'baseline':capture(root,'parameter-baseline')};results={}
    for name in NAMES:
        folder=root/'items'/name.replace('.','_');original=originals[name];receipts={}
        for verb in ('show','inject','query','clean'):
            value=read(folder/(verb+'.json'));assert value['returncode']==value['response']['exit_code']==0
            receipts[verb]=value['response']
        baseline=[row for i in range(16) for row in raw_case(folder/'baseline',i)]
        verification=receipts['inject']['verification'];assert verification['status']=='HIT_AND_CONSUMER_PROVEN'
        fault=flatten_output(verification['fault']['output'])+[row for i in range(1,16) for row in raw_case(folder/'fault',i)]
        restored=[row for i in range(16) for row in raw_case(folder/'restored',i)]
        assert len(baseline)==len(fault)==len(restored)==16 and baseline==restored
        assert any(a!=b for a,b in zip(baseline,fault)),'NO_EFFECT:'+name
        for stage,rows in (('baseline',baseline),('fault',fault),('restored',restored)):
            assert rows==original['stages'][stage],'C22_DIFFER:'+name+':'+stage
            for row in rows:checked_hashes(row['hashes'])
        snapshots=read(folder/'physical-fault-snapshots.json');recovery(snapshots,receipts['clean'])
        query=receipts['query']['ranks'];assert sorted(r['rank'] for r in query)==[0,1];counts=[]
        for row in query:
            v=row['value'];assert row['ok'] and not v['failure'] and v['targets']
            for t in v['targets']:
                assert t['consumed']>0 and t['failed']==0
                if t['applied']==0:
                    assert name=='lm_head.vocabulary_collapse' and ownership['by_rank'][str(row['rank'])]['zero_write_proven']
                    assert set(v['vocabulary_guards'].values())=={'TARGET_VOCAB_ROWS_OWNED_BY_OTHER_RANK'}
                else:assert t['applied']>0
            counts.append(dict(rank=row['rank'],targets=len(v['targets']),applied=sum(t['applied'] for t in v['targets']),
                consumed=sum(t['consumed'] for t in v['targets']),failed=0))
        audit(read(folder/'audit.json'));captures[name]=capture(root,name.replace('.','_')+'-fault')
        results[name]=dict(status='PASSED',cases=16,counts=counts,full_logits_equal_to_c22=True,
            physical_parameter_bytes_restored=True,baseline_restored_equal=True,
            inject_seconds=read(folder/'inject.json')['seconds'],clean_seconds=read(folder/'clean.json')['seconds'])
    audit(read(root/'audit-final.json'))
    return dict(status='PASSED',source_manifest_sha256=state['source_manifest_sha256'],raw_manifest_sha256=sha(root/'SHA256SUMS.json'),
        bindings='13/38',open_names='29/65',name_states=distributions[0],results=results,capture_proofs=captures,
        vocabulary=ownership,qualification_granted=False,seconds=state['elapsed_seconds'])


if __name__=='__main__':
    import json
    root=pathlib.Path(sys.argv[1]);source=pathlib.Path(sys.argv[3]).resolve();manifest=pathlib.Path(sys.argv[4])
    assert sha(manifest)==read(root/'state.json')['source_manifest_sha256']
    for name,value in read(manifest).items():assert sha(source/name)==value,'SOURCE_DRIFT:'+name
    sys.path[:0]=[str(source),str(source/'experiments/v11_20261206')]
    import fault_injection,dcatpfi_tools,experiments
    fault_injection.__path__=[str(source/'fault_injection')];dcatpfi_tools.__path__=[str(source/'dcatpfi_tools')]
    experiments.__path__=[str(source/'experiments')]
    result=review(root);pathlib.Path(sys.argv[2]).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('results','capture_proofs','vocabulary')}))
