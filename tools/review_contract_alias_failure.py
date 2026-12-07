"""Rebuild failed C11 output comparisons and clean evidence from sealed raw files."""
import json
import pathlib
import sys


def main(root, output, source, manifest, baseline):
    from tools.review_contract_module_window import read, sha, audit
    assert sha(manifest)==read(root/'state.json')['source_manifest_sha256']
    for name,value in read(manifest).items():assert sha(source/name)==value,'SOURCE_DRIFT:'+name
    assert sha(baseline)=='bd501c769f88b52910f0173efea769c3d2b714520f75c6cb08d6de66532000a8'
    sys.path[:0]=[str(source),str(source/'experiments/v11_20261206')]
    import fault_injection, dcatpfi_tools, experiments
    fault_injection.__path__=[str(source/'fault_injection'),str(baseline)+'/fault_injection']
    dcatpfi_tools.__path__=[str(source/'dcatpfi_tools')]
    experiments.__path__=[str(source/'experiments')]
    from tools.review_contract_alias_window import raw_case, capture
    from experiments.v11_20261206.contract_b_quant_cases import flatten_output
    state=read(root/'state.json')
    assert state['status']=='FAILED' and state['window_closed'] and not state['fault_active']
    for name,value in read(root/'SHA256SUMS.json').items():
        path=root/name;assert path.resolve().is_relative_to(root.resolve()) and sha(path)==value,'RAW_SHA:'+name
    name='attention.alias_write_loss';folder=root/'items'/name.replace('.','_')
    original=read(root/'c22-originals.json')[name]
    baseline_rows=[row for i in range(16) for row in raw_case(folder/'baseline',i)]
    assert baseline_rows==original['stages']['baseline']
    inject=read(folder/'inject.json');assert inject['returncode']==inject['response']['exit_code']==0
    verification=inject['response']['verification'];assert verification['status']=='HIT_AND_CONSUMER_PROVEN'
    fault=flatten_output(verification['fault']['output'])+[row for i in range(1,16) for row in raw_case(folder/'fault',i)]
    comparisons=[dict(case=i,exact=new==old,answers_equal=new['choices']==old['choices'],
        logits_equal=new['hashes']==old['hashes'],current_nonfinite=new['nonfinite'],c22_nonfinite=old['nonfinite'])
        for i,(new,old) in enumerate(zip(fault,original['stages']['fault']))]
    clean=read(folder/'clean.json');assert clean['returncode']==clean['response']['exit_code']==0
    audit(clean['response']['ranks'])
    counts=[]
    for row in clean['response']['ranks']:
        assert row['ok'] and row['value']['restored']
        targets=row['value']['final']['targets'];assert len(targets)==16
        assert all(t['applied']==t['consumed']>0 and t['failed']==0 for t in targets)
        counts.append(dict(rank=row['rank'],sites=16,applied_per_site=[t['applied'] for t in targets]))
    proof=capture(root,'attention_alias_write_loss-fault')
    restored_indices=[i for i in range(16) if (folder/'restored'/(str(i)+'.evidence.json')).exists()]
    restored=[row for i in restored_indices for row in raw_case(folder/'restored',i)]
    restored_complete=restored_indices==list(range(16))
    restored_equal=restored_complete and restored==baseline_rows==original['stages']['restored']
    result=dict(status='FAILED',failure=state['error'],source_manifest_sha256=sha(manifest),
        raw_manifest_sha256=sha(root/'SHA256SUMS.json'),cases=comparisons,
        baseline_equal_to_c22=True,exact_fault_cases=sum(x['exact'] for x in comparisons),
        actual_private_write_and_consumer=proof,counts=counts,standard_clean='PASSED',all_rank_audit_zero=True,
        restored_outputs_collected=restored_complete,restored_case_count=len(restored_indices),
        baseline_restored_equal=restored_equal,full_recovery_qualification=False,qualification_granted=False,
        seconds=state['elapsed_seconds'],clean_seconds=clean['seconds'],
        diagnosis='Fault outputs differ from c22; allocator dependence is a hypothesis, not a demonstrated cause.')
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:result[k] for k in ('status','exact_fault_cases','standard_clean','all_rank_audit_zero','restored_outputs_collected')}))


if __name__=='__main__':main(*(pathlib.Path(x).resolve() for x in sys.argv[1:]))
