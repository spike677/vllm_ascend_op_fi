"""Review a failed KV capture without promoting partial runs to passing items."""
import json
import pathlib
import sys
from tools.review_contract_module_window import read,sha
from tools.review_contract_kv_window import capture


def review(root):
    state=read(root/'state.json')
    assert state['status']=='FAILED' and state['window_closed'] and not state['fault_active']
    for name,digest in read(root/'SHA256SUMS.json').items():
        path=root/name;assert path.resolve().is_relative_to(root.resolve()) and sha(path)==digest,name
    folders=list((root/'items').iterdir());assert len(folders)==1
    folder=folders[0];packet=read(folder/'clean.json')
    assert packet['returncode']==packet['response']['exit_code']==0
    ranks=[]
    for row in packet['response']['ranks']:
        value=row['value'];assert row['ok'] and value['restored']
        final=value['final'];audit=final['audit']
        assert not audit['recovery_required'] and all(audit[k]==0 for k in
            ('active_hooks','kv_leases','method_pins','snapshots','native_regions','pending'))
        proofs=final['kv_restore_proofs']
        assert proofs and all(p['before_sha256']==p['restored_sha256']
            and p['boundary']=='ACTUAL_ENGINE_BEFORE_FREE' for p in proofs)
        assert len(final['targets'])==16 and all(t['applied']>0 and t['consumed']>0 and t['failed']==0 for t in final['targets'])
        ranks.append(dict(rank=row['rank'],restored_regions=len(proofs),all_hashes_restored=True,
            targets=len(final['targets']),counts=sorted({tuple(t[k] for k in ('applied','consumed','failed')) for t in final['targets']})))
    assert sorted(r['rank'] for r in ranks)==[0,1]
    catalogue=read(root/'catalogue-after-binding.json')
    assert sorted(r['rank'] for r in catalogue['ranks'])==[0,1]
    assert all(r['ok'] and r['value']['shared_contracts']['bound_contracts']==8
        and sum(bool(v['allowed']) for v in r['value']['shared_contracts']['public_names'].values())==10 for r in catalogue['ranks'])
    return dict(status='FAILED_OBSERVATION_JOIN',source_manifest_sha256=state['source_manifest_sha256'],
        seconds=state['elapsed_seconds'],raw_manifest_sha256=sha(root/'SHA256SUMS.json'),ranks=ranks,
        current_process_at_binding=dict(contracts=8,open_names=10),complete_16_case_recovery=False,
        qualification_granted=False,failure=state['error'],
        offline_repair_replay=dict(baseline=capture(root,'kv-baseline'),
            fault=capture(root,folder.name+'-fault',packet['response']['ranks'][0]['value']['final']['recipe']['name'])))


if __name__=='__main__':
    root,output,source,manifest,baseline=(pathlib.Path(x).resolve() for x in sys.argv[1:])
    for name,digest in read(manifest).items():assert sha(source/name)==digest,name
    assert sha(baseline)=='bd501c769f88b52910f0173efea769c3d2b714520f75c6cb08d6de66532000a8'
    sys.path[:0]=[str(source),str(source/'experiments/v11_20261206')]
    import fault_injection,dcatpfi_tools,experiments
    fault_injection.__path__=[str(source/'fault_injection'),str(baseline)+'/fault_injection']
    dcatpfi_tools.__path__=[str(source/'dcatpfi_tools')];experiments.__path__=[str(source/'experiments')]
    result=review(root);result['offline_repair_source_manifest_sha256']=sha(manifest)
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('offline_repair_replay','failure')}))
