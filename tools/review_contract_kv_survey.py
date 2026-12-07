"""Review raw KV observations without granting admission or mutation recovery."""
import collections
import json
import pathlib
import sys
from tools.review_contract_module_window import read,sha,audit


def reconstruct(root,summary,prefix):
    results=[]
    rows=read(root/summary);assert sorted(r['rank'] for r in rows)==[0,1]
    for row in rows:
        assert row['ok']
        report={k:v for k,v in row['value'].items() if k not in ('page_count','total_events','review')}
        report['pages']=[]
        for i in range(row['value']['page_count']):
            matches=[r for r in read(root/(prefix+'%05d.json'%i)) if r['rank']==row['rank']]
            assert len(matches)==1 and matches[0]['ok'];report['pages'].append(matches[0]['value'])
        results.append(report)
    return results


def review(root):
    from fault_injection.b3.environment import fingerprint
    from fault_injection.b3.contract_dataflow import capture_events
    from fault_injection.b3.kv_release_contracts import review as release_review
    from fault_injection.b3.kv_writer_fragment import writer_fragment
    from fault_injection.b3.kv_reader_fragment import reader_fragment
    from tools.review_contract_alias_window import raw_case
    state=read(root/'state.json');assert state['status']=='CAPTURED' and state['window_closed'] and not state['fault_active']
    for name,value in read(root/'SHA256SUMS.json').items():
        p=root/name;assert p.resolve().is_relative_to(root.resolve()) and sha(p)==value,name
    original=read(root/'c22-originals.json')['activation.swiglu_precision']
    indices=[next(i for i,b in enumerate(original['requests']) if b['max_tokens']==t) for t in (4,8)]
    for i in indices:assert raw_case(root/'baseline',i)==[original['stages']['baseline'][i]]
    reports=reconstruct(root,'capture-summary.json','capture-page-')
    releases=reconstruct(root,'release-capture-summary.json','release-capture-page-')
    output=[]
    for report,release in zip(reports,releases):
        assert report['sha256']==fingerprint({k:v for k,v in report.items() if k!='sha256'})
        assert report['complete'] and not report['errors'] and report['phase']=='baseline'
        proof=release_review(release)
        assert report['rank']==release['rank'] and report['boot_id']==release['boot_id']
        assert report['engine_id']==release['engine_id'] and report['engine_sources']==release['sources']
        notices={}
        for page in release['pages']:
            for e in page['events']:
                if e['kind']=='before_execute':
                    p=e['payload'];key=(p['request_id'],p['token_start'],p['token_count'])
                    assert key not in notices;notices[key]=p
        events=capture_events(report['pages']);opened={};counts=collections.Counter();errors=collections.Counter();samples={};sites=set();layouts=[]
        for end in events:
            if end['kind']=='kv_backend_begin':
                assert end['call'] not in opened;opened[end['call']]=end
            elif end['kind']=='kv_backend_end':
                begin=opened.pop(end['call']);p=begin['notice'];assert p==notices[(p['request_id'],p['token_start'],p['token_count'])]
                sites.add(begin['site'])
                if begin['block_table_layout'] not in layouts:layouts.append(begin['block_table_layout'])
                kind=begin['boundary'];counts[kind+'_observed']+=1
                if kind=='reader' and begin['mapping']['token_start']==0:
                    counts['prefill_reader_separate_contract']+=1;continue
                try:
                    (writer_fragment if kind=='writer' else reader_fragment)(events,begin,end)
                    counts[kind+'_fragment_passed']+=1
                except (ValueError,KeyError,AssertionError) as error:
                    key=kind+':'+str(error);errors[key]+=1
                    if key not in samples:
                        samples[key]=dict(begin=begin,end=end,operators=[e for e in events[begin['sequence']+1:end['sequence']] if e['kind']=='operator'])
        assert not opened and sites==set(report['roles']['attention.full_attention_backend'])
        output.append(dict(rank=report['rank'],counts=dict(counts),errors=dict(errors),samples=samples,sites=len(sites),
            block_table_layouts=layouts,block_table_sources=report['block_table_sources'],head_sources=report['head_sources'],
            engine_requests=len(proof['calls']),engine_proof_sha256=proof['sha256'],report_sha256=report['sha256']))
    assert output[0]['engine_proof_sha256']==output[1]['engine_proof_sha256']
    audit(read(root/'audit-final.json'))
    return dict(status='FRAGMENTS_OBSERVED' if not any(r['errors'] for r in output) else 'FRAGMENTS_UNPROVEN',
        ranks=output,source_manifest_sha256=state['source_manifest_sha256'],raw_manifest_sha256=sha(root/'SHA256SUMS.json'),
        baseline_bitwise_equal_to_c22=True,all_rank_audit_zero=True,seconds=state['elapsed_seconds'],
        head_ownership_proven=False,kv_mutation_recovery_proven=False,binding_granted=False,qualification_granted=False)


if __name__=='__main__':
    root,output,source,manifest,baseline=(pathlib.Path(x).resolve() for x in sys.argv[1:])
    assert sha(manifest)==read(root/'state.json')['source_manifest_sha256']
    for name,value in read(manifest).items():assert sha(source/name)==value,name
    assert sha(baseline)=='bd501c769f88b52910f0173efea769c3d2b714520f75c6cb08d6de66532000a8'
    sys.path[:0]=[str(source),str(source/'experiments/v11_20261206')]
    import fault_injection,dcatpfi_tools,experiments
    fault_injection.__path__=[str(source/'fault_injection'),str(baseline)+'/fault_injection']
    dcatpfi_tools.__path__=[str(source/'dcatpfi_tools')];experiments.__path__=[str(source/'experiments')]
    result=review(root);output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(status=result['status'],ranks=[{k:r[k] for k in ('rank','counts','errors','sites')} for r in result['ranks']])))
