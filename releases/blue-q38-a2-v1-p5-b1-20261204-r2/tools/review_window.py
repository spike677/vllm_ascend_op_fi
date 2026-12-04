"""Review immutable r2 originals, with exact r1 comparison for the three pilots."""
import argparse,hashlib,json,sys
from pathlib import Path

def load(path):return json.loads(Path(path).read_bytes())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def review(root,r1=None):
    root=Path(root);summary=load(root/'summary.json')
    partial=summary['status']=='USER_STOPPED_AFTER_CURRENT_ITEM'
    assert (summary['status']=='PASSED_AWAIT_INDEPENDENT_REVIEW' or partial) and summary['isolation_removed'] is True,'WINDOW_NOT_CLOSED'
    expected=summary['completed_rows'] if partial else summary['job']['demos']
    if partial:
        assert summary['final_audit_zero'] and summary['controller_stopped_after_child_cleanup']
        assert all(any(x['row']==r['row'] and x['mechanism']==r['mechanism'] for x in summary['job']['demos']) for r in expected)
    manifest=load(root/'source/manifest.json')
    optional=[v['sha256'] for n,v in manifest.items() if n.startswith('wheels/dcatpfi_effect-') and n.endswith('.whl')];assert len(optional)==1
    from dcatpfi_effect.comparison import exact_validation
    from dcatpfi_effect._vendor.effect_offline_summary import summarize
    closed=[]
    for line in (root/'service/product-calls.jsonl').read_text().splitlines():
        call=json.loads(line)
        if call['request'].get('action')!='disable':continue
        reply=call['response'];assert reply['exit_code']==0
        status=reply['recovery'];assert all(status['recovery'].get(k)is True for k in ('bytes_restored','resources_zero','canary_exact','restored'))
        assert status['counts']['complete'] and sorted(r['rank'] for r in status['ranks'])==[0,1]
        for row in status['ranks']:
            counts=row['counters'];assert row['state']=='KNOWN'
            assert all(type(counts.get(k))is int and counts[k]>=0 for k in ('observed','eligible','attempted','applied','changed','consumed','restored','failed'))
            assert counts['observed']>=counts['eligible'] and counts['eligible']==counts['attempted']==counts['applied']==counts['consumed']==counts['restored']
            assert counts['failed']==0 and counts['changed']<=counts['applied']
            assert counts['eligible']>0 or call['session']=='external.row12_lm_head_weight'
        archive=reply['detach']['evidence_archive']
        relative=archive['path'].split('/service/',1)[1]
        archive_path=root/'service'/relative
        assert archive_path.resolve().is_relative_to((root/'service').resolve())
        assert archive_path.stat().st_size==archive['bytes'] and sha(archive_path)==archive['sha256'],'CLOSURE_ARCHIVE_BYTES_CHANGED'
        closed.append(dict(mechanism=call['session'],ranks=status['ranks'],archive=reply['detach']['evidence_archive']))
    assert len(closed)==len(expected),'CLOSURE_COUNT_MISMATCH'
    results=[]
    for directory in sorted(root.glob('row-*')):
        if not directory.is_dir():continue
        run=load(directory/'run.json')
        assert run['status']=='PASSED_AWAIT_ORIGINAL_REVIEW' and run['active_at_end'] is False
        for command in run['commands']:
            for channel in ('stdout','stderr'):
                assert sha(directory/(command['label']+'.'+channel))==command[channel+'_sha256']
        audit=load(directory/'audit.json')
        assert sorted(r['rank'] for r in audit['ranks'])==[0,1]
        assert all(r[k]==0 for r in audit['ranks'] for k in ('leases','owners','bindings','wrappers'))
        assert not any(r['permit_present'] for r in audit['formal'])
        assert (directory/'baseline.txt').read_bytes()==(directory/'health.txt').read_bytes()
        value=dict(row=run['row'],mechanism=run['mechanism'],profile=run['profile'],audit_zero=True,health_text_exact=True,
                   answer_changed=run['answer_changed'],npu_smi_sha256=sha(directory/'npu-smi.stdout'),files={p.name:sha(p) for p in directory.iterdir() if p.is_file()})
        if run['measurement']:
            raw=load(directory/'measurement-report.json');assert raw['exit_code']==0
            result=raw['result'];record=result['record'];ref=result['control_evidence']
            trace_path=root/'service'/ref['path'];assert trace_path.resolve().is_relative_to((root/'service').resolve())
            assert sha(trace_path)==ref['sha256'] and trace_path.stat().st_size==ref['bytes']
            trace=load(trace_path)
            def fingerprints(phase):
                return {w['rank']:dict(hidden=w['phase']['hidden'],logits={(r['logical_request'],r['position']):r.get('sha256') or r['statistics']['fault_sha256'] for r in w['phase']['logits']}) for w in trace['phases'][phase]}
            baseline=fingerprints('baseline');assert sorted(baseline)==[0,1]
            assert all(v['hidden'] and v['logits'] for v in baseline.values())
            exact={p:fingerprints(p)==baseline for p in ('repeat1','off','health')};assert all(exact.values())
            assert all(w['cleanup_complete'] and not w['hook_removal_errors'] and not w['measurement_failure'] and w['retained_tensor_bytes']==0 for w in record['workers'])
            actual=summarize(record);assert actual==result['summary']
            value.update(summary=actual,hidden_and_logits_exact=exact)
            if r1 is not None and run['row'] in (7,14,18):
                matches=list(Path(r1).glob('evidence/owner-row'+str(run['row'])+'-*/measurement-report.json'));assert len(matches)==1
                old=load(matches[0])['result']['record'];comparison=exact_validation(record,old)
                assert comparison['status']=='EXACT_MATCH',comparison
                # Also compare each phase's hidden output bytes, beyond NLL/PPL.
                def hidden(r):return {w['rank']:{p['phase']:p['hidden'] for p in w['phases']} for w in r['workers']}
                assert hidden(record)==hidden(old),'R1_HIDDEN_BYTES_DIFFERENT'
                value.update(r1_comparison=comparison,r1_original_sha256=sha(matches[0]),r1_hidden_exact=True)
        results.append(value)
    assert {(r['row'],r['mechanism']) for r in results}=={(r['row'],r['mechanism']) for r in expected}
    return dict(status='PASSED',optional_wheel_sha256=optional[0],source_commit=summary['job']['source_commit'],implementation_sha256=summary['job']['implementation_sha256'],
                summary_sha256=sha(root/'summary.json'),rows=results,closures=closed,qualification_granted=False,
                partial_owner_stop=partial,scope='A2_QWEN38_TP2_R2_DEMONSTRATION')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--r1');p.add_argument('--output',required=True);a=p.parse_args()
    result=review(a.root,a.r1);Path(a.output).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8',newline='\n')
    print(json.dumps(dict(status=result['status'],rows=len(result['rows']),closures=len(result['closures']))))
