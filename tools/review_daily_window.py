"""Independently rebuild daily results from sealed transport originals."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
NAMES=('activation.swiglu_precision','mlp.contribution_loss','norm.output_gain','projection.nonfinite',
    'norm.variance_over','norm.variance_under','activation.bitflip_sign','activation.bitflip_exponent',
    'activation.zero','activation.random','activation.precision','activation.nan','activation.inf',
    'projection.input_attenuation','quant.scale_overestimate','quant.activation_requant','quant.saturation',
    'quant.requant_path','quant.scale_transfer_corruption','quant.rounding_bias','quant.batch_scale_crowding')
MANIFEST='939dec1d9c596ab7d85bcf66f581cb94b0501609a324e53f46219bbef7e4922b'
ZERO=('active_hooks','kv_leases','method_pins','snapshots','native_regions','hccl_state','hccl_buffer_bytes','pending')
HISTORICAL_SHA={
    'a06':'6bf19fabcdbff0cbd33787ed6ad5708672c26de02968b00e9f79dd0ab8679907',
    'a19':'5802adea0279e1501c5df1f6b533f4e96d6daa2677422ec4879a41ab6d0c8c3d'}


def read(path):return json.loads(path.read_bytes())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def historical_identity(required,historical):
    # A subset run still loads both fixed source bundles before selecting its
    # cases. Validate every retained bundle, including unused ones.
    assert required<=set(historical)<=set(HISTORICAL_SHA),'C22_REFERENCE_SET'
    assert all(v['sha256']==HISTORICAL_SHA[k] for k,v in historical.items()),'C22_REFERENCE_IDENTITY'


def review_measurements(baseline,fault,restored):
    """Independent fixed-prefix aggregation, including B8 replica identity."""
    assert len(baseline)==len(fault)==len(restored)>0,'MEASUREMENT_COUNT'
    identity=lambda r:(r['question'],r.get('replica'),r['position'],r['token_id'],r['prefix_sha256'])
    assert len({identity(r) for r in baseline})==len(baseline),'MEASUREMENT_DUPLICATE_REFERENCE'
    for b,f,r in zip(baseline,fault,restored):
        assert identity(b)==identity(f)==identity(r),'MEASUREMENT_REFERENCE_CHANGED'
        assert b['rank_scores']==r['rank_scores'],'MEASUREMENT_LOGITS_NOT_RESTORED'
    def metric(rows):
        if any(r['score']['status']!='FINITE' for r in rows):
            return dict(status='UNDEFINED_NONFINITE_LOGITS',nll=None,ppl=None)
        values=[r['score']['logprob'] for r in rows]
        assert all(type(v) in (int,float) and math.isfinite(v) for v in values),'FINITE_SCORE_INVALID'
        nll=-sum(values)/len(values)
        return dict(status='FINITE',nll=nll,ppl=math.exp(nll) if nll<709 else None)
    b,f,r=map(metric,(baseline,fault,restored))
    delta=f['nll']-b['nll'] if f['nll'] is not None and b['nll'] is not None else None
    return dict(status='RESTORED',baseline=b,fault=f,restored=r,delta_nll=delta,
        ppl_ratio=math.exp(delta) if delta is not None and delta<709 else None)


def audit(rows):
    assert sorted(r['rank'] for r in rows)==[0,1],'AUDIT_RANK_SET'
    for row in rows:
        assert row['ok'],'AUDIT_RPC'
        value=row['value'].get('audit',row['value'])
        assert value['owner'] is None and value['recovery_required'] is False,'AUDIT_OWNER'
        assert all(type(value[k]) is int and value[k]==0 for k in ZERO),'AUDIT_NOT_ZERO'


def flatten(output):
    assert sorted(r['rank'] for r in output['logits'])==[0,1],'LOGITS_RANK_SET'
    count=len(output['logits'][0]['requests']);indices=set(range(count));result=[]
    for rank in output['logits']:
        assert len(rank['requests'])==count and {tuple(r['index']) for r in rank['requests']}=={(i,) for i in indices},'LOGITS_CHOICE_JOIN'
    choices=output['choices']
    assert output['nonfinite'] or (len(choices)==count and {c['index'] for c in choices}==indices),'CHOICE_COVERAGE'
    for i in range(count):
        hashes=[]
        for rank in sorted(output['logits'],key=lambda r:r['rank']):
            steps=next(r['steps'] for r in rank['requests'] if r['index']==[i])
            assert steps and all(s.get('request_row_join') is True for s in steps),'LOGITS_FRAME_JOIN'
            values=[s['logits_sha256'] for s in steps]
            assert all(len(h)==64 and set(h)<=set('0123456789abcdef') for h in values),'LOGITS_HASH'
            hashes.append(dict(rank=rank['rank'],steps=values))
        assert hashes[0]['steps']==hashes[1]['steps'],'RANK_LOGITS_DIFF'
        choice=[{k:c.get(k) for k in ('index','text','message','finish_reason')} for c in choices if c['index']==i]
        result.append(dict(choices=choice,nonfinite=output['nonfinite'],hashes=hashes))
    return result


def raw(folder,index,expected):
    from dcatpfi_tools.b3_inject_proof import output_fingerprint
    request=read(folder/(str(index)+'.request.json'));rid=request.pop('request_id')
    assert request==expected,'REQUEST_OR_SEED_CHANGED'
    response=read(folder/(str(index)+'.response.json'));ranks=read(folder/(str(index)+'.evidence.json'))
    count=len(request['prompt']) if isinstance(request['prompt'],list) else 1
    output=output_fingerprint(response,ranks,[0,1],request_id='cmpl-'+rid,expected_choices=count)['result']
    return flatten(output)


def review(root,*,allow_interrupted=False):
    state=read(root/'state.json')
    interrupted=allow_interrupted and state['status']=='FAILED'
    assert state['window_closed'] and state['isolation_removed'],'WINDOW_NOT_CLOSED'
    if not interrupted:
        assert not state['fault_active'],'WINDOW_NOT_CLOSED_CLEAN'
        assert state['status'] in ('PASSED','COMPLETED_WITH_ITEM_FAILURES','WINDOW_BUDGET_CHECKPOINT') and not state.get('recovery_required'),'WINDOW_FAILED'
    assert state['source_manifest_sha256']==MANIFEST,'CANDIDATE_CHANGED'
    sealed=read(root/'SHA256SUMS.json')
    for name,digest in sealed.items():
        path=root/name;assert path.resolve().is_relative_to(root.resolve()),'MANIFEST_PATH_ESCAPE'
        assert sha(path)==digest,'ORIGINAL_SHA:'+name
    originals=read(root/'c22-originals.json')
    historical=read(root/'c22-original-manifests-review.json')
    required={Path(r['root'].replace(chr(92),'/')).parent.parent.name for r in originals.values()}
    historical_identity(required,historical)
    planned=set(state.get('planned_names',NAMES));remaining=set(state.get('remaining_names',[]))
    group=state.get('group','r1')
    if group=='r1':allowed=set(NAMES)
    else:
        from daily_group_cases import names
        allowed=set(names(group))
    assert planned<=allowed and set(originals)==planned==set(state['completed'])|set(state['failed_items'])|remaining,'NAME_COVERAGE'
    assert not remaining&(set(state['completed'])|set(state['failed_items'])),'COMPLETED_STILL_PENDING'
    assert not set(state['completed'])&set(state['failed_items']),'DUPLICATE_RESULT'
    results={}
    for name in state['completed']:
        folder=root/'items'/name.replace('.','_');expected=originals[name]['requests'];receipts={}
        for verb in ('show','inject','query','clean'):
            receipt=read(folder/(verb+'.json'))
            assert receipt['returncode']==receipt['response']['exit_code']==0,(name,verb)
            receipts[verb]=receipt['response']
        verification=receipts['inject']['verification']
        from daily_result_policy import verification as check_verification,targets as check_targets
        warned=check_verification(verification)
        baseline=[r for i,request in enumerate(expected) for r in raw(folder/'baseline',i,request)]
        fault=flatten(verification['fault']['output'])+[r for i in range(1,len(expected)) for r in raw(folder/'fault',i,expected[i])]
        restored=[r for i,request in enumerate(expected) for r in raw(folder/'restored',i,request)]
        assert len(baseline)==len(fault)==len(restored)==16,'CASE_COVERAGE'
        assert baseline==restored,'RESTORATION_NOT_BITWISE'
        assert any(b!=f for b,f in zip(baseline,fault)),'NO_EFFECT'
        query=receipts['query']['ranks'];assert sorted(r['rank'] for r in query)==[0,1],'QUERY_RANK_SET'
        if group=='r1':check_targets(receipts['query'],verification)
        else:
            from daily_group_cases import check_counts
            check_counts(group,name,receipts['query'],fault)
        counts=[]
        for row in query:
            value=row['value'];targets=value['targets']
            assert row['ok'] and not value['failure'] and targets,'TARGETS_OR_RUNTIME_FAILED'
            counts.append(dict(rank=row['rank'],targets=len(targets),applied=sum(t['applied'] for t in targets),consumed=sum(t['consumed'] for t in targets),failed=sum(t['failed'] for t in targets)))
        audit(read(folder/'audit.json'))
        result=dict(status='INDEPENDENTLY_PASSED',cases=16,same_instance_bitwise_restored=True,audit_zero=True,
            answer_changed=[r['choices'] for r in baseline]!=[r['choices'] for r in fault],counts=counts,
            consumer_verification=verification['status'],unrecognized_reader_targets=sorted(warned),
            cross_image_c22={stage:dict(equal=rows==originals[name]['stages'][stage],different_choices=[i for i,(x,y) in enumerate(zip(rows,originals[name]['stages'][stage])) if x!=y]) for stage,rows in [('baseline',baseline),('fault',fault),('restored',restored)]},
            inject_seconds=read(folder/'inject.json')['seconds'],clean_seconds=read(folder/'clean.json')['seconds'])
        metric_path=folder/'effect-report.json'
        if metric_path.exists():
            directory=folder/'effect-validation4'
            metric=review_measurements(*(read(directory/(stage+'.json')) for stage in ('baseline','fault','restored')))
            saved=read(metric_path)
            for key in ('delta_nll','ppl_ratio','baseline','fault','restored'):assert metric[key]==saved[key],'MEASUREMENT_REPLAY_DIFF'
            result.update(delta_nll=metric['delta_nll'],ppl_ratio=metric['ppl_ratio'],measurement_status=metric['status'])
        else:result.update(delta_nll=None,ppl_ratio=None,measurement_status='PENDING_VALIDATION4')
        results[name]=result
    failures={}
    for name in state['failed_items']:
        folder=root/'items'/name.replace('.','_');record=read(folder/'first-error.json')
        assert record.get('continued') and record.get('recovery_proven') and not record.get('recovery_required'),'FAILED_ITEM_UNRECOVERED'
        failures[name]=record
    if not interrupted:audit(read(root/'audit-final.json'))
    teardown_failures=[r for r in read(root/'restoration.json') if r['exit_code']!=0]
    return dict(status='PARTIAL_INTERRUPTED_NOT_WINDOW_PASS' if interrupted else 'REVIEWED_WITH_TEARDOWN_FAILURES' if teardown_failures else 'PASSED' if not failures else 'REVIEWED_WITH_ITEM_FAILURES',source_manifest_sha256=MANIFEST,
        window=root.name,profile=state['profile'],raw_manifest_sha256=sha(root/'SHA256SUMS.json'),
        passed=len(results),failed=len(failures),results=results,failures=failures,remaining_names=sorted(remaining),seconds=state['elapsed_seconds'],
        current_deployment_open_names=0,qualification_granted=False,teardown_complete=not teardown_failures,
        teardown_failures=teardown_failures,window_passed=not interrupted and not failures and not teardown_failures and not remaining,
        interruption=dict(first_error=state.get('first_error'),unconfirmed_item=state.get('item'),
            recovery_required=state.get('recovery_required'),fault_active=state.get('fault_active')) if interrupted else None)


def main():
    global MANIFEST
    p=argparse.ArgumentParser();p.add_argument('window');a=p.parse_args()
    folder=ROOT/'.codex-tmp/daily-20261209'/a.window
    state=read(folder/'originals'/a.window/'state.json')
    revision=state['candidate'];assert revision.replace('-','').isalnum(),'CANDIDATE_NAME'
    candidate=ROOT/'.codex-tmp/contracts-candidates'/revision;manifest=candidate/'source-manifest.json'
    MANIFEST=read(candidate/'prepare.json')['source_manifest_sha256']
    assert sha(manifest)==MANIFEST
    for name,h in read(manifest).items():assert sha(candidate/'source'/name)==h,'CANDIDATE_SOURCE_DRIFT:'+name
    sys.path.insert(0,str(candidate/'source'))
    import dcatpfi_tools
    dcatpfi_tools.__path__=[str(candidate/'source/dcatpfi_tools')]
    folder=ROOT/'.codex-tmp/daily-20261209'/a.window
    result=review(folder/'originals'/a.window)
    (folder/'independent-review.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('results','failures')},ensure_ascii=False))


if __name__=='__main__':main()
