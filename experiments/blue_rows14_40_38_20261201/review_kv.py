"""Review exact request-owned KV evidence, never qualify by final text alone."""
import hashlib,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent

def non_target_proven(e,row40=False):
    audit=e.get('non_target_byte_audit')
    if audit is not None:
        return (audit.get('method')=='SAME_STREAM_DEVICE_UINT8_EXACT' and
            audit.get('key_non_target_exact') is True and audit.get('value_non_target_exact') is True and
            len(audit.get('compared_bytes',[]))==2 and all(n>0 for n in audit['compared_bytes']) and
            0<audit.get('total_reserved_bytes',0)<=4*1024**3 and
            (row40 or audit.get('value_excluded_intervals')==[]))
    return (len(e.get('non_target_before',''))==64 and e.get('non_target_before')==e.get('non_target_after') and
            len(e.get('value_cache_before',''))==64 and e.get('value_cache_before')==e.get('value_cache_after'))

def review(root,variant=None):
    p=root/'evidence/report.json';d=json.loads(p.read_bytes());issues=[];rows=[]
    if variant is not None:d=d.get('reports',{}).get(variant,{})
    row40=d.get('variant','').startswith('row40_')
    saturation=d.get('variant','').endswith('_pre_saturating')
    def need(value,why):
        if not value:issues.append(why)
    need(d.get('status')=='TWO_OWNER_KV_COMPLETE_PENDING_REVIEW','RUN_NOT_COMPLETE')
    scopes=d.get('scopes',[]);need(len(scopes)==2,'TWO_OWNERS_REQUIRED')
    need(len({s.get('owner') for s in scopes})==2 and all(s.get('owner') for s in scopes),'DISTINCT_OWNERS')
    need(len(scopes)==2 and scopes[0].get('members')==scopes[1].get('members'),'SAME_WORKERS')
    neg=d.get('missing_permit',{});need(neg.get('exit_code')==4 and 'PERMIT' in str(neg.get('refusal_codes')),'MISSING_PERMIT')
    negatives=d.get('site_negatives',[])
    need({n.get('rank') for n in negatives}=={0,1},'SITE_NEGATIVES_RANKS')
    for n in negatives:
        need(n.get('unknown_mode')==('ROW40_UNKNOWN_MODE' if row40 else 'ROW14_UNKNOWN_MODE'),'UNKNOWN_MODE')
        need(n.get('wrong_layer')=='KV_TARGET_LAYER_NOT_FULL_ATTENTION','WRONG_LAYER')
        need(n.get('unowned_page')=='KV_SLOT_OUTSIDE_REQUEST','UNOWNED_PAGE')
    for i,s in enumerate(scopes):
        traces=[s.get(k,{}).get('trace',[]) for k in ['normal','fault','off','health']]
        need(bool(traces[0]) and traces[0]==traces[2]==traces[3],'FULL_HIDDEN_LOGITS_RESTORE')
        nonfinite=row40 and s.get('fault',{}).get('effect_kind')=='NONFINITE_LOGITS'
        if nonfinite:
            from kv_effect_evidence import completed_fault_request
            try:completed_fault_request(s['fault']['completion_proof'],traces[1],s['owner'])
            except (KeyError,RuntimeError):need(False,'NONFINITE_COMPLETION_PROOF')
            need(s['fault'].get('response_unavailable',{}).get('status')==400 and 'Out of range float values are not JSON compliant' in s['fault'].get('response_unavailable',{}).get('body',''),'NONFINITE_RESPONSE_ORIGIN')
        for phase_index,trace in enumerate(traces):
            need({r.get('rank') for r in trace}=={0,1},'TRACE_RANKS')
            for r in trace:
                for kind in ['hidden','logits']:
                    need(len(r.get(kind,[]))==16 and all(step and all((v.get('finite') or (nonfinite and phase_index==1)) and len(v.get('sha256',''))==64 for v in step) for step in r[kind]),'FULL_FINITE_TRACE')
        need(all(s.get('disable',{}).get('recovery',{}).get(k) for k in ['bytes_restored','resources_zero','canary_exact','restored']),'PRODUCT_RECOVERY')
        cleanup=s.get('cleanup',[]);need({r.get('rank') for r in cleanup}=={0,1} and all(r.get('leases')==r.get('owners')==0 for r in cleanup),'RESOURCE_AUDIT')
        states=s.get('status',{}).get('ranks',[]);need({r.get('worker',{}).get('rank') for r in states}=={0,1},'STATUS_RANKS')
        for r in states:
            state=r['response']['provider_state'];c=state.get('coverage',{});events=state.get('events',[]);regions=state.get('region_events',[])
            need(c.get('observed',0)>0 and 0<c.get('eligible',0)<=c['observed'] and all(c.get(k)==c.get('eligible') for k in ['attempted','applied','consumed','restored']) and c.get('failed')==0 and 0<c.get('changed',0)<=c.get('applied',-1),'EIGHT_COUNTS')
            skipped=[e for e in events if not e.get('eligible')]
            need(not skipped or (row40 and all(e.get('inapplicable')=='ROW40_NO_PREVIOUS_OWNED_UNLEASED_SLOT' and e.get('regions')==[] and all(e.get(k)==0 for k in ['eligible','attempted','applied','changed','consumed','restored','failed']) for e in skipped)),'INAPPLICABLE_CALL_PROOF')
            applied=[e for e in events if e.get('applied')]
            need(all(c[k]==sum(e[k] for e in events) for k in c),'COUNT_EVENT_SUM')
            need(len(state.get('selected_sites',[]))==16 and len(events)==256,'FULL_LAYER_PREFILL_DECODE_COVERAGE')
            need(all(e.get('non_target_exact') and non_target_proven(e,row40) for e in applied),'NON_TARGET_BYTES')
            need(bool(regions) and all(e.get('consumed')==e.get('restored')==1 and e.get('failed')==0 and e.get('before_sha256')==e.get('restored_sha256') for e in regions),'REGION_BYTES_CONSUMER')
            if row40:
                need(len(regions)==4*len(applied) and all(e.get('byte_exact') and e.get('after_sha256')==e.get('expected_sha256') for e in regions),'MISDIRECT_EXACT_BYTES')
                for call in applied:
                    need(call['source_slot'] in call['slot_mapping'] and call['source_slot']!=call['destination_slot'],'MISDIRECT_SLOT_RELATION')
                    same=call['source_slot']//128==call['destination_slot']//128
                    need(same if call['mode']=='in_block_offset' else not same,'MISDIRECT_BLOCK_MODE')
            else:
                need(all((e.get('saturation_allowed') and e.get('non_saturation_error_within_step') if saturation else e.get('error_within_element_step')) and e.get('changed_elements',-1)>=0 and e.get('mse',-1)>=0 for e in regions)
                     and any(e.get('changed_elements',0)>0 and e.get('mse',0)>0 for e in regions),'QUANTIZATION_ERROR_BOUND')
                if saturation:need(sum(e.get('saturated_elements',0) for e in regions)>0,'SATURATION_NOT_OBSERVED')
                if any('non_target_byte_audit' in e for e in events):need(all(e.get('reference_exact') and e.get('reference_sha256')==e.get('after_sha256') for e in regions),'CACHE_CPU_REFERENCE_EXACT')
            readers=state.get('readers',[]);need(len(readers)==len(regions) and all(e.get('device_read_completed') and e['block_table_position']*128+e['end']<=e['seq_len'] for e in readers),'REAL_FIA_READ')
            need(0<state.get('peak_backup_bytes',0)<=state.get('maximum_backup_bytes',0)<=4*1024**3,'BACKUP_BUDGET')
            if saturation or d.get('variant','').endswith('_pre'):need(all(e.get('pre_rope_reference',{}).get('source')=='PINNED_FUSED_KERNEL_IDENTITY_ROPE_CONTROL' for e in events),'PRE_ROPE_SOURCE')
            rows.append(dict(owner_index=i,rank=r['worker']['rank'],coverage=c,regions=len(regions),changed_elements=sum(e['changed_elements'] for e in regions),saturated_elements=sum(e.get('saturated_elements',0) for e in regions),peak_backup_bytes=state['peak_backup_bytes'],peak_including_audit=max(e.get('total_reserved_bytes',0) for e in events),max_abs_error=max(e.get('max_abs_error',0) for e in regions),max_mse=max(e.get('mse',0) for e in regions)))
        fixed=s.get('fixed_token_changes_by_rank',[])
        need({r.get('rank') for r in fixed}=={0,1} and all(len(r.get('positions',[]))==16 and any(p.get('probability_values_changed') or (nonfinite and p.get('nonfinite_logits') and p.get('probability_values_changed') is None) for p in r['positions']) for r in fixed),'ACTUAL_LOGPROB_VALUES_OR_APPROVED_NONFINITE_EFFECT')
    return dict(status='PASSED' if not issues else 'NOT_PASSED',issues=sorted(set(issues)),variant=d.get('variant'),summary=rows,report_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),source_manifest_sha256=d.get('source_manifest_sha256'),qualification_granted=False)

def review_suite(root):
    d=json.loads((root/'evidence/report.json').read_bytes())
    results={v:review(root,v) for v in d.get('reports',{})}
    expected={'row40_in_block','row40_cross_block'} if any(v.startswith('row40_') for v in results) else {f'row14_{fmt}_{gran}_{scale}' for fmt in ['int8','fp8'] for gran in ['token','head'] for scale in ['post','pre_saturating']}
    passed=d.get('status')=='ALL_VARIANTS_COMPLETE_PENDING_REVIEW' and set(results)==expected and all(r['status']=='PASSED' for r in results.values())
    return dict(status='PASSED' if passed else 'NOT_PASSED',variants=results,qualification_granted=False)

if __name__=='__main__':
    root=HERE/'evidence'/sys.argv[1]
    result=review_suite(root) if '--suite' in sys.argv else review(root)
    (HERE/(sys.argv[1]+'-review.json')).write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2));raise SystemExit(result['status']!='PASSED')
