"""Review development 31/34 public receipts; never grants a deployment record."""
import argparse, gzip, hashlib, json
from pathlib import Path


def observations(value):
    if isinstance(value, dict):
        if 'coverage' in value and 'output' in value and 'phase' in value:
            yield value
        for child in value.values():
            yield from observations(child)
    elif isinstance(value, list):
        for child in value:
            yield from observations(child)


def review(path):
    raw=Path(path).read_bytes(); doc=json.loads(gzip.decompress(raw) if str(path).endswith('.gz') else raw)
    if doc.get('acceptance_scope')=='PRODUCT_FACADE_NONMATCHING_REAL_REQUEST':
        return review_nonmatching(doc,raw)
    results=[]; issues=[]
    if doc.get('status')!='PUBLIC_TWO_SCOPES_COMPLETED_PENDING_INDEPENDENT_REVIEW':
        issues.append('PUBLIC_PROTOCOL_NOT_COMPLETE')
    if len(doc.get('scopes',[]))!=2:issues.append('TWO_SCOPES_REQUIRED')
    for scope in doc.get('scopes',[]):
        rows={}
        for request in scope['requests']:
            for row in observations(request['result']):
                rows[row['phase']]=row
        item=dict(owner=scope['owner'],phases=list(rows),issues=[])
        if set(rows)!=set(('normal','fault','off','health')):
            item['issues'].append('FOUR_PHASES_REQUIRED');results.append(item);continue
        n,f,o,h=(rows[x] for x in ('normal','fault','off','health'))
        c=f['coverage'];item['coverage']=c
        if not (c['eligible']>0 and c['eligible']==c['attempted']==c['applied']==c['consumed']==c['restored'] and c['failed']==0 and 0<c['changed']<=c['applied']):item['issues'].append('COVERAGE_INVALID')
        item['off_health_exact']=n['output']==o['output']==h['output']
        item['fault_output_changed']=n['output']!=f['output']
        if not item['off_health_exact']:item['issues'].append('OFF_HEALTH_NOT_EXACT')
        if not item['fault_output_changed']:item['issues'].append('NETWORK_PROPAGATION_NOT_OBSERVED')
        item['resources_zero']=all(r.get('resources')==dict(leases=0,hooks=0,inflight=0) for r in rows.values())
        item['bytes_restored']=all(r.get('bytes_restored') is True for r in rows.values())
        if not item['resources_zero'] or not item['bytes_restored']:item['issues'].append('RESTORATION_UNPROVEN')
        effect=f['quant_rows_effect'];calls=effect['calls']
        if effect.get('observed')!=c['observed'] or effect.get('eligible')!=c['eligible'] or sum(x['observed'] for x in effect.get('ineligible_groups',[]))+len(calls)!=c['observed']:
            item['issues'].append('COMPRESSED_COVERAGE_INCONSISTENT')
        if sum(int(x.get('changed',0)>0) for x in calls)!=c['changed']:item['issues'].append('CHANGED_COUNT_INCONSISTENT')
        if not all(r.get('all_finite') is True for r in (n,o,h)):item['issues'].append('BASELINE_OR_RECOVERY_NONFINITE')
        item['consumers']=sorted({x['consumer_operator'] for x in calls if x.get('consumer_operator')})
        if len(calls)!=c['eligible'] or not all(x.get('consumed') and x.get('restored') and x.get('parameter_sha256_before')==x.get('parameter_sha256_after') for x in calls):item['issues'].append('CALL_PROOF_INCOMPLETE')
        if not item['consumers'] or not all(x.get('consumer_operator') for x in calls):item['issues'].append('CONSUMER_MISSING')
        if 'vllm::maybe_chunk_residual' in item['consumers']:item['issues'].append('METADATA_ONLY_OPERATOR_NOT_CONSUMER')
        item['mse_range']=[min(x['mse'] for x in calls),max(x['mse'] for x in calls)] if calls else None
        item['saturation_range']=[min(x['saturation_fraction'] for x in calls),max(x['saturation_fraction'] for x in calls)] if calls and all('saturation_fraction' in x for x in calls) else None
        errors=[x['relative_max_error'] for x in calls if 'relative_max_error' in x]
        item['relative_max_error_range']=[min(errors),max(errors)] if errors else None
        if errors and not all(0<x<1e-3 for x in errors):item['issues'].append('SPLITK_SMALL_ERROR_GATE_UNMET')
        request_rows={x['phase']:x for x in scope['requests']}
        item['fault_text_changed']=request_rows['normal'].get('text')!=request_rows['fault'].get('text')
        item['fault_top5_changed']=request_rows['normal'].get('logprobs')!=request_rows['fault'].get('logprobs')
        item['off_health_top5_exact']=request_rows['normal'].get('logprobs')==request_rows['off'].get('logprobs')==request_rows['health'].get('logprobs')
        missing=scope.get('negative_missing_permit',[]);creation=scope.get('negative_missing_permit_creation',[])
        item['negative_controls_passed']=bool(missing and creation and all(x.get('can_prepare') is False for x in missing)
            and all(x['prepare']['status'] in ('PROVIDER_UNAVAILABLE','REJECTED') and x['detach']['status']=='DETACHED' and x['snapshot'].get('ticket') is None for x in creation)
            and scope.get('negative_extra_advance')=='GROUP_PHASES_EXHAUSTED')
        if not item['negative_controls_passed']:item['issues'].append('NEGATIVE_CONTROL_UNPROVEN')
        item['cleanup']=scope.get('cleanup');item['fault_time_ratio']=scope.get('fault_time_ratio')
        if not item['cleanup'] or any(x.get('permit_remaining') or x.get('runtime_leases')!=0 or x.get('runtime_tenants')!=0 for x in item['cleanup']):item['issues'].append('FINAL_RESOURCES_UNPROVEN')
        results.append(item)
    if len({r['owner'] for r in results})!=2:issues.append('DISTINCT_OWNERS_REQUIRED')
    issues += [str(i)+':'+x for i,r in enumerate(results) for x in r['issues']]
    return dict(status='PASSED' if not issues else 'NOT_PASSED',issues=issues,mechanism=doc.get('mechanism'),scopes=results,source_manifest_sha256=doc.get('source_manifest_sha256'),receipt_sha256=hashlib.sha256(raw).hexdigest(),receipt_bytes=len(raw),qualification_granted=False)


def review_nonmatching(doc, raw):
    # This is solely the explicitly required M!=201 negative case. It does not
    # relax the positive split-K error gate or qualify the mechanism.
    issues=[];rows=[]
    if doc.get('status')!='PRODUCT_NONMATCHING_TWO_SCOPES_PASSED':issues.append('NEGATIVE_PROTOCOL_INCOMPLETE')
    if len(doc.get('prompt_token_ids',[]))!=200 or doc['quant_options'][0]['options']['token_count']!=201:issues.append('NEGATIVE_SHAPE_NOT_BOUND')
    scopes=doc.get('scopes',[])
    if len(scopes)!=2 or len({x['owner'] for x in scopes})!=2:issues.append('TWO_DISTINCT_OWNERS_REQUIRED')
    for i,scope in enumerate(scopes):
        local=[];requests=scope['status']['requests']
        if len(requests)!=1 or len(requests[0]['ranks'])!=1:local.append('TP1_REQUEST_SET_MISMATCH')
        rank=requests[0]['ranks'][0];c=rank['coverage']
        if not (c['observed']>0 and all(c[k]==0 for k in ('eligible','attempted','applied','changed','consumed','restored','failed'))):local.append('NONMATCHING_WROTE')
        effect=rank['quant_rows_effect'];excluded=effect['ineligible_groups']
        if effect['calls'] or sum(x['observed'] for x in excluded)!=c['observed'] or not any(x['reason']=='TOKEN_COUNT_NOT_MATCHED' for x in excluded):local.append('NONMATCHING_REASON_UNPROVEN')
        exact=scope['baseline_outputs']==scope['enabled_outputs']==scope['health_outputs']
        finite=all(len(r)==8 and all(x['finite'] for x in r) for r in scope['baseline_outputs'])
        if not exact or not finite:local.append('FULL_HIDDEN_LOGITS_NOT_EXACT_FINITE')
        top5=scope['baseline']['logprobs']==scope['user_request']['logprobs']==scope['health']['logprobs']
        if not top5:local.append('TOP5_NOT_EXACT')
        recovery=scope['disable'].get('recovery',{})
        clean=all(x==dict(leases=0,owners=0,bindings=0,permit_remaining=False) for x in scope['cleanup'])
        if recovery.get('restored') is not True or not clean or rank['resources']!=dict(leases=0,hooks=0,inflight=0):local.append('RECOVERY_UNPROVEN')
        rows.append(dict(owner=scope['owner'],coverage=c,hidden_logits_exact=exact,top5_exact=top5,resources_zero=clean,recovery=recovery,issues=local))
        issues += [str(i)+':'+x for x in local]
    if doc.get('observer_cleanup')!=[dict(readonly_hooks=0)]:issues.append('READONLY_OBSERVER_NOT_REMOVED')
    return dict(status='NEGATIVE_CASE_PASSED' if not issues else 'NOT_PASSED',case='M_200_DOES_NOT_MATCH_201',positive_acceptance=False,
        mechanism=doc['mechanism'],qualification_granted=False,issues=issues,scopes=rows,source_manifest_sha256=doc['source_manifest_sha256'],
        receipt_sha256=hashlib.sha256(raw).hexdigest(),receipt_bytes=len(raw))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('receipt');p.add_argument('--output');a=p.parse_args()
    result=review(a.receipt);text=json.dumps(result,indent=2)+'\n'
    if a.output:Path(a.output).write_text(text)
    print(text)
