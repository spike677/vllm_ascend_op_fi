"""Review a closed QSA producer run offline. No product import changes a receipt."""
import hashlib
import io
import json
from pathlib import Path
import tarfile
import zipfile

from tools.service_validation.dedicated_review import review_cycle, require


def sha(data):
    return hashlib.sha256(data).hexdigest()


def amount(x):
    return type(x) is int and x >= 0


def validate_operand(report,mode,readers=None):
    if mode=='previous_scale':
        from fault_injection.b3.service_quant_roles import verify_scale_edge
        require(readers is not None,'SCALE_PREDECESSOR_SITE')
        return verify_scale_edge(report,readers)
    ev=report['events']
    changed=sum(report['changed_rows'].values())
    require(report['recovery_required'] is False and ev['intact_pairs']==report['readers'],
            'UNCERTAIN_INPUT')
    if mode=='previous':
        require(ev.get('scaled_rows',0)==0 and
                ev['borrowed_rows']==changed==ev['restored_rows']<=ev.get('eligible_pairs',0)
                <=ev['valid_rows_read']//2, 'RESTORE_COUNT')
    else:
        require(mode=='transfer' and not ev.get('borrowed_rows',0) and
                ev['scaled_rows']==changed and amount(ev.get('zero_multipliers',0)) and
                changed+ev.get('zero_multipliers',0)==ev['valid_rows_read'] and
                (not ev.get('zero_multipliers') or
                 report.get('affected')==['gate','down'] and 'zero_down' in report.get('packet_facts',{})),
                'TRANSFER_COUNT')
    return {k:ev[k] for k in ('intact_pairs','borrowed_rows','eligible_pairs','restored_rows','scaled_rows')
            if k in ev}


def production(report, paths, shared_scale, *, resident=False, capacity=8):
    """Each observed physical reader must resolve to a declared reader."""
    ev = report['events']
    reads, valid, changed = (report[k] for k in ('physical_reads','valid_rows','changed_rows'))
    physical = report['physical_rows']
    multi, multi_delta = report['multi_reads'], report['multi_changed_rows']
    require(set(reads) == set(valid) == set(changed) == set(physical) == paths and
            set(multi) == set(multi_delta) <= paths and not report['unobserved'], 'READER_SET')
    require(not report['open_step'] and report['first_failure'] is None and
            report['attempts']['failed'] == ev.get('failed',0) == 0, 'UNCLOSED')
    require(all(amount(n) for fields in (ev,reads,valid,changed,physical,multi,multi_delta,
                report['routes'],report['route_sizes'],report['producer_members'])
                for n in fields.values()), 'COUNTERS')
    for p in paths:
        require(0 < reads[p] <= valid[p] <= physical[p] and
                multi.get(p,0) <= reads[p] and multi_delta.get(p,0) <= changed[p] <= valid[p],
                'ROW_SCOPE')
        require(not multi_delta.get(p,0) or multi.get(p,0), 'MISSING_BATCH')
        if shared_scale:
            require(multi_delta.get(p,0) == changed[p], 'B1_CHANGE')
    routes = report['routes']
    require(set(routes) <= {'local','shared'} and
            all(sum(c for k,c in report['route_sizes'].items() if k.startswith(path+'/')) == n
                for path,n in routes.items()), 'DISPATCH')
    total, co = ev['producers'], report['producer_members']
    require(amount(capacity) and capacity>0 and all(str(n).isdigit() and 1 <= int(n) <= capacity for n in co) and
            sum(co.values()) == sum(routes.values()) == sum(report['route_sizes'].values()) ==
            total == ev['closed_producers'] and ev['declared_reads'] == ev['readers'] ==
            total + routes.get('shared',0) == sum(reads.values()) == report['readers'] and
            sum(valid.values()) == ev['valid_rows_read'], 'PRODUCER_READ_RELATION')
    single = co.get('1',0)
    require(ev.get('NOT_CO_SCHEDULED',0) == (single if shared_scale else 0), 'SKIP_RELATION')
    hits = ev.get('changed_reads',0)
    require(sum(v>0 for v in changed.values()) <= hits <= sum(changed.values()),'ACTIVATION_HITS')
    if resident:
        require(not shared_scale and hits==sum(changed.values())==0
                and ev['persistent_reads']==ev['readers']
                and ev['persistent_rows']==ev['valid_rows_read'],'PERSISTENT_ACTIVATIONS')
        hits=ev['persistent_reads']
    require(hits <= report['readers'] and
            report['attempts'] == dict(attempts=report['readers'],hits=hits,
             skips=report['readers']-hits,consumed=report['readers'],failed=0), 'ACCOUNTING')
    return dict(producers=total, reads=report['readers'], hits=hits, routes=routes,
                physical_rows=sum(physical.values()), valid_rows=sum(valid.values()),
                changed_rows=sum(changed.values()), multi_changed_rows=sum(multi_delta.values()),
                path_changes=changed, without_change=sorted(p for p in paths if not changed[p]),
                members=co, sizes=report['route_sizes'], skipped_single=ev.get('NOT_CO_SCHEDULED',0))


def classify_reads(report, paths, shared_scale, prior):
    """Join route, real consumer and change. A large request alone proves none."""
    groups=report['reader_routes']
    require(set(groups)==paths, 'ROUTED_PATH')
    sizes=report['route_sizes']
    totals={key:0 for key in sizes}
    fields={'calls':'physical_reads','rows':'physical_rows','valid':'valid_rows',
            'changed':'changed_rows','multi':'multi_reads','multi_changed':'multi_changed_rows'}
    for path,parts in groups.items():
        require(set(prior.get(path,{}))<=set(parts)<=set(sizes),'ROUTE_KEYS')
        for k,record in parts.items():
            route,band=k.split('/')
            require(route in ('local','shared') and band in ('1','2-254','255','256','257','258+')
                    and set(record)==set(fields) and all(amount(count) and
                    prior.get(path,{}).get(k,{}).get(f,0)<=count
                    for f,count in record.items()), 'ROUTE_COUNTS')
            require(0<record['calls']<=record['valid']<=record['rows'] and
                    record['multi_changed']<=record['changed']<=record['valid'] and
                    record['multi']<=record['calls'] and (record['multi'] or not record['multi_changed'])
                    and (not shared_scale or record['changed']==record['multi_changed']), 'ROUTE_ROWS')
            totals[k]+=record['calls']
        for column,target in fields.items():
            require(sum(v[column] for v in parts.values())==report[target].get(path,0),
                    'ROUTE_RECONCILE')
    require(all(totals[k]==n*(2 if k.startswith('shared/') else 1)
                for k,n in sizes.items()),'ROUTE_READERS')
    return {k:dict(paths=sum(k in a for a in groups.values()),
                   changed_paths=sum(a.get(k,{}).get('changed',0)>0 for a in groups.values()),
                   changed_rows=sum(a.get(k,{}).get('changed',0) for a in groups.values()),
                   physical_rows=sum(a.get(k,{}).get('rows',0) for a in groups.values()),
                   multi_changes=sum(a.get(k,{}).get('multi_changed',0) for a in groups.values()))
            for k in sizes}


def v41_axis(report,dispatch,previous):
    """Cross-check observed reads against real scheduled and replay axes (B1)."""
    axis=report['query_axis']
    counts=axis['counts']
    keys={'full_reads','full_rows','compacted_steps','compacted_reads','compacted_rows','excluded_rows'}
    require(set(counts)<=keys and all(amount(n) for n in counts.values())
            and all(counts.get(k,0)>=v for k,v in previous.items()),'V41_AXIS_COUNTERS')
    rows=report['valid_rows']
    require(rows==report['physical_rows'] and
            sum(rows.values())==counts['full_rows']+counts.get('compacted_rows',0) and
            sum(report['physical_reads'].values())==counts['full_reads']+counts.get('compacted_reads',0),
            'V41_AXIS_READS')
    plan=dispatch['replay']
    sample=axis['sample']
    if counts.get('compacted_steps',0):
        from fault_injection.b3.service_v41_rows import SOURCES
        from fault_injection.b3.service_nonfinite_shared import REPLAY,REPLAY_SHA
        require(plan and plan['sources']=={**SOURCES,REPLAY:REPLAY_SHA}
                and 0<plan['start']<len(dispatch['readers'])
                and sample['layer']==plan['start']
                and sample['scheduled']>sample['retained']==plan['window']>0
                and sample['suffixes']==[[sample['scheduled'],0,sample['retained']]],'V41_AXIS_SUFFIX')
        tail={r[k] for r in dispatch['readers'] if r['layer_idx']>=plan['start']
              for k in ('weight','index_weight') if k in r}
        n=counts['compacted_steps']
        require(0<n<=report['steps'] and counts['compacted_reads']==n*len(tail)
                and counts['compacted_rows']==n*len(tail)*plan['window']
                and counts['excluded_rows']>=len(tail)*(sample['scheduled']-sample['retained'])
                and counts['excluded_rows']%len(tail)==0,'V41_AXIS_DROPPED')
        base=rows[dispatch['readers'][0]['weight']]
        require(all(v==base-(counts['excluded_rows']//len(tail) if k in tail else 0)
                    for k,v in rows.items()),'V41_AXIS_CLOSURE')
    else:
        require(sample is None and not (counts.get('compacted_rows') or counts.get('compacted_reads')
                or counts.get('excluded_rows')) and len(set(rows.values()))==1,'V41_AXIS_UNOBSERVED')
    return axis


def query_work(responses,dispatch):
    """The sealed B1, no-prefix, eager, unspeculated run uses one prefill per prompt."""
    counts=dict(forwards=0,rows=0,compacted=0,excluded=0)
    plan=dispatch['replay']
    for request in responses:
        body=request['response']
        usage=body['usage']
        prefix=usage['prompt_tokens']
        decode=usage['completion_tokens']
        require(amount(prefix) and 0<prefix<=2048 and amount(decode) and decode>0
                and len(request['tokens'])==decode and len(body['choices'])==1
                and body['choices'][0]['token_ids']==request['tokens']
                and usage['total_tokens']==prefix+decode
                and not (usage.get('prompt_tokens_details') or {}).get('cached_tokens'),
                'V41_QUERY_TOKENS')
        counts['forwards']+=decode
        counts['rows']+=prefix+decode-1
        if plan and prefix>plan['window']:
            counts['compacted']+=1
            counts['excluded']+=prefix-plan['window']
    return counts


def expected_axis(rep,dispatch,work):
    """A runner may also return without a model forward. Never count that as a hit."""
    calls=rep['steps']
    forward=work['forwards']
    plan=dispatch['replay']
    counts=rep['query_axis']['counts']
    expected={}
    for row in dispatch['readers']:
        late=plan and row['layer_idx']>=plan['start']
        for key in ('weight','index_weight'):
            if key in row:
                expected[row[key]]=work['rows']-(work['excluded'] if late else 0)
    require(amount(calls) and calls>=forward and rep['events']['steps']==calls
            and rep['valid_rows']==expected and counts.get('compacted_steps',0)==work['compacted'],
            'V41_STEP_EVIDENCE')
    return dict(work,runner_calls=calls,runner_excess=calls-forward)


def v41_reads(report,dispatch,previous,*,forwards=None):
    """Account for one real QMM per module, including the nested CV fallback."""
    routes=report['actual_routes']
    fallback=report['cv_fallbacks']
    expected={}
    for row in dispatch['readers']:
        expected[row['weight']]=row['main_route']
        if row['is_index_source']:
            expected[row['index_weight']]='module'
    steps=report['steps'] if forwards is None else forwards
    require(amount(steps) and 0<steps<=report['steps'] and set(expected)==set(routes)==set(report['physical_reads'])
            and set(fallback)=={p for p,k in expected.items() if k=='cv_module'}
            and report['routes']=={'local':len(expected)*steps}
            and (dispatch.get('batch_axis')=='v1_request_suffix.1'
                 or report['producer_members']=={'1':len(expected)*steps}),'V41_QUERY_DOMAIN')
    counts={}
    for path,kind in expected.items():
        actual=routes[path]
        require(set(actual)=={'module','quantize','matmul'} and
                all(amount(x) for x in actual.values()),'V41_QUERY_ROUTE_COUNTERS')
        nested=fallback.get(path,0)
        require(amount(nested) and nested<=actual['module']
                and kind in ('module','cv_module','cv_quantize_matmul')
                and actual['quantize']==actual['matmul']
                and (kind=='cv_quantize_matmul' or actual['matmul']==0)
                and actual['module']+actual['matmul']==report['physical_reads'][path]==steps,
                'V41_QUERY_ROUTE')
        counts[path]=dict(module=actual['module']-nested,cv_module=nested,
                          cv_quantize_matmul=actual['matmul'])
        require(all(n>=previous.get(path,{}).get(k,0) for k,n in counts[path].items()),
                'V41_QUERY_ROUTE_REGRESSION')
    return counts


def shared_edges(report,dispatch,work,member,prior,*,batch=None):
    """Count twice-read physical slots by logical incidence, never by layer count."""
    from collections import Counter
    rows=report['shared_rows']
    calls=report['shared_calls']
    samples=report['first_shared']
    temporary='temporary' in dispatch
    layers=dispatch['geometry']['layers']
    plan=dispatch['replay']
    require(set(rows)==set(calls)==set(samples) and calls and not report['open_step']
            and not report['recovery_required'] and report['first_failure'] is None,'SHARED_CALL_SET')
    effective=Counter()
    events=Counter()
    reads=Counter()
    valid=Counter()
    for key,record in samples.items():
        logical,actual=record['logical'],record['physical']
        kind=record['mapping']
        require(logical in layers and actual in layers and key==f'{logical}/{actual}/{kind}'
                and (kind=='direct' and logical==actual or kind=='replay_cursor' and plan
                     and actual==logical-plan['start'] and logical>=plan['start'])
                and record['member']==member and record['members']==[0,1]
                and record['mode']=='TENSOR_PARALLEL' and record['consumed'] is True
                and record['path']=='A8_INT_FUSED' and record['join']=='torch._foreach_add[0][0]'
                and record['gate_scale']=='bf16_qmm' and record['dequant_scale']=='fp32_swiglu'
                and record['down_scale']=='bf16_qmm' and record['start']==0
                and 0<record['valid']==record['rows']==record['executed']
                and amount(calls[key]) and amount(rows[key]) and 0<calls[key]<=rows[key]
                and rows[key]>=record['valid'],'SHARED_READ_CHAIN')
        if temporary:
            delta=record['changed']
            require(set(delta)==set(dispatch['affected']) and
                    all(amount(n) and n<=record['valid'] for n in delta.values()) and
                    record['injections']==sum(n>0 for n in delta.values()) and
                    (batch is not None or record['adjacent']==int(record['valid']>=2)),'SHARED_FIRST_INPUT')
        else:
            require(record['injections']==0,'SHARED_PERSISTENT')
        effective[logical]+=rows[key]
        events[logical]+=calls[key]
        for side in ('gate','down'):
            path=dispatch['readers'][actual][side]
            reads[path]+=calls[key]
            valid[path]+=rows[key]
    f=work['forwards']
    axis=report['axis']['counts']
    tail=sum(1 for l in layers if plan and l>=plan['start'])
    excluded=tail*work['excluded']
    compact=tail*work['compacted']
    for layer in layers:
        removed=work['excluded'] if plan and layer>=plan['start'] else 0
        require(events[layer]==f and effective[layer]==work['rows']-removed,'SHARED_LOGICAL_TOTAL')
    expected=report['events']
    require(axis['full_reads']==len(layers)*f-compact and axis.get('compacted_reads',0)==compact
            and axis.get('excluded_rows',0)==excluded
            and axis['full_rows']+axis.get('compacted_rows',0)==sum(effective.values())
            and axis.get('compacted_steps',0)==work['compacted']
            and (batch is not None or not compact or axis['compacted_rows']==compact*plan['window']),'SHARED_COMPACT_AXIS')
    all_paths={row[k] for row in dispatch['readers'] for k in ('gate','down')}
    require(reads==report['physical_reads'] and valid==report['valid_rows']==report['physical_rows']
            and set(report['unobserved'])==all_paths-set(reads)
            and expected['steps']==report['steps']==f
            and expected['joins']==expected['gate_activations']==len(layers)*f
            and sum(reads.values())==report['readers']==2*len(layers)*f
            and expected['valid_rows_read']==sum(valid.values()) and not expected['failed'],'SHARED_COUNTS')
    if temporary:
        selected={r[side] for r in dispatch['readers'] for side in dispatch['affected']}
        changed=report['changed_rows']
        require(report['affected']==dispatch['affected'] and 'snapshot' not in report
                and set(report['unobserved_targets'])==selected-set(reads)
                and set(changed)==selected.intersection(reads)
                and all(amount(n) and n<=valid[p] for p,n in changed.items())
                and expected['target_reads']==sum(reads[p] for p in changed)
                and expected.get('fused_source_unavailable',0)==report['readers']-expected['target_reads']
                and expected['changed_reads']==report['attempts']['hits']<=expected['target_reads']
                and report['attempts']['consumed']==report['readers']
                and not report['attempts']['failed'],'SHARED_TEMP_COUNTS')
    else:
        require(expected['persistent_reads']==report['readers'] and
                expected['persistent_rows']==expected['valid_rows_read']
                and not any(report['changed_rows'].values()),'SHARED_SNAPSHOT_COUNTS')
    for field in ('shared_calls','shared_rows','first_shared'):
        for k,old in prior.get((member,field),{}).items():
            require(k in report[field] and (report[field][k]==old if field=='first_shared'
                                            else report[field][k]>=old),'SHARED_REGRESSION')
        prior[member,field]=report[field]
    extra={}
    if temporary:
        extra=dict(without_change=sorted(p for p in selected if not changed.get(p,0)),
                   target_reads=expected['target_reads'],target_slots=sorted(selected),
                   packet_facts=report.get('packet_facts',{}),zero_multipliers=expected.get('zero_multipliers',0),
                   fused_source_unavailable=expected.get('fused_source_unavailable',0))
    if batch is not None:
        extra.update(batch_axis=batch[1],batch_changes=batch[2])
    return dict(**extra,members={'1':f} if batch is None else batch[1]['members'],routes=calls,sizes=rows,valid_rows=dict(valid),
                physical_rows=dict(valid),missing=sorted(all_paths-set(reads)),work=work,
                first=samples,axis=axis,reads=sum(reads.values()))


def verify_snapshots(result,contract,sites,opened,clean,apis,paths,capacity,barriers,*,placement=None):
    from fault_injection.b3.service_projection_snapshots import check_group, STRATEGY
    require(contract['recovery']==STRATEGY,'RECOVERY_METHOD')
    check_group(contract['mode'],sites,opened['drained'],opened['applied'],placement=placement)
    if capacity:
        from fault_injection.b3.service_projection_snapshots import check_capacity
        pools=check_capacity(contract['mode'],sites,opened['drained'],apis[0]['members'])
        require(pools==opened['snapshot_capacity'],'SNAPSHOT_CAPACITY')
        result['snapshot_capacity']=pools
    require(barriers==('allocation_budget' in opened),'SNAPSHOT_EPOCH')
    if barriers:
        from fault_injection.b3.service_snapshot_ballot import verify_barriers
        verify_barriers(contract['mode'],sites,apis[0]['members'],opened,placement=placement)
        require(opened['allocation_budget']['usage']==pools,'SNAPSHOT_PRE_COST')
        result.update(pre_copy=opened['allocation_budget'],post_copy=opened['remaining_budget'])
    result['snapshots']=[]
    for ready,done,armed in zip(opened['drained'],clean['applied'],opened['applied'],strict=True):
        original=ready['undo']['before']
        records=done['physical_recovery']
        require(len(records)==len(original) and {r['field'] for r in records}==set(original)
                and all(r['byte_equal'] is True and r['bytes']==original[r['field']]['nbytes'] and
                        r['before_sha256']==r['restored_sha256']==original[r['field']]['sha256']
                        for r in records),'SNAPSHOT_READBACK')
        result['snapshots'].append(dict(strategy=STRATEGY,bytes=ready['undo']['bytes'],
                 paths=len(paths),writes=len(original),rank=done['rank'],
                 changed_elements=sum(r['elements'] for r in armed['written']['modified'].values()),
                 fully_restored=True))


def cycle(doc, apis, permit, contract, cfe, *, boundary=False,v41=False,capacity=False,barriers=False,
          shared_ffn=False,batched=False,replica_owners=None,weight_layers=None,numeric=False,rounding=False,gain_replay=False,soak=None):
    from dcatpfi_tools.records import section
    inputs=shared_ffn and contract['unit'] in ('producer','borrowed_input','consumer_scale')
    if inputs:
        from fault_injection.b3.service_shared_inputs import FILTER, verify_group
    elif shared_ffn:
        from fault_injection.b3.service_shared_prebound import FILTER, verify_group
    elif v41:
        from fault_injection.b3.service_v41_prebound import FILTER, verify_group
    else:
        from fault_injection.b3.service_qsa_prebound import FILTER, verify_group
    name, public = contract['name'], contract['public']
    shared = contract['mode'] == 'shared_int8'
    label = ('cfe-' if cfe else 'dcat-') + public.split('.')[-1]
    prog, selector = ('dcatpfi-registry',section(public)) if cfe else ('dcat',public)
    args = [prog, 'enable' if cfe else 'inject', selector, '--module-glob', FILTER['module_glob']]
    if weight_layers is not None:
        from fault_injection.b3.service_qsa_replicas import weight_filter
        require(replica_owners is not None and contract['mode']=='weight','WEIGHT_PROFILE')
        FILTER=weight_filter(weight_layers)
        args.extend(['--layers',FILTER['layers']])
    require(doc(label+'-open-command')['argv'] == args, 'EXPLICIT_SCOPE')
    replicated = replica_owners is not None
    result = review_cycle(doc,label,apis,permit,name,public,prog,producers=True,boundary=boundary,
                          replicated=replicated,soak=soak)
    opened, clean = (doc(label+'-'+phase)['evidence'] for phase in ('open','clean'))
    members=replica_owners.members if replicated else (0,1)
    sites = [opened['discovery'][str(r)] for r in members]
    if replicated:
        from fault_injection.b3.service_qsa_replicas import verify_sites, verify_copies
        from .replica_projection_review import check_axis, check_routing, engine_rows
        verify_sites(sites,replica_owners,apis[0]['identity'],name,weight_layers=weight_layers)
        verify_copies(opened['drained'],replica_owners)
    else:
        verify_group(sites,[0,1])
    dispatch = sites[0]['dispatch']
    require(dispatch['variant']==contract['version'] and dispatch['filter']==FILTER and
            all(r['witness']==permit['targets'][name][str(r['rank'])] and
                r['site']==opened['site']==clean['site'] for r in sites),'TARGETS')
    if shared_ffn:
        paths={r[k] for r in dispatch['readers'] for k in ('gate','down')}
        require(v41 and len(paths)==2*len(dispatch['geometry']['layers']),'SHARED_PAIR_CLOSURE')
        if inputs:
            require(dispatch.get('batch_axis')==('v1_shared_suffix.1' if batched else None)
                    and dispatch['temporary']==name and dispatch['recovery']==contract['recovery']
                    and 'snapshot_capacity' not in opened and 'allocation_budget' not in opened,
                    'SHARED_TEMP_TARGET')
        else:
            require(barriers and capacity and contract['mode'] in ('weight','weight_scale'),
                    'SHARED_SNAPSHOT_BARRIERS')
    elif v41:
        paths={r[k] for r in dispatch['readers'] for k in ('weight','index_weight') if k in r}
        require(dispatch.get('batch_axis')==('v1_request_suffix.1' if batched else None)
                and (not shared or batched) and not boundary and len(paths)==sum(len(dispatch['geometry'][k])
                for k in ('layers','indices')),'QUERY_CLOSURE')
    else:
        paths={r[k] for r in dispatch['readers'] for k in ('qkv','index')}
        require(len(paths)==2*len(dispatch['geometry']['layers']), 'SHARED_CLOSURE')
    resident=contract['unit'] in ('persistent_weight','persistent_scale')
    if resident:
        verify_snapshots(result,contract,sites,opened,clean,apis,paths,capacity,barriers)
        if replicated:
            from fault_injection.b3.service_qsa_replicas import snapshot_copies
            require(capacity and barriers and contract['mode']==('weight' if weight_layers else 'weight_scale'),
                    'DP_SNAPSHOT_BARRIER')
            result['target_filter']=FILTER
            replica_owners.clean(opened['drained'],clean['applied'])
            for stage,key in [('drained','copied_before'),('applied','copied_after')]:
                result[key]=snapshot_copies(sites,opened[stage],replica_owners,stage)
                require(result[key]==opened[key],'DP_SNAPSHOT_MISMATCH')
            if weight_layers:
                protected=result['copied_before']['protected']
                require(protected==result['copied_after']['protected']
                        and paths.isdisjoint(protected['untouched'])
                        and all(v['operands']['protected']==before['unmodified']['protected']
                                for v,before in zip(clean['verify'],opened['drained'],strict=True)),
                        'DP_PROTECTED_OPERANDS')
    require(all(row.get('measurement_only',False) is numeric for row in opened['applied']),
            'NUMERIC_APPLIED')
    proofs = [r['unmodified'] for r in opened['drained']]
    replica='down_scale_sha256' if shared_ffn else 'index_sha256'
    require(all(p[replica]==proofs[0][replica] for p in proofs) and
            all(p['count']>=2*len(paths) and p['bytes'] and len(p['sha256'])==64
                and len(p[replica])==64 for p in proofs), 'REPLICA_MISMATCH')
    for stage in ('applied','verify'):
        require([r['operands'] for r in clean[stage]]==proofs and
                [r['scope'] for r in clean[stage]]==[s['ticket'] for s in sites], 'READBACK')
    if soak:
        from .saturation_review import consumption
        return consumption(result,doc,label,contract,dispatch,sites,replica_owners,apis[0]['identity'])
    prior = {}
    bands = []
    requests_seen = 0
    responses=[]
    for i,wave in enumerate(result['waves']):
        if v41:
            responses.extend(doc(label+'-wave-'+str(i)))
            work=query_work(responses,dispatch)
        query = doc(label+'-query-'+str(i))
        observed = []
        domains = []
        for r,item in enumerate(query['ranks']):
            rep=item['value']['report']
            require(rep['ticket']==sites[r]['ticket'], 'TICKET')
            require(('numeric_sample' in rep) is numeric,'NUMERIC_REPORT')
            if numeric and i==len(result['waves'])-1:
                from .projection_numeric import validate
                result.setdefault('numeric',[]).append(dict(rank=item['rank'],
                    **validate(rep,paths,result['generation'],contract['mode'],detail=rounding,gain_replay=gain_replay,
                               gate_dispatch=dispatch if shared_ffn else None)))
            if replicated:
                identity=apis[0]['identity'][r]
                engine=identity['replica']['engine']
                keys,axis=check_axis(rep,engine,paths,shared,prior.get((r,'axis'),{}),
                                     capacity=identity['capacity'])
                axis_steps=rep['replica_axis']['steps'][len(prior.get((r,'axis'),{}).get('steps',())):]
                prior[r,'axis']=rep['replica_axis']
                domains.append(keys)
                if not keys:
                    observed.append(dict(replica_axis=axis,members={},without_change=sorted(paths)))
                    continue
            batch=None
            if shared_ffn and batched:
                from .v41_batch_review import shared_axis
                batch=shared_axis(rep,dispatch,responses,work,prior.get((r,'batch_steps'),[]),contract['mode'])
                prior[r,'batch_steps']=rep['batch_axis']['steps']
            proof = (shared_edges(rep,dispatch,batch[0] if batch else work,r,prior,batch=batch) if shared_ffn
                     else production(rep,paths,shared,resident=resident,
                                     capacity=identity['capacity'] if replicated else 8))
            if resident:
                # Each resident field is installed once. A replica may be idle
                # for an entire wave, with only its peer receiving new tokens.
                old=prior.get((r,'physical_reads'),{})
                require(rep['snapshot']==opened['applied'][r]['written']
                        and set(rep['physical_reads'])==paths
                        and all((n-old.get(p,0)==len(axis_steps) if replicated else n>old.get(p,0))
                                for p,n in rep['physical_reads'].items()),'SNAPSHOT_READS')
                proof['reads_by_modified_path']=rep['physical_reads']
            if v41 and not shared_ffn:
                actual=work
                if batched:
                    from .v41_batch_review import batch_axis
                    actual,axis=batch_axis(rep,dispatch,responses,work,prior.get((r,'batch_steps'),[]),shared)
                    prior[r,'batch_steps']=rep['batch_axis']['steps']
                proof['query_work']=expected_axis(rep,dispatch,actual)
                proof['query_routes']=v41_reads(rep,dispatch,prior.get((r,'queries'),{}),
                                                forwards=actual['forwards'])
                prior[r,'queries']=proof['query_routes']
                proof['query_axis']=axis if batched else v41_axis(rep,dispatch,prior.get((r,'axis'),{}))
                prior[r,'axis']=proof['query_axis']['counts']
            if replicated:
                proof['replica_axis']=axis
            if boundary or replicated:
                proof['branches']=classify_reads(rep,paths,shared,prior.get((r,'branches'),{}))
                prior[r,'branches']=rep['reader_routes']
            if not resident and contract['unit']!='producer':
                proof['read_operands']=validate_operand(rep,contract['mode'],dispatch.get('readers') if contract['mode']=='previous_scale' else None)
            for k in ('valid_rows','physical_rows','changed_rows','physical_reads','multi_reads',
                      'multi_changed_rows','producer_members','routes','route_sizes','events'):
                for path,count in prior.get((r,k),{}).items():
                    require(rep[k].get(path,-1)>=count, 'REGRESSION')
                prior[r,k]=rep[k]
            observed.append(proof)
        if replicated:
            requests_seen+=len(doc(label+'-wave-'+str(i)))
            axes=[prior[r,'axis'] for r in range(len(members))]
            distinct=engine_rows(replica_owners,domains,axes)
            check_routing(distinct,requests_seen)
            values=[r['value'] for r in query['ranks']]
            if any('request_count_source' in v for v in values):
                require(all(v.get('request_count_source')=='api_completed_since_enable'
                            and type(v.get('request_count')) is int and v['request_count']==requests_seen
                            for v in values),'DP_COMPLETED_COUNT')
            wave['engines']=[len(rows) for rows in distinct]
            width=len(replica_owners.tp[0])
            wave['local_batches']=[p['replica_axis']['multi'] for p in observed[::width]]
        else:
            require(all(observed[0][k]==observed[1][k] for k in
                        ('members','routes','sizes','valid_rows','physical_rows')), 'RANK_SCHEDULE')
        if shared_ffn and batched:
            require(observed[0]['batch_axis']==observed[1]['batch_axis'],'SHARED_BATCH_PEERS')
        if v41 and not shared_ffn:
            require(all(observed[0][k]==observed[1][k] for k in ('query_routes','query_axis','query_work')),
                    'V41_QUERY_PEER_ROUTES')
        if boundary:
            requests=doc(label+'-wave-'+str(i))
            lengths=[]
            for req in requests:
                body=req['response']
                usage=body['usage']
                require(len(body['prompt_token_ids'])==usage['prompt_tokens'],'INPUT_TOKENS')
                lengths.append((usage['prompt_tokens'],
                                (usage.get('prompt_tokens_details') or {}).get('cached_tokens')))
            previous=bands[-1]['cumulative'] if bands else {}
            counts=observed[0]['sizes']
            bands.append(dict(prompts=lengths,cumulative=counts,
                              delta={k:v-previous.get(k,0) for k,v in counts.items() if v>previous.get(k,0)}))
        if i<(3 if boundary else 2):
            first=all(set(p['members'])<={'1'} for p in observed) if replicated else set(observed[0]['members'])=={'1'}
            require(first and
                    (not shared or wave['hits']==[0]*len(members)), 'SINGLE_REQUEST')
    result['persistent'] = sum(min(w['hits'])>0 for w in result['waves'])>=2
    result['readers']=result.pop('images')
    for w in result['waves']:
        w['readers']=w.pop('images')
    if resident:
        result['change_on_all_paths']=all(set(p.get('reads_by_modified_path',{}))==paths for p in observed)
        result['change_domain']='persistent_operand'
    else:
        result['change_on_all_paths']=not any(p['without_change'] for p in observed)
    if replicated and shared:
        result['shared_scale_evidence']=all(p.get('skipped_single') and
            set(p['replica_axis']['changed_fields'])==paths and
            all(v[2]>0 for v in p['replica_axis']['changed_fields'].values()) for p in observed)
        result['change_on_all_paths'] &= result['shared_scale_evidence']
    if inputs and batched and shared:
        result['shared_scale_evidence']=all(x['batch_changes']['single_skips']>0
            and x['batch_changes']['both_fields_changed']>0 for x in observed)
        result['change_on_all_paths'] &= result['shared_scale_evidence']
    if inputs:
        result.update(change_domain='shared_temporary',affected=dispatch['affected'],
                      acknowledged_physical=len(paths),unavailable=['down'] if
                      dispatch['affected']==['gate'] else [])
    if boundary:
        result['bands']=bands
        # A2 separate weights. This is a measured scope, not an A3 expectation.
        required=('shared/255','shared/256','local/257')
        result['observed_boundaries']=[k for k in required if all(
            x['branches'].get(k,{}).get('paths')==len(paths) for x in observed)]
        result['locally_quantized_change']=all(
            all(any(k.startswith('local/') and item['changed'] for k,item in records.items())
                for records in prior[r,'branches'].values()) for r in range(2))
    result.update(distribution=observed,scope=dispatch['selection'],producer_mode=contract['mode'],
                  version=contract['version'],binding_coverage=len(paths),operands=proofs,
                  opening=doc(label+'-open')['elapsed_seconds'],cleanup=doc(label+'-clean')['elapsed_seconds'])
    return result


def grouped_report(rep,dispatch,prior):
    edges={p+'.'+role for p in dispatch['paths'] for role in ('w13','w2')}
    ev=rep['events']
    a=rep['attempts']
    steps=rep['steps']
    require(edges and len(edges)==2*len(dispatch['paths']) and amount(steps)
            and steps>prior.get('steps',0) and all(amount(n) for n in a.values())
            and amount(rep['completed_steps']) and amount(rep['readers']),'GROUP_STEP')
    total=len(edges)*steps
    require(not rep['open_step'] and rep['completed_steps']==steps>0
            and not rep['recovery_required'] and not rep['unobserved']
            and rep['first_failure'] is None and not rep['rejected']
            and a['attempts']==a['consumed']==rep['readers']==total
            and ev['intact_pairs']==total==ev['combined']*2==2*ev['w2']
            and ev.get('fused',0)==sum(dispatch['fused'])*steps
            and ev.get('w13',0)+ev.get('fused',0)==ev['w2']
            and a['hits']==ev['hits'] and a['skips']==total-a['hits'] and not a['failed']
            and set(rep['physical_reads'])==set(rep['changed_rows'])==edges
            and all(n==steps for n in rep['physical_reads'].values()), 'GROUP_READS')
    for k in ('events','members','physical_reads','changed_rows','multi_changed_rows'):
        nums=rep[k]
        require(all(amount(n) for n in nums.values()) and
                all(nums.get(p,-1)>=n for p,n in prior.get(k,{}).items()),'GROUP_REGRESSION')
    require(sum(rep['members'].values())==total and
            all(str(int(k))==k and 1<=int(k)<=8 and v%len(edges)==0 for k,v in rep['members'].items())
            and set(rep['multi_changed_rows'])<=edges
            and all(v<=rep['changed_rows'][p] for p,v in rep['multi_changed_rows'].items())
            and sum(rep['changed_rows'].values())==ev['changed']<=ev['valid']
            and ev['valid']>=total*dispatch['k'] and ev['valid']%(len(edges)*dispatch['k'])==0,
            'GROUP_ROWS')
    if dispatch.get('adapter') in ('w4a8_grouped.3','w4a8_grouped.4'):
        terminal=sum(dispatch['fused'])*steps
        physical=ev['valid']+ev['skipped_slots']
        copied=ev.get('private_codes',0)
        borrowed=ev.get('borrowed_w2',0)
        restored=ev.get('restored_w2_rows',0)
        restored_bytes=ev.get('restored_w2_bytes',0)
        copied_bytes=ev.get('private_code_bytes',0)
        require(copied+borrowed==terminal and ev.get('private_post_changed',0)<=copied
                and (borrowed==0)==(restored==0)==(restored_bytes==0)
                and (copied==0)==(copied_bytes==0)
                and (copied_bytes+restored_bytes)*len(edges)==
                    physical*sum(dispatch['fused'])*(dispatch['intermediate']//2),
                'GROUP_PRIVATE_COVERAGE')
        if dispatch['mode']=='previous':
            changed=sum(rep['changed_rows'][path+'.w2'] for path,fused in
                        zip(dispatch['paths'],dispatch['fused'],strict=True) if fused)
            require(changed==restored>=borrowed and
                    restored_bytes>=restored*(dispatch['intermediate']//2),'GROUP_TERMINAL_BORROW')
        else:
            require(not borrowed,'GROUP_UNEXPECTED_BORROW')
    for key in ('events','members','physical_reads','changed_rows','multi_changed_rows'):
        prior[key]=rep[key].copy()
    prior['steps']=steps
    return dict(hits=a['hits'],reads=total,steps=steps,changed_rows=ev['changed'],
                private_codes=ev.get('private_codes',0),private_code_bytes=ev.get('private_code_bytes',0),
                private_post_changed=ev.get('private_post_changed',0),
                borrowed_w2=ev.get('borrowed_w2',0), restored_w2_rows=ev.get('restored_w2_rows',0),
                restored_w2_bytes=ev.get('restored_w2_bytes',0),
                valid_rows=ev['valid'],skipped_slots=ev['skipped_slots'],members=rep['members'],
                combined=ev['combined'],without_change=sorted(k for k,v in rep['changed_rows'].items() if not v),
                without_multi=sorted(k for k in edges if not rep['multi_changed_rows'].get(k,0)))


def activation_report(rep,dispatch,stats,prior):
    mode=dispatch['mode']
    producer=dispatch['unit']=='producer'
    full=set(rep['physical_reads'])
    hidden={dispatch['paths'][i]+'.w2' for i in dispatch['opaque_activation_layers']}
    paths=full-hidden
    require(paths and hidden<=full and
            rep['omitted'].get('FUSED_SOURCE_UNEXPOSED',0)==len(hidden)*stats['steps'],
            'OPAQUE_ACTIVATION')
    codes,scales=rep['changed_codes'],rep['changed_scales']
    modified=rep['changed_rows']
    for key in ('changed_codes','changed_scales','omitted'):
        nums=rep[key]
        require(all(amount(v) for v in nums.values())
                and all(nums.get(p,-1)>=v for p,v in prior.get(key,{}).items()),'GROUP_DELTA')
        prior[key]=nums.copy()
    require(set(codes)==set(scales)==set(rep['expert_ids'])==full,'GROUP_KEYS')
    experts=rep['expert_ids']
    for k,ids in experts.items():
        require(type(ids) is list and len(ids)>0 and all(amount(i) and i<dispatch['experts'] for i in ids)
                and ids==sorted(set(ids)) and set(prior.get('experts',{}).get(k,[]))<=set(ids),
                'GROUP_EXPERT_RANGE')
    require(all(experts[p+'.w13']==experts[p+'.w2'] for p in dispatch['paths']), 'GROUP_EXPERT_ORDER')
    prior['experts']=experts.copy()
    ev=rep['events']
    if producer:
        require(all(max(codes[p],scales[p])<=modified[p]<=codes[p]+scales[p] for p in full)
                and not any(modified[p] for p in hidden)
                and ev['eligible']==ev['restored']==0,'PRODUCTION_CHANGE')
        if mode in ('requant','floor_fixed'):
            require(not any(scales.values()),'FIXED_SCALE')
        if mode=='shared_int8':
            require(rep['omitted'].get('NOT_CO_SCHEDULED',0)*len(full)==
                    len(paths)*rep['members'].get('1',0) and
                    all(modified[p]==rep['multi_changed_rows'].get(p,0) for p in full),
                    'SHARED_SINGLE')
        effective=[p for p in paths if codes[p] and
                   (mode in ('requant','floor_fixed') or scales[p])]
    else:
        require(mode=='previous' and not hidden and
                ev['eligible']>=ev['restored']==stats['changed_rows']
                and not any((*codes.values(),*scales.values())),'GROUP_PREVIOUS')
        effective=[p for p in paths if modified[p]]
    stats.update(opaque=sorted(hidden),observed_expert_slots=sum(len(experts[p])for p in paths),
                 expected_expert_slots=len(paths)*dispatch['experts'],observable=len(paths),
                 unchanged_visible=sorted(paths-set(effective)),
                 without_multi_visible=sorted(paths.intersection(stats['without_multi'])),
                 restored_rows=ev['restored'],eligible=ev['eligible'],
                 omitted=rep['omitted'],altered_codes=sum(codes.values()),altered_scales=sum(scales.values()))


def grouped_cycle(doc,apis,permit,contract,cfe,*,owners=None,previous_images=None,layered=False,route_plan=None,soak=None):
    from dcatpfi_tools.records import section
    from fault_injection.b3.service_expert_binding import FILTER,verify_record as verify_group,prepared_shards
    route='route' in contract
    w13=not route and contract['unit']=='persistent_scale'
    packets=owners is not None and not w13
    from .paired_routes import routing_paths
    routed_axis=route and bool(routing_paths(apis[0],contract['name']))
    if packets and not (layered or routed_axis):
        from fault_injection.b3.service_expert_binding import EP_FILTER as FILTER
    if w13:
        from fault_injection.b3.service_expert_binding import W13_FILTER as FILTER
    name,public=contract['name'],contract['public']
    label=('cfe-' if cfe else 'dcat-')+public.split('.')[-1]
    prog,selector=('dcatpfi-registry',section(public)) if cfe else ('dcat',public)
    cmd=[prog,'enable' if cfe else 'inject',selector,'--module-glob',FILTER['module_glob']]
    if route and 'model_release' in apis[0]:
        from .paired_routes import commands
        cmd=commands(name,public,prog,api=apis[0])[1]['open']
        require(cmd==[prog,'enable' if cfe else 'inject',selector],'GROUP_DECLARED_SELECTION')
    activating=not route and contract['unit'] in ('producer','borrowed_input')
    require(doc(label+'-open-command')['argv']==cmd and
            (activating or route or w13 or contract['mode']=='transfer'),'GROUP_SELECTOR')
    opened,clean=[doc(label+'-'+tag)['evidence']for tag in ('open','clean')]
    if route:
        require(owners is not None and not layered and previous_images is None
                and len(apis)==1 and tuple(apis[0]['members'])==owners.members
                and len(owners.tp)==2 and all(len(x)==len(owners.tp[0]) for x in owners.tp)
                and len(owners.tp[0]) in (1,2),'EP_ROUTE_TOPOLOGY')
    columns=None
    if layered and owners is not None and len(owners.members)>2:
        from fault_injection.b3.service_expert_join import GatherColumns
        require(packets and not route and len(apis)==1 and previous_images is None
                and tuple(apis[0]['members'])==owners.members,'EP_COLUMN_TOPOLOGY')
        columns=GatherColumns(owners,apis[0]['identity'])
    members=owners.members if route or columns is not None else (0,1)
    sites=[opened['discovery'][str(i)]for i in members]
    layout=None
    if owners is None:
        verify_group(sites,[0,1])
    elif packets:
        from fault_injection.b3.service_expert_replica import verify_inputs
        layout=verify_inputs(sites,owners,name,layered=layered or routed_axis)
        require(opened['placement']==layout.identity and 'allocation_budget' not in opened,'EP_PACKET_SCOPE')
    else:
        from fault_injection.b3.service_expert_replica import verify
        from fault_injection.b3.service_expert_w13 import check_agreement
        layout=verify(sites,owners)
        require(w13 and not activating,'EP_READ_SCOPE')
        owners.clean(opened['drained'],clean['applied'])
        check_agreement(opened['operation'],opened['drained'],opened['reserved'],owners.members,placement=layout)
    result=review_cycle(doc,label,apis,permit,name,public,prog,producers=True,ep_layout=layout,route_plan=route_plan,soak=soak,
                        previous=previous_images is not None or layered and contract['mode']=='previous')
    dispatch=sites[0]['dispatch']
    if activating:
        require(dispatch['mode']==contract['mode'] and dispatch['unit']==contract['unit']
                and dispatch['adapter'] in ('w4a8_grouped.2','w4a8_grouped.3','w4a8_grouped.4'),'GROUP_UNIT')
    initial=apis[0]['sites']
    require(contracts_match(sites,initial,name,members=members) and dispatch['variant']==contract['version']
            and all(r['witness']==permit['targets'][name][str(r['rank'])] and
                    r['site']==opened['site']==clean['site'] for r in sites)
            and prepared_shards(opened['drained'],opened['discovery'],list(members),
                                **({'route_owners':owners} if route or columns is not None else {}),
                                **({'column_name':name} if columns is not None else {})),'GROUP_PREPARED')
    if w13:
        require(dispatch['unit']==contract['unit'] and dispatch['mode']==contract['mode']
                and dispatch['reader_kind']=='w13_channel_pair','W13_SCOPE')
        verify_snapshots(result,contract,sites,opened,clean,apis,dispatch['paths'],True,True,placement=layout)
        result['domains']=[]
        for ready,vote,applied in zip(opened['drained'],opened['reserved'],opened['applied'],strict=True):
            count=dispatch['experts'] if layout is None else len(layout.slots[layout.members.index(ready['rank'])])
            require('_local_maxima' not in ready and vote['domains']==2*count
                    and vote['target_sha256']==applied['written']['target_sha256'],'W13_AGREEMENT')
            result['domains'].append(dict(rank=ready['rank'],groups=vote['domains'],
                                          peaks=ready['peak_sha256'],target=vote['target_sha256']))
    proofs=[r['unmodified']for r in opened['drained']]
    for stage in ('applied','verify'):
        require([r['operands']for r in clean[stage]]==proofs and
                [r['scope']for r in clean[stage]]==[s['ticket']for s in sites],'GROUP_READBACK')
    if soak:
        from .saturation_review import consumption
        require(layered and packets and not route,'SOAK_LAYERS')
        return consumption(result,doc,label,contract,dispatch,sites,owners,apis[0]['identity'],layout=layout)
    if packets:
        if route:
            from tools.service_validation.ep_route_review import consumption
        elif layered:
            from tools.service_validation.ep_layer_review import consumption
        else:
            from tools.service_validation.ep_packet_review import consumption
        opts={} if columns is None else dict(columns=columns)
        result=consumption(result,doc,label,contract,dispatch,sites,proofs,owners,layout,**opts)
        if route_plan is not None:
            from tools.service_validation.ep_wave_review import compare
            result['paired']=compare(doc,label,result,route_plan,owners.tp)
        if previous_images is not None:
            from tools.service_validation.ep_terminal_review import check
            result['terminal_routes']=check(doc,label,previous_images,layout,owners.members)
        return result
    if layout is not None:
        from tools.service_validation.ep_scale_review import consumption
        return consumption(result,doc,label,contract,dispatch,sites,proofs,owners,layout)
    prior=[{},{}]
    for i,wave in enumerate(result['waves']):
        observed=[]
        for r,x in enumerate(doc(label+'-query-'+str(i))['ranks']):
            rep=x['value']['report']
            require(rep['ticket']==sites[r]['ticket'],'GROUP_TICKET')
            if dispatch['adapter'] in ('w4a8_grouped.3','w4a8_grouped.4'):
                recipe=x['value']['recipe']
                plan=dispatch['readers']
                require(recipe['reader_bindings']==plan and recipe['consumer_role']=='quantized_product'
                        and recipe['consumer']==','.join(sorted(set(plan['w13'])|{plan['w2']})),
                        'GROUP_RECIPE_READER')
            stats=grouped_report(rep,dispatch,prior[r])
            if activating:
                activation_report(rep,dispatch,stats,prior[r])
            if w13:
                p,=dispatch['paths']
                changed=rep['changed_rows']
                ids=rep['expert_ids'][p+'.w13']
                require(rep['attempts']['hits']==stats['steps'] and
                        changed[p+'.w13']*2==stats['valid_rows'] and not changed[p+'.w2']
                        and ids and ids==rep['expert_ids'][p+'.w2']==sorted(set(ids))
                        and all(type(x) is int and 0<=x<dispatch['experts'] for x in ids)
                        and set(prior[r].get('ids',[]))<=set(ids),'W13_READERS')
                prior[r]['ids']=ids
                stats.update(experts_seen=ids,experts_unseen=sorted(set(range(dispatch['experts']))-set(ids)))
            observed.append(stats)
        require(all(observed[0][k]==observed[1][k] for k in
                    ('members','valid_rows','skipped_slots','reads','steps','combined')), 'GROUP_SCHEDULE')
        if i<2:
            require(set(observed[0]['members'])=={'1'}, 'GROUP_SINGLE')
        if w13:
            require(observed[0]['experts_seen']==observed[1]['experts_seen'],'W13_ROUTE')
        wave['readers']=wave.pop('images')
    result['readers']=result.pop('images')
    result.update(scope=dispatch['selection'],version=contract['version'],operands=proofs,
                  binding_coverage=len(dispatch['paths'])*2,distribution=observed,
                  persistent=all(min(w['hits'])>0 for w in result['waves']),
                  change_on_all_paths=not any(x['without_change'] or x['without_multi']for x in observed),
                  mechanism='W4A8 consumer scale only',opening=doc(label+'-open')['elapsed_seconds'],
                  cleanup=doc(label+'-clean')['elapsed_seconds'])
    if w13:
        expected=[dispatch['paths'][0]+'.w2']
        result.update(change_on_all_paths=all(x['without_change']==x['without_multi']==expected
                                              for x in observed),
                      mechanism=contract['relation'],unit=contract['unit'],target='w13_weight_scale',
                      all_experts_observed=all(not x['experts_unseen'] for x in observed))
    if activating:
        changes=[min(w['hits'])>0 for w in result['waves']]
        if contract['mode']=='shared_int8':
            require(all(w['hits']==[0,0] for w in result['waves'][:2]),'GROUP_FALSE_SHARED')
            changes=changes[2:]
        result.update(persistent=all(changes),change_on_all_paths=not any(
            x['unchanged_visible'] or x['without_multi_visible'] or x['opaque'] for x in observed),
            change_on_visible=not any(x['unchanged_visible'] or x['without_multi_visible']for x in observed),
            mechanism=contract['relation'],unit=contract['unit'])
    return result


def contracts_match(now,initial,name,*,members=(0,1)):
    return len(now)==len(initial)==len(members) and len(set(members))==len(members) and all(
        all(site[k]==past['sites'][name][k] for k in ('ticket','dispatch','witness','ownership'))
        for site,past in zip(now,initial,strict=True))


def reference_rank(proof, boot, rank, group):
    """Account for every W2 call, even when the native operator mutates its arguments."""
    paths=group['paths']
    width=group['intermediate']//2
    reads=proof['reads']
    rows=proof['scheduled']*group['k']
    require(proof['rank']==rank and proof['boot']==boot
            and proof['pins']==proof['injections']==0 and not proof['qualification_granted']
            and amount(proof['scheduled']) and rows>0
            and proof['counters']==dict(w2=len(paths)) and len(reads)==len(paths)>0,
            'REFERENCE_SCOPE')
    changes=[]
    total=dict(code_bytes=0,changed=0,add128=0,scale_bytes=0,scale_changed=0)
    for index,(site,r) in enumerate(zip(paths,reads,strict=True)):
        require(r['site']==site and r['layer']==index and r['input_shape']==[rows,width]
                and r['scale_shape'] in ([rows],[rows,1]),'REFERENCE_PATH')
        require(all(type(r[k]) is bool for k in ('stream_same','device_codes','device_scale',
                    'original_codes_held','original_scale_held')), 'REFERENCE_FLAGS')
        for name,size in (('codes',width*rows), ('scale',4*rows)):
            diff=r[name]
            require(all(amount(diff[k]) for k in ('bytes','changed','add128','low_nibble_preserved'))
                    and all(isinstance(diff[k],str) and len(diff[k])==64
                            and all(c in '0123456789abcdef' for c in diff[k]) for k in ('before','after'))
                    and diff['bytes']==size and diff['add128']<=diff['changed']<=size
                    and (size-diff['changed']+diff['add128'])<=diff['low_nibble_preserved']<=size
                    and (diff['changed']==0)==(diff['before']==diff['after']),'REFERENCE_BYTES')
        q,s=r['codes'],r['scale']
        total['code_bytes']+=q['bytes']
        total['changed']+=q['changed']
        total['add128']+=q['add128']
        total['scale_bytes']+=s['bytes']
        total['scale_changed']+=s['changed']
        problems=[k for k in ('stream_same','device_codes','device_scale',
                              'original_codes_held','original_scale_held') if not r[k]]
        if q['changed'] or s['changed'] or problems:
            changes.append(dict(layer=index,failed_checks=problems,codes=q['changed'],
                                add128=q['add128'],scale=s['changed']))
    return dict(rank=rank,boot=boot,scheduled=proof['scheduled'],k=group['k'],
                physical_rows=rows,width=width,layers=len(paths),differences=changes,**total)


def shared_reference_rank(report,boot,rank,group):
    """V1 four-layer development observation. No grant, per-step read edges only."""
    require(report['rank']==rank and report['boot']==boot and report['complete'] is True
            and report['injections']==report['pins']==0 and report['qualification_granted'] is False
            and report['failure'] is None,'SHARED_REFERENCE')
    n=report['scheduled']
    plan=group['replay']
    layers=group['geometry']['layers']
    sequence=report['reads']
    require(type(n) is int and n>0 and [r['logical'] for r in sequence]==layers
            and len(layers)==len(set(layers))>0,'SHARED_LAYER_SET')
    full=0
    trimmed=0
    for edge in sequence:
        logical=edge['logical']
        replay=plan is not None and logical>=plan['start'] and report['rows']['sample'] is not None
        rows=min(n,plan['window']) if replay else n
        if replay:
            trimmed+=1
        else:
            full+=1
        if edge['mapping']=='direct':
            require(edge['physical']==logical,'SHARED_DIRECT_OWNER')
        else:
            require(edge['mapping']=='replay_cursor' and replay
                    and edge['physical']==logical-plan['start'],'SHARED_REPLAY_OWNER')
        require(edge['members']==[0,1] and edge['member']==rank and edge['rows']==rows
                and edge['gate_scale']=='bf16_qmm' and edge['dequant_scale']=='fp32_swiglu'
                and edge['down_scale']=='bf16_qmm' and edge['join']=='torch._foreach_add[0][0]'
                and edge['path']=='A8_INT_FUSED' and edge['injections']==0,'SHARED_EDGE')
        local=edge['mode']=='SHARED_EXPERT_DATA_PARALLEL_ONLY'
        require(local or edge['mode']=='TENSOR_PARALLEL','SHARED_MODE')
        width=(rows+1)//2 if local else rows
        start=rank*width if local else 0
        valid=max(0,min(rows-start,width))
        require(edge['executed']==width and edge['start']==start and edge['valid']==valid
                and edge['consumed'] is (valid>0),'SHARED_COUNT')
    counts=report['rows']['counts']
    require(counts.get('full_reads',0)==full and counts.get('full_rows',0)==n*full
            and counts.get('compacted_reads',0)==trimmed,'SHARED_FULL_ROWS')
    if trimmed:
        tail=min(n,plan['window'])
        require(counts.get('compacted_steps')==1 and counts['compacted_rows']==tail*trimmed
                and counts.get('excluded_rows',0)==(n-tail)*trimmed
                and report['rows']['sample']==dict(layer=plan['start'],scheduled=n,retained=tail,
                                                   suffixes=[[n,0,tail]]),'SHARED_TAIL')
    else:
        require(report['rows']['sample'] is None and counts.get('compacted_steps',0)==0,
                'SHARED_NO_TAIL')
    return report


def reference_summary(doc, api, group, archive, model, wheel, software, *, shared=False):
    run=api['frontend']['run']
    boots=[r['boot'] for r in api['identity']]
    require(len(set(boots))==len(boots)==2 and run==doc('starting')['run'], 'REFERENCE_BOOTS')
    inspect=shared_reference_rank if shared else reference_rank
    reports=[inspect(doc('readback-'+str(i)),boot,i,group) for i,boot in enumerate(boots)]
    require(reports[0]['scheduled']==reports[1]['scheduled'],'REFERENCE_SCHEDULE')
    audit=('initial','pre-observation','post-observation','ending')
    for phase in audit:
        stamp=doc(phase)
        require(stamp['service']==run and stamp['active_key'] is None
                and stamp['inflight']==stamp['exit_code']==0 and not stamp['qualification_granted']
                and [r['boot'] for r in stamp['identity']]==boots
                and [r['rank'] for r in stamp['ranks']]==[0,1]
                and all(r['ok'] and r['value']['owner'] is None and
                        r['value']['frame_count']==r['value']['request_count']==0
                        and r['value']['report']==dict(idle=True,pins=0) for r in stamp['ranks']),
                'REFERENCE_AUDIT')
    first,=doc('observe')
    repeat,=doc('repeat')
    require(first['input_sha256']==repeat['input_sha256'] and all(
        x['index']==0 and len(x['response']['choices'])==1
        and x['response']['choices'][0]['index']==0
        and x['response']['choices'][0]['token_ids']==x['tokens']
        and len(x['tokens'])==4 for x in (first,repeat)), 'REFERENCE_RESPONSES')
    same=first['tokens']==repeat['tokens']
    release=doc('release')
    if shared:
        require(all(x['response']['usage']['prompt_tokens']==reports[0]['scheduled'] for x in (first,repeat))
                and reports[0]['rows']==reports[1]['rows']
                and all(all(a[k]==b[k] for k in ('logical','physical','mapping','mode','rows','executed'))
                        for a,b in zip(reports[0]['reads'],reports[1]['reads'],strict=True)),
                'SHARED_REFERENCE_RANKS')
    result=dict(run=run,injections=0,same_tokens=same,qualification_granted=False)
    require(doc('completed')==dict(run=run,results=[result],plugin=False,qualification_granted=False)
            and release['completed']==1 and release['removed'] and not release['exit'],
            'REFERENCE_RELEASE')
    return dict(result, archive=archive,model=model,wheel=wheel,software=software,
                reader='gate_qmm.dequant_swiglu.down_qmm._foreach_add' if shared else 'torch_npu.npu_grouped_matmul',
                original_operands=True,
                input_sha256=first['input_sha256'],tokens=[first['tokens'],repeat['tokens']],
                ranks=reports,audits=list(audit),release=release,
                reviewer=sha(Path(__file__).read_bytes()))


def _archive(raw,limit=512*1024*1024):
    """Inflate in bounded chunks. Seek-heavy layer replay reads the archive once."""
    import gzip
    if type(limit) is not int or limit<0:
        raise ValueError('ARCHIVE_LIMIT')
    target=io.BytesIO()
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
        while target.tell()<=limit:
            chunk=stream.read(min(2<<20,limit+1-target.tell()))
            if not chunk:
                target.seek(0)
                return tarfile.open(fileobj=target,mode='r:')
            target.write(chunk)
    target.close()
    return tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz')


def interrupted_stack(doc, members, api, state, profile, contracts):
    """Recover only the fully audited prefix of a failed expert-stack run.

    A truncated clean has no recovery verdict. Never infer one from the exit
    acknowledgement, a health check or the next instance.
    """
    require(profile['protocol']=='q4-ep-stack' and 'exercise' not in profile and
            state['phase']=='FAILED' and state['error']=='SERVICE_PROBE_FAILED' and state['exit']==1 and
            len(contracts)==7 and len({c['name'] for c in contracts})==7, 'INTERRUPTED_SCOPE')
    missing=[c for c in contracts if c['mode']=='shared_int8']
    require(len(missing)==1 and missing[0]['public']=='quant.batch_scale_crowding', 'INTERRUPTED_TARGET')
    excluded=missing[0]
    run=api['frontend']['run']
    release=doc('release')
    ack=doc('exit-ack-0')
    generation=2*(len(contracts)-1)+1
    name='dcat-batch_scale_crowding-'
    query=doc(name+'query-4')
    clean=doc(name+'clean')
    require(doc('exit-open')==dict(run=run,generation=generation) and
            ack['query']['run']==ack['run']==run and ack['boot']==api['api_boot'] and ack['pid']==api['api_pid']
            and not ack['failed'] and ack['api']==ack['unfinished']==ack['inflight']==0
            and ack['accepted']==ack['complete']>0 and release['completed']==generation-1
            and release['removed'] and release['exit']==0, 'INTERRUPTED_EXIT')
    require(query['exit_code']==0 and query['service']==run and
            query['active_key']['key']==[run,query['active_key']['owner'],generation,excluded['name']]
            and [r['rank'] for r in query['ranks'] if r['ok']]==api['members'] and
            clean['exit_code']==5 and clean['code']=='SERVICE_RESPONSE_LIMIT_CHECK_STATUS' and
            clean['public_name']==excluded['public'] and clean['command']['verb']=='clean' and
            doc(name+'clean-command')==dict(argv=['dcat','clean',excluded['public']],exit=5) and
            not any(k.startswith('device/cfe-batch_scale_crowding-') or
                    k in ('device/completed.json','device/ending.json','device/'+name+'result.json')
                    for k in members), 'INTERRUPTED_RECEIPTS')
    return [c for c in contracts if c!=excluded],dict(
        phase=state['phase'],generation=generation,excluded=excluded['name'],first_error=clean['code'],
        command='dcat clean',recovery_proven=False,cfe_started=False)


def review(folder, *, interrupted=False):
    """Verify the exact wheel, group and generation. Never enroll the test runtime."""
    from tools.service_validation.paired_scope import wheel_software
    from fault_injection.b3.service_qsa_prebound import NAMES as PRODUCER_NAMES, READERS, FILTER, verify_group
    from fault_injection.b3.service_projection_readers import ReaderStep
    evidence = json.loads((folder/'evidence.json').read_bytes())
    path=folder/'evidence.tar.gz'
    raw=path.read_bytes()
    phase='FAILED' if interrupted else 'FINISHED'
    require(sha(raw)==evidence['local_archive_sha256'] and evidence['phase']==phase
            and evidence['guard_ended'] and not evidence['qualification_granted'],'ARCHIVE')
    with _archive(raw) as tg:
        require(len(tg.getnames())==len(set(tg.getnames())),'DUPLICATE')
        def read(name):
            member=tg.getmember(name)
            require(member.isfile(),'PATH')
            return tg.extractfile(member).read()
        def doc(name):
            return json.loads(read('device/'+name+'.json'))
        guard=[json.loads(x) for x in read('bounded.jsonl').splitlines()]
        require(guard[0]['phase']=='begin' and guard[-1]['phase']=='guard_ended' and
                not any(g['phase'] in ('health_hold','check_error') for g in guard),'GUARD')
        for part in ('check','device','in'):
            mp=part+('/inputs.json' if part=='in' else '/files.json')
            for file,digest in json.loads(read(mp)).items():
                require(sha(read(part+'/'+file))==digest,'MANIFEST_'+file)
        check=json.loads(read('check/state.json'))
        actual=doc('state')
        require(not check['devices_used'] and actual['devices_used'] and
                actual['image']==check['image']==evidence['image'] and
                actual['inputs']==check['inputs']==sha(read('in/inputs.json'))==evidence['inputs'] and
                check['phase']=='FINISHED' and actual['phase']==phase and
                not any(m['qualification_granted'] for m in (check,actual)),
                'ENVIRONMENT')
        build=json.loads(read('in/build.json'))
        wheel=read('in/'+build['wheel'])
        profile=json.loads(read('in/profile.json'))
        task=profile['protocol']
        unarmed='route_control' in profile
        require(not unarmed or profile['route_control']=='no-grant.1' and 'route_waves' in profile,
                'CONTROL_PROTOCOL')
        route_plan=None
        if 'route_waves' in profile:
            from . import ep_wave_review
            route_plan=ep_wave_review.plan(profile,json.loads(read('in/images.json')),
                                           json.loads(read('check/route-waves.json')))
        require(not interrupted or task=='q4-ep-stack','INTERRUPTED_TASK')
        focus='exercise' in profile
        rounding=profile.get('measurement')=='projection-shared-rounding-v1'
        route_fixed=profile.get('measurement')=='projection-w13-fixed-check-v1'
        fixed=route_fixed or profile.get('measurement')=='projection-fixed-scale-v1'
        gain_replay=profile.get('measurement')=='projection-gate-gain-v1'
        numeric=rounding or fixed or gain_replay or profile.get('measurement')=='projection-numeric-v1'
        if numeric:
            from . import projection_numeric
            require(not focus and not interrupted,'NUMERIC_ONLY')
        combined=task=='q4-combined'
        bound_cycles=combined and profile.get('exercise')=='q4-bound-cycles-v1'
        require(task in ('q4-combined','qsa-production','qsa-readers','qsa-boundary','q4-grouped-scale','q4-grouped-activation',
                         'q4-grouped-reference','v41-queries','v41-batched-queries','qsa-snapshots','v41-snapshots','v41-shared-reference',
                         'v41-shared-snapshots','v41-shared-inputs','v41-batched-shared','v41-ep-inputs','v41-batched-routed','q4-w13-snapshots','q4-ep-w13-snapshots','q4-ep-inputs','q4-ep-shared','q4-ep-all','q4-ep-previous','q4-ep-routes','q4-dp-queries','q4-ep-stack','q4-dp-scales','q4-dp-persistent'),'TASK')
        shared=task=='v41-shared-reference'
        inputs=task in ('v41-shared-inputs','v41-batched-shared')
        shared_ffn=inputs or task=='v41-shared-snapshots'
        routed=task in ('v41-ep-inputs','v41-batched-routed')
        batched=task in ('v41-batched-queries','v41-batched-shared','v41-batched-routed')
        v41=batched or routed or shared or shared_ffn or task in ('v41-queries','v41-snapshots')
        scales=task=='q4-dp-scales'
        limited=task=='q4-dp-persistent'
        weight_layers=None
        if limited:
            from fault_injection.b3.service_qsa_replicas import weight_subset
            weight_layers=weight_subset(profile['weight_layers'])
        snapshots=limited or scales or task in ('qsa-snapshots','v41-snapshots','v41-shared-snapshots')
        activation=task=='q4-grouped-activation'
        reference=task=='q4-grouped-reference'
        shared_packets=task=='q4-ep-shared'
        layered=task=='q4-ep-stack'
        combined_packets=layered or task=='q4-ep-all'
        previous_packets=task=='q4-ep-previous'
        routes=task=='q4-ep-routes'
        packets=routes or previous_packets or combined_packets or shared_packets or task=='q4-ep-inputs'
        replicated=limited or scales or task=='q4-dp-queries'
        ep=combined or replicated or packets or task=='q4-ep-w13-snapshots'
        w13=task in ('q4-ep-w13-snapshots','q4-w13-snapshots')
        grouped=packets or w13 or activation or reference or task=='q4-grouped-scale'
        is_reader=task=='qsa-readers'
        boundary=task=='qsa-boundary'
        units=(*ReaderStep.units,'producer') if replicated or boundary or bound_cycles else ReaderStep.units if is_reader else ('producer',)
        NAMES=PRODUCER_NAMES+READERS if replicated or boundary else READERS if is_reader else PRODUCER_NAMES
        if grouped:
            from fault_injection.b3.service_expert_binding import NAMES,ACTIVATIONS,FILTER,verify_record as verify_group
            if packets:
                from fault_injection.b3.service_expert_binding import EP_INPUTS as NAMES, EP_FILTER as FILTER
                if routes:
                    from fault_injection.b3.service_expert_binding import ROUTE_NAMES as NAMES
                    from fault_injection.b3 import service_expert_binding as route_binding
                    if getattr(route_binding,'ROUTE_AXIS',None)=='ep_routes.1':
                        from fault_injection.b3.service_expert_binding import FILTER
                elif previous_packets:
                    from fault_injection.b3.service_expert_binding import EP_PREVIOUS as NAMES
                elif combined_packets:
                    from fault_injection.b3.service_expert_binding import EP_ALL as NAMES
                    if layered:
                        from fault_injection.b3.service_expert_binding import FILTER
                elif shared_packets:
                    from fault_injection.b3.service_expert_binding import EP_SHARED as NAMES
                units=(*ReaderStep.units,'producer')
            elif w13:
                from fault_injection.b3.service_expert_binding import W13_FILTER as FILTER, PERSISTENT as NAMES
                units=('persistent_scale',)
            elif activation:
                NAMES,units=ACTIVATIONS,('producer','borrowed_input')
            else:
                units=('consumer_scale',)
        if v41:
            from fault_injection.b3.service_v41_prebound import BATCHED,NAMES,FILTER,verify_group
            if batched:
                NAMES=BATCHED
            units=(*ReaderStep.units,'producer')
        if routed:
            from dcatpfi_tools.service_ep_inputs import BATCHED,NAMES,FILTER,verify_group
            if batched:
                NAMES=BATCHED
            from . import ep_input_review
        elif inputs:
            from fault_injection.b3.service_shared_inputs import BATCHED,NAMES,FILTER,verify_group
            if batched:
                NAMES=BATCHED
        elif shared_ffn:
            from fault_injection.b3.service_shared_prebound import FILTER,verify_group
        if snapshots:
            from fault_injection.b3.service_qsa_prebound import PERSISTENT as NAMES
            from fault_injection.b3.service_projection_snapshots import PersistentStep
            units=PersistentStep.units
            if scales:
                from fault_injection.b3.service_qsa_replicas import SCALES as NAMES
                units=('persistent_scale',)
        require(sha(wheel)==build['sha256']==evidence['build']['sha256'] and
                build['clean_builds']==2 and {k:v for k,v in profile.items()
                if not numeric or k!='measurement'}==
                (dict(model='v41',operation='dedicated-visual',protocol=task,
                      **({'exercise':profile['exercise']} if focus else {})) if v41 else
                 dict(api_count=1,model='q4',operation='dedicated-visual',protocol=task,
                      **({'exercise':profile['exercise']} if focus and (combined or layered or task=='q4-dp-queries') else {}),
                      **({'route_waves':route_plan['protocol']} if route_plan else {}),
                      **({'route_control':'no-grant.1'} if unarmed else {}),
                      **({'weight_layers':profile['weight_layers']} if limited else {}))),
                'BUILD')
        with zipfile.ZipFile(io.BytesIO(wheel)) as z:
            files,expected=wheel_software(z)
            # Closed receipts predate external preflight and evidence only their built-in map.
            plan=z.read('fault_injection/b3/projection_targets.json')
        pre=json.loads(read('check/precheck.json'))
        capture=json.loads(read('check/producer-scope.json'))
        defs=json.loads(plan)
        contracts=[v for v in defs['contracts'] if v['unit'] in units]
        if combined:
            from . import combined_review, combined_trial
            FILTER={}
            if bound_cycles:
                from dcatpfi_tools.b3_public_names import service_public_names
                from dcatpfi_tools.service_combined import SUPPORTED
                NAMES=list(SUPPORTED)
                public={v['internal_name']:k for k,v in service_public_names().items()
                        if v['internal_name'] in NAMES}
                contracts=combined_trial.contracts(contracts,NAMES,public)
            else:
                contracts=[v for v in contracts if v['row']==9]
                NAMES=['b3.row9.quant_saturation']
                require(profile.get('exercise')=='q4-saturation-continuity-v1' and not numeric
                        and len(contracts)==1 and contracts[0]['public']=='quant.saturation'
                        and contracts[0]['mode']=='saturation','COMBINED_CONTRACT')
        if previous_packets:
            contracts=[v for v in contracts if v['mode']=='previous']
            require(len(contracts)==1 and contracts[0]['unit']=='borrowed_input','PREVIOUS_CONTRACT')
        if previous_packets or layered or bound_cycles:
            require(json.loads(read('check/previous-render.json'))==dict(
                geometry_only=True,offset=17,image_tokens=64,lengths=[101,93,101,93,101,93,101]),
                'PREVIOUS_RENDER')
        elif routes:
            from . import ep_route_review
            require(not numeric and not focus and not interrupted,'EP_ROUTE_PROFILE')
            bound,contracts=ep_route_review.descriptions()
        elif packets and not combined_packets:
            contracts=[v for v in contracts if (v['mode']=='shared_int8')==shared_packets]
        if v41 and not snapshots and not batched:
            excluded=[v for v in contracts if v['mode']=='shared_int8']
            expected_limit=dict(reason='SERVICE_SINGLE_SEQUENCE',excluded=excluded,
                                plan_scope=defs['development']['v41_dummy']['scope'],
                                devices_used=False,qualification_granted=False)
            require(len(excluded)==1 and json.loads(read('check/query-limit.json'))==expected_limit,
                    'V41_CAPACITY')
            contracts=[v for v in contracts if v not in excluded]
        require(sha(plan)==capture['manifest'] and capture['filter']==FILTER and
                (bound if routes else contracts)==capture['contracts'] and set(NAMES)==set(pre['variants']) and
                pre['variants']=={c['name']:c['public'] for c in contracts} and
                pre['software']['sha256']==expected and pre['devices_used'] is pre['plugin'] is False,
                'INSTALL')
        require(pre.get('numeric_sample',False) is numeric and
                doc('starting').get('numeric_sample',False) is numeric, 'NUMERIC_LAUNCH')
        if numeric:
            NAMES=projection_numeric.scope(profile,NAMES)
            contracts=[v for v in contracts if v['name'] in NAMES]
            require(len(contracts)==len(NAMES)==(1 if rounding or gain_replay else 2 if fixed else 3),'NUMERIC_SCOPE')
            if rounding or inputs or routed or (fixed and task=='v41-batched-queries'):
                require((task in ('v41-batched-shared','v41-batched-routed') and not rounding or
                         task=='v41-batched-queries' and (fixed or rounding and contracts[0]['mode']=='shared_int8'))
                        and pre['argv'].count('--shutdown-timeout')==1
                        and pre['argv'][pre['argv'].index('--shutdown-timeout')+1]=='40',
                        'ROUNDING_SCOPE')
        soak=None
        if bound_cycles:
            from . import saturation_review
            soak=combined_review.bound_plans(profile,json.loads(read('in/images.json')),
                                             json.loads(read('check/bound-waves.json')))
        elif profile.get('exercise')=='q4-saturation-continuity-v1':
            from . import saturation_review
            soak=saturation_review.plan(profile,json.loads(read('in/images.json')),
                                        json.loads(read('check/saturation-waves.json')))
        if focus and not combined:
            from tools.service_validation.v41_batch_review import direct_selection,check_direct
            contracts=direct_selection(profile,contracts)
            NAMES=[x['name'] for x in contracts]
            if v41:
                check_direct(doc,json.loads(read('check/direct-inputs.json')),contracts,routed=routed)
        apis=doc('startup')
        api,=apis
        args=pre['argv']
        exit_report={}
        if v41 and snapshots:
            from tools.service_validation.replica_archive import exit_budget
            started=doc('starting')
            if '--shutdown-timeout' in args or any('worker_timeout' in s for s in (pre,started)):
                exit_report['exit_budget']=exit_budget(pre,started,22)
            else:
                # Older sealed jobs used the framework default. An idle
                # receipt before termination cannot prove a graceful exit.
                exit_report['exit_budget']=None
        require(args==doc('starting')['argv'] and args[:2]==['vllm','serve']
                and api['scheduler_sources']==pre['sources'] and api['dedicated'] and
                not api['plugin'] and not api['bindings'] and api['frontend']['engines']==([0,1] if ep else [0])
                and api['members']==[0,1] and api['tp_groups']==({'0':[0],'1':[1]} if ep else {'0':[0,1]}) and
                ('--enable-expert-parallel' in args)==(ep or v41) and api['frontend']['api_count']==1,'SERVICE')
        owners=None
        if ep:
            from dcatpfi_tools.service_replicas import merge_views
            from fault_injection.b3.service_snapshot_ownership import Owners
            owners=Owners.bind(merge_views(apis),api['identity'])
            require(owners.tp==((0,),(1,)) and '--enable-prefix-caching' in args and
                    '--async-scheduling' in args and '--enforce-eager' in args and
                    all(args.count(k)==1 and args[args.index(k)+1]==v for k,v in (
                        ('--api-server-count','1'),('--tensor-parallel-size','1'),
                        ('--data-parallel-size','2'),('--data-parallel-size-local','2'))),'EP_SERVICE')
        if v41:
            if batched:
                require(all(args.count(k)==1 and args[args.index(k)+1]==v for k,v in
                            (('--max-num-seqs','8'),('--max-num-batched-tokens','2048')))
                        and 'check/query-limit.json' not in tg.getnames(),'V41_BATCH_PROFILE')
            require('--load-format' in args and args[args.index('--load-format')+1]=='dummy'
                    and '--no-enable-prefix-caching' in args and '--no-async-scheduling' in args
                    and all(actual['model'][k]==h for k,h in
                            defs['development']['v41_dummy']['metadata'].items()),'V41_DEVELOPMENT')
        run=api['frontend']['run']
        if reference or shared or unarmed:
            ack=doc('exit-ack-0')
            require(doc('exit-open')==dict(run=run,generation=0)
                    and ack['query']['operation']=='startup' and ack['query']['run']==ack['run']==run
                    and not ack['failed'] and ack['api']==ack['unfinished']==ack['inflight']==0
                    and ack['boot']==api['api_boot'] and ack['pid']==api['api_pid']
                    and not any(n.startswith(('device/permit','device/exit-','device/dcat-','device/cfe-'))
                                and n not in ('device/exit-open.json','device/exit-ack-0.json')
                                for n in tg.getnames()),
                    'REFERENCE_NO_CONTROL')
            boots={str(s['rank']):s['boot'] for s in api['sites']}
        else:
            permit=doc('permit-scope')
            require(permit['scope']=='isolated-development' and set(permit['targets'])==set(NAMES)
                    and set(permit['boots'])=={'0','1'} and len(set(permit['boots'].values()))==2 and
                    permit['sha256']==sha(json.dumps({k:v for k,v in permit.items() if k!='sha256'},
                                                     sort_keys=True).encode()),'GRANT')
            boots=permit['boots']
        for rank,x in enumerate(api['identity']):
            software=x['software']
            require(x['rank']==rank and x['boot']==boots[str(rank)] and
                    x['tp']==([rank] if ep else [0,1]) and x['ep']==([0,1] if v41 or ep else None) and
                    x['profile']==('q4' if ep else 'v41-tp2-ep2' if v41 else 'q4-tp2') and
                    x['runtime']['runner']==('v1' if v41 else 'v2') and
                    x['prefix'] is (not v41) and x['async_scheduling'] is (not v41) and
                    x['eager'] and not x['plugin'] and not x['measure'] and x['capacity']==(1 if v41 and not batched else 8) and
                    software['sha256']==expected and 'dcatpfi_tools/service_dedicated_worker.py' in software['loaded']
                    and all(files[k]==v for k,v in software['loaded'].items()),'WORKER')
        if unarmed:
            from .ep_wave_control import control
            return control(doc,api,args,route_plan,owners,NAMES,archive=evidence['local_archive_sha256'],
                           model=actual['model'],wheel=build['sha256'],implementation=expected,image=actual['image'])
        if reference or shared:
            name=NAMES[0]
            require(len(NAMES)==1 or shared,'REFERENCE_SCOPE')
            sites=[side['sites'][name] for side in api['sites']]
            verify_group(sites,[0,1])
            require(all(site['dispatch']['manifest']==sha(plan) and
                        site['reason']=='ValueError SERVICE_READ_ONLY' for site in sites),
                    'REFERENCE_SELECTION')
            return reference_summary(doc,api,sites[0]['dispatch'],evidence['local_archive_sha256'],
                                     actual['model'],build['sha256'],expected, shared=shared)
        require(doc('catalogue-command')==dict(argv=['dcat','list'],exit=0) and
                doc('catalogue')['service']==run,'CATALOGUE')
        controls=[]
        if is_reader:
            ref,=doc('dcat-'+contracts[0]['public'].split('.')[-1]+'-base')
            for i in range(8):
                label='control-'+str(i)
                x,=doc(label)
                idle=doc(label+'-idle')
                choice,=x['response']['choices']
                require(x['input_sha256']==ref['input_sha256'] and choice['index']==0 and
                        choice['token_ids']==x['tokens'] and len(x['tokens'])==4 and
                        idle['service']==run and idle['exit_code']==0 and idle['active_key'] is None
                        and [r['rank'] for r in idle['ranks']]==[0,1] and
                        all(r['ok'] and r['value']['owner'] is None and
                            r['value']['report']==dict(idle=True,pins=0) for r in idle['ranks']),
                        'PRE_GRANT_CONTROL')
                controls.append(dict(tokens=x['tokens'],input_sha256=x['input_sha256'],
                                     sha256=sha(read('device/'+label+'.json'))))
        cycles=[]
        if interrupted:
            contracts,failed=interrupted_stack(doc,tg.getnames(),api,actual,profile,contracts)
            NAMES=[c['name'] for c in contracts]
        for contract in contracts:
            name=contract['name']
            subset=weight_layers if contract['mode']=='weight' else None
            sites=[side['sites'][name] for side in api['sites']]
            if combined:
                proof=combined_trial.selection(sites,owners,api['identity'],name)
                selection=doc('combined-scope')
                if bound_cycles:
                    require(set(selection)==set(NAMES), 'BOUND_SELECTION')
                    selection=selection[name]
                require(proof==selection and proof['manifest']==sha(plan)
                        and all(s['binding']==permit['targets'][name][str(s['rank'])] for s in sites),
                        'COMBINED_SELECTION')
                for cfe in (False,True):
                    cycles.append(combined_review.cycle(doc,apis,permit,contract,cfe,owners,sites,proof,soak[name] if bound_cycles else soak))
                continue
            if replicated:
                from fault_injection.b3.service_qsa_replicas import verify_sites
                verify_sites(sites,owners,api['identity'],name,weight_layers=subset)
            elif packets:
                from fault_injection.b3.service_expert_replica import verify_inputs
                verify_inputs(sites,owners,name,layered=layered or (routes and 'layer_axis' in sites[0]['dispatch']))
            elif ep:
                from fault_injection.b3.service_expert_replica import verify
                verify(sites,owners)
            else:
                verify_group(sites,[0,1])
            require(all(site['dispatch']['manifest']==sha(plan) and site['reason']=='ValueError SERVICE_READ_ONLY'
                        and site['witness']==permit['targets'][name][str(site['rank'])] for site in sites),
                    'BOOT_SELECTION')
            for cfe in ((False,) if numeric else (False,True)):
                if routed:
                    cycles.append(ep_input_review.cycle(doc,apis,permit,contract,cfe,batched=batched))
                elif grouped:
                    cycles.append(grouped_cycle(doc,apis,permit,contract,cfe,owners=owners,layered=layered,
                                          route_plan=route_plan,soak=soak,previous_images=json.loads(read('in/images.json')) if previous_packets else None))
                else:
                    cycles.append(cycle(doc,apis,permit,contract,cfe,boundary=boundary,v41=v41,
                                        replica_owners=owners if replicated else None,weight_layers=subset,
                                        shared_ffn=shared_ffn,batched=batched,
                                        capacity='fault_injection/b3/service_snapshot_budget.py' in files,
                                        barriers='fault_injection/b3/service_snapshot_ballot.py' in files,
                                        numeric=numeric,rounding=rounding,gain_replay=gain_replay,soak=soak))
        if numeric and (layered or routed):
            from . import routed_numeric
            for result, contract in zip(cycles, contracts, strict=True):
                routed_numeric.attach(doc, result, contract, layered, replay=route_fixed)
        if (combined_packets or previous_packets) and not soak:
            require(all(w.get('samples') for c in cycles for w in c['waves']),'EP_MISSING_SAMPLES')
        cycles.sort(key=lambda c:c['generation'])
        if bound_cycles:
            combined_trial.check_order([dict(c,name=c['variant'],entry=c['program']) for c in cycles])
            require(doc('completed')['results']==[doc(('dcat-' if c['program']=='dcat' else 'cfe-')+
                    c['public'].split('.')[-1]+'-result') for c in cycles], 'BOUND_COMPLETED')
        release=doc('release')
        if not interrupted:
            require(len(doc('completed')['results'])==release['completed'] and
                    doc('ending')['active_key'] is None and doc('completed')['run']==run,'FINAL')
        require(release['completed']==len(cycles)==(1 if numeric else 2)*len(NAMES) and
                len({v for c in cycles for v in c['operation']})==2*len(cycles) and
                [c['generation'] for c in cycles]==list(range(1,len(cycles)+1)) and
                release['removed'],
                'FINAL')
        return dict(schema=1, archive=evidence['local_archive_sha256'], wheel=build['sha256'],
                    manifest=sha(plan), implementation=expected, run=run, release=release,
                    model=actual['model'], image=actual['image'], cycles=cycles, scope=FILTER,
                    pre_grant=controls, protocol=task, **exit_report,
                    **({'route_waves':route_plan['protocol']} if route_plan else {}),
                    **({'interrupted':failed} if interrupted else {}),
                    **({'exercise':profile['exercise']} if focus else {}),
                    dedicated=True, partial_scope=True, yellow_elf=False, qualification_granted=False,
                    boundary_pass=[n for n in NAMES if boundary and all(
                        len(c['observed_boundaries'])==3 and c['locally_quantized_change']
                        and c['persistent'] and c['both'] and c['change_on_all_paths']
                        for c in cycles if c['variant']==n)],
                    **({'measurement_only':True} if numeric else {}),
                    **({'division_replay':True} if rounding else {}),
                    **({'fixed_scale':True} if fixed or gain_replay else {}),
                    **({'gate_gain_replay':True} if gain_replay else {}),
                    **({'route_fixed_replay':True} if route_fixed else {}),
                    dual_pass=[] if numeric else [n for n in NAMES if
                        (not routes or {x['program'] for x in cycles if x['variant']==n}
                            =={'dcat','dcatpfi-registry'}) and
                        all(x['persistent'] and (x['named_site_consumed'] and x['all_members_observed']
                             if routes else x['both'] and x['change_on_all_paths'])
                            for x in cycles if x['variant']==n)],
                    reviewer={p.name:sha(p.read_bytes()) for p in
                              (Path(__file__),Path(__file__).with_name('dedicated_review.py'),
                               *((Path(__file__).with_name('replica_archive.py'),) if exit_report.get('exit_budget') else ()),
                               *((Path(saturation_review.__file__),) if soak else ()),
                               *((Path(__file__).with_name('saturation_expert_review.py'),) if soak and (layered or combined) else ()),
                               *((Path(combined_review.__file__),Path(combined_trial.__file__),
                                  Path(__file__).with_name('replica_projection_review.py')) if combined else ()),
                               *((Path(projection_numeric.__file__),) if numeric else ()),
                               *((Path(ep_input_review.__file__),) if routed else ()),
                               *((Path(routed_numeric.__file__),) if numeric and (layered or routed) else ()),
                               *((Path(__file__).with_name('replica_projection_review.py'),
                                  Path(__file__).with_name('visual_cases.py')) if replicated else ()),
                               *((Path(__file__).with_name('visual_cases.py'),) if focus else ()),
                               *((Path(__file__).with_name('v41_batch_review.py'),) if batched else ()),
                               *((Path(__file__).with_name('ep_terminal_review.py'),
                                  Path(__file__).with_name('visual_cases.py')) if previous_packets else ()),
                               *((Path(__file__).with_name('visual_cases.py'),
                                   Path(__file__).with_name('ep_layer_review.py'),
                                   Path(__file__).with_name('ep_scale_review.py')) if layered else ()),
                                *((Path(ep_wave_review.__file__),Path(__file__).with_name('visual_cases.py'))
                                    if route_plan else ()),
                                *((Path(ep_route_review.__file__),) if routes else
                                   (Path(__file__).with_name('ep_packet_review.py'),) if packets else ()))})
