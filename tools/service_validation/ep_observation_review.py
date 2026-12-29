"""Join bounded, read-only DP2/TP1 MoE observations with both service views."""
from collections import Counter
from hashlib import sha256
import json

from dcatpfi_tools.service_ep_observer import ROWS, STEPS
from replica_archive import check, digest


def one(calls, key):
    matches = [x for x in calls if x['call']==key]
    check(len(matches)==1, 'EP_CALL_'+key)
    return matches[0]


def steps(local):
    schedule = local['scheduler']
    check(schedule and type(schedule['dummy']) is bool and not schedule['profile']
          and not local['profile'] and 0 < local['local'] == local['returned'] <= ROWS, 'EP_SCHEDULE')
    # A dummy runner can manufacture a schedule; its rows are never demand.
    if schedule['dummy']:
        check(local['local'] == 1, 'EP_DUMMY_EXTENT')
        return 0
    counts = schedule['counts']
    check(all(type(i) is int and i>0 for i in counts) and
          len(counts)==len(schedule['requests'])==len(set(schedule['requests'])) and
          0 < sum(counts)==schedule['total']==local['local'], 'EP_LOCAL_VALIDITY')
    return sum(counts)


def branch(x, ordered, height):
    calls = x['events']
    trace = [c['call'] for c in calls]
    check(x['method']=='AllGatherCommImpl' and
          x['dispatcher']=='TokenDispatcherWithAllGather', 'EP_BRANCH')
    first = [key for key in trace if key in ('apply_gmm1_act_quant','apply_gmm1')]
    check(len(first)==1,'EP_FIRST_GMM')
    route = ['_prepare_with_dp_group','prepare','_select_experts','token_dispatch',first[0],
             'apply_gmm2','apply_moe_mlp','npu_moe_token_unpermute','token_combine','fused_experts',
             'reduce_scatter','_finalize_with_dp_group','finalize']
    check([key for key in trace if key!='all_gather']==route,'EP_EVENTS')
    gather = [item for item in calls if item['call']=='all_gather']
    check(len(gather)==2 and trace[:2]==['all_gather']*2, 'EP_GATHERS')
    for r, width in zip(gather, (2048,256),strict=True):
        check(r['group']==ordered and r['dim']==0 and r['before']==[height,width]
              and r['after']==[2*height,width], 'EP_GATHER_ROWS')
    scatter = one(calls,'reduce_scatter')
    check(scatter['group']==ordered and scatter['dim']==0 and scatter['before']==[2*height,2048]
          and scatter['after']==[height,2048], 'EP_SCATTER')
    dispatch,combine = one(calls,'token_dispatch'),one(calls,'token_combine')
    check(dispatch['method']==combine['method']==x['dispatcher']
          and dispatch['shape']==[2*height,8] and combine['shape']==[2*height,2048], 'EP_SHAPES')
    fused = one(calls,'fused_experts')
    check(fused['count_type']==1 and fused['same_counts'] is fused['same_combine'] is True
          and fused['combine_shape']==combine['shape'] and len(fused['counts'])==128
          and all(type(n) is int and n>=0 for n in fused['counts']), 'EP_COUNTS')
    mask = one(calls,'npu_moe_token_unpermute')
    check(mask['dtype']=='torch.bfloat16' and len(mask['effective'])==2*height
          and all(len(r)==8 and all(type(bit) is bool for bit in r) for r in mask['effective']),
          'EP_PROBS')
    return fused,mask['effective']


def pair(rows, ordered, owners, seq):
    """Only under this observed non-SP DP branch does each source have equal extent."""
    check(len(rows)==2 and len(set(ordered))==2 and
          set(owners)==set(ordered) and all(len(v)==128 for v in owners.values())
          and sorted(sum(owners.values(),[]))==list(range(256)), 'EP_MEMBERS')
    check(all(type(r['sequence']) is int and r['sequence']==seq for r in rows), 'EP_SEQUENCE')
    valid=[steps(x) for x in rows]
    height=max(x['local'] for x in rows)
    check(2*height<=ROWS and all(r['ready']==2*height for r in rows),'EP_PADDING')
    evidence=[branch(r,ordered,height) for r in rows]
    ids=evidence[0][0]['ids']
    check(ids==evidence[1][0]['ids'] and len(ids)==2*height and
          all(len(r)==8 and all(type(i) is int and 0<=i<256 for i in r) for r in ids), 'EP_IDS')
    counts=Counter(i for r in ids for i in r)
    active = [[0,0],[0,0]]
    extra = [[0,0],[0,0]]
    dummy_nonlocal = [[0,0],[0,0]]
    for dst,(fused,mask) in enumerate(evidence):
        local=owners[ordered[dst]]
        check(fused['counts']==[counts[i] for i in local], 'EP_LOCAL_HISTOGRAM')
        for n,(route,used) in enumerate(zip(ids,mask,strict=True)):
            src,index=divmod(n,height)
            rows_out=active if index<valid[src] else extra
            for i,applied in zip(route,used,strict=True):
                if applied:
                    if i not in local:
                        # dev51 stored probs != 0, including unordered (NaN) comparisons.
                        # Count every exception. Only a runner-confirmed dummy can be
                        # quarantined here. Padding and business mismatches still fail.
                        check(rows[src]['scheduler']['dummy'] and index < rows[src]['local'],
                              'EP_NONLOCAL_WEIGHT')
                        dummy_nonlocal[src][dst]+=1
                        continue
                    rows_out[src][dst]+=1
    check(all(sum(row)==8*n for row,n in zip(active,valid,strict=True)), 'EP_MISSING_WEIGHT')
    return dict(sequence=seq, extent=height, valid=valid,
                dummy=[x['scheduler']['dummy'] for x in rows], effective=active,
                excluded=extra, dummy_nonlocal=dummy_nonlocal, ids_sha256=sha256(json.dumps(ids).encode()).hexdigest(),
                remote_to_idle=sum(active[1-i][i] for i in (0,1) if not valid[i]))


def boot_map(census):
    """In memory the keys are integer global ranks. JSON uses canonical decimals."""
    boots, order = census['boots'], census['ep']
    check(type(boots) is dict and len(boots)==len(order)==2 and
          all(type(k) is int and k>=0 for k in order) and len(set(order))==2 and
          all(type(v) is str and v for v in boots.values()) and len(set(boots.values()))==2,
          'EP_BOOT_MAP')
    if all(type(k) is str for k in boots):
        check(set(boots)=={str(i) for i in order},'EP_BOOT_MAP')
        return {i:boots[str(i)] for i in order}
    check(all(type(k) is int for k in boots) and set(boots)==set(order),'EP_BOOT_MAP')
    return boots


def review(files, report):
    first,final=[],[]
    boots=boot_map(report['census'])
    for phase,group in (('startup',first),('final',final)):
        for api in report['census']['apis']:
            path=f"device/{report['run']}-api-{api}/discovery-{phase}.json"
            check(report['receipt_sha256'][path]==digest(files[path]), 'EP_RECEIPT')
            view=json.loads(files[path])
            for item in view['status']:
                check(type(item['rank']) is int and item['boot']==boots.get(item['rank']), 'EP_BOOT')
            group.append({s['rank']:s['ep_observation'] for s in view['status']})
        check(len(group)==2 and group[0]==group[1],'EP_API_DIFFERENCE')
    order=report['workers'][0]['dp']
    check(all(w['dp']==order for w in report['workers']) and
          set(first[0])==set(final[0])==set(order),'EP_DP_ORDER')
    owners={rank:report['groups']['experts_by_ep'][str(i)]
            for i,rank in enumerate(report['census']['ep'])}
    records=[]
    for rank in order:
        before,after=first[0][rank],final[0][rank]
        check(before['sources']==after['sources']==first[0][order[0]]['sources']
              and before['site']==after['site']=='language_model.model.layers.0.mlp'
              and before['finished'] is False and not before['rows'] and not before['steps']
              and after['finished'] is True and not after['pending'] and not after['limited']
              and not after['errors'] and 0<len(after['rows'])==after['steps']<STEPS,'EP_SCOPE')
        records.append(after['rows'])
    pairs=[pair(items,order,owners,n) for n,items in enumerate(zip(*records,strict=True),1)]
    totals=[]
    for rows in records:
        demand=Counter()
        for row in rows:
            sched=row['scheduler']
            check(sched['runner']=='vllm.v1.worker.gpu.model_runner', 'EP_EXECUTOR')
            if not sched['dummy']:
                demand.update(dict(zip(sched['requests'],sched['counts'],strict=True)))
        totals.append(demand)
    check(not set(totals[0]).intersection(totals[1]),'EP_DUPLICATE_SOURCE')
    # These requests have no prefix hits. The sampled last token has no next forward.
    expected=[r['prompt_tokens']+r['completion_tokens']-1
              for group in report['waves']['usage'] for r in group
              if r['prompt_tokens_details']['cached_tokens']==0 and r['completion_tokens']>0]
    check(len(expected)==report['waves']['response_count'] and
          sorted(expected)==sorted(v for d in totals for v in d.values()),'EP_REQUEST_LENGTHS')
    final_metrics=report['load_split']['cumulative'][-1]
    check([len(totals[i]) for i in range(2)]==[
          final_metrics[report['load_split']['engine_order'].index(report['groups']['assigned'][str(r)]['dp'])]
          for r in order], 'EP_ENGINE_TOTALS')
    unowned=sum(sum(sum(row) for row in p['dummy_nonlocal']) for p in pairs)
    return dict(source=report['archive'],run=report['run'],ordered_dp=order,
                site=final[0][order[0]]['site'],sources=final[0][order[0]]['sources'],
                calls_per_worker=len(pairs),steps=pairs,requests_per_source=[len(d) for d in totals],
                both_idle=sum(not any(p['valid']) for p in pairs),
                both_active=sum(all(p['valid']) for p in pairs),
                nonlocal_dummy_bits=unowned, all_mask_bits_explained=not unowned,
                http_request_id_join_proven=False, finite_weights_proven=False,
                demand=[sum(p['valid'][s] for p in pairs) for s in (0,1)],
                only_one_source=sum(sum(bool(n) for n in p['valid'])==1 for p in pairs),
                remote_to_idle=sum(p['remote_to_idle'] for p in pairs),
                trace_closed=True, tp_sum=False, injected=False, qualification_granted=False,
                bitwise_output_proven=False, global_dispatch_order_proven=False)
