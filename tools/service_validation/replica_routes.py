"""Offline DP2 route evidence. Reuse installed primitives, never claim a device call."""
from dataclasses import dataclass

import torch

from fault_injection.b3.quant_squeeze import Span
from fault_injection.b3.service_profiles import replica_shape
from fault_injection.b3.service_catalogue import CONTRACTS, OVERFLOW_NAME, ROUTING_NAME
from fault_injection.b3.service_dispatch_ops import (Dispatch, compare_selection, overflow_weights,
                                                      quantize_scores)
from collective_routes import classify


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def natural(x):
    return type(x) is int and x >= 0


@dataclass(frozen=True, order=True)
class Origin:
    engine: int
    sequence: str
    generation: int
    choice: int
    position: int


@dataclass(frozen=True)
class Domain:
    run: str
    step: int
    tp: tuple
    ep: tuple
    origins: tuple
    dispatch: str
    profile: str | None = None

    def __post_init__(self):
        members = checked_tp(self.run, self.tp, self.profile)
        check(natural(self.step) and len(members)==len(self.ep) and set(self.ep)==set(members)
              and all(natural(i) for i in self.ep), 'TOPOLOGY')
        check(self.dispatch in ('AllGather','AllToAllV','MC2','FusedMC2'), 'UNREVIEWED_DISPATCH')
        check(len(set(self.origins))==len(self.origins) and
              all(natural(o.engine) and o.engine in (0,1) and o.sequence and
                  natural(o.generation) and natural(o.choice) and natural(o.position)
                  for o in self.origins), 'ROW_IDENTITY')


def checked_tp(run, tp, profile=None):
    check(type(run) is str and run and len(tp)==2 and len(tp[0])==len(tp[1]),'TOPOLOGY')
    width = len(tp[0])
    check(replica_shape(profile,width) if profile is not None else width in (2,8), 'TOPOLOGY')
    members=tp[0]+tp[1]
    check(len(set(members))==len(members) and all(natural(i) for i in members),'TP_MEMBERS')
    return members


@dataclass(frozen=True)
class Selection:
    domain: Domain
    plan: Dispatch


def routed(domain, reports, logical_to_physical, *, topk, shared):
    """Reconstruct the unpadded selection. No dispatch order inferred from rank."""
    n=len(logical_to_physical)
    check(n > 1 and all(natural(i) for i in logical_to_physical) and
          sorted(logical_to_physical)==list(range(n)), 'AMBIGUOUS_REPLICA_MAPPING')
    check(natural(shared) and natural(topk) and 0<topk<=n and
          len(reports)==len(domain.ep) and {r['rank'] for r in reports}==set(domain.ep), 'MISSING_EP')
    logical={}
    for report in reports:
        check(report['run']==domain.run and report['step']==domain.step and
              report['dispatch']==domain.dispatch and report['ep']==domain.ep and
              report['ok'] is True and natural(report['rank']), 'PROVENANCE')
        local=set()
        for row in report['rows']:
            if row['kind'] in ('padding','dummy'):
                check(row['origin'] is None, 'MASK_CONFLICT')
                continue
            o=row['origin']
            check(row['kind']=='valid' and o in domain.origins and o not in local, 'ROW_ORIGIN')
            local.add(o)
            # A gathered row may originate on the *other* DP engine.
            check(natural(row['source_rank']) and row['source_rank'] in domain.tp[o.engine] and row['prepare_origin']==o,
                  'PREPARE_SOURCE')
            ids=tuple(row['logical'])
            check(len(ids)==len(set(ids))==topk and all(natural(i) and i<n for i in ids),
                  'LOGICAL_TOPK')
            check(all(natural(i) for i in row['physical']) and
                  tuple(row['physical'])==tuple(logical_to_physical[i] for i in ids)+
                  tuple(range(n,n+shared)), 'PHYSICAL_DISPATCH')
            check(logical.setdefault(o,ids)==ids, 'REPLICA_CONFLICT')
    check(set(logical)==set(domain.origins), 'UNOBSERVED_VALID_ROW')
    return Selection(domain, Dispatch(tuple(logical[o] for o in domain.origins),
                                      tuple(range(len(domain.origins))), (),0,n,
                                      tuple(logical_to_physical),topk+shared))


def overflow_reference(domain, selection, ownership, destinations, weights):
    """Use observed expert-local slots, never a concatenation of source ranks.

    One logical route must correspond to one active destination. Only the
    destination coordinates of valid, routed contributions belong here.
    """
    check(selection.domain == domain, 'STALE_SELECTION')
    selection=selection.plan
    check(len(domain.origins)>0 and len(domain.origins)==len(selection.logical), 'EMPTY_OR_STALE_CALL')
    check(all(natural(i) for i in (*ownership,*ownership.values())) and
          set(ownership)==set(selection.mapping) and set(ownership.values())<=set(domain.ep), 'EXPERT_OWNER')
    index={o:i for i,o in enumerate(domain.origins)}
    seen=set()
    addresses={}
    for item in destinations:
        origin, col = item['origin'],item['column']
        check(origin in index and natural(col) and col<len(selection.logical[0]), 'ROUTED_PAIR')
        i=index[origin]
        physical=selection.mapping[selection.logical[i][col]]
        position=item['expert_slot']
        check(item['run']==domain.run and item['step']==domain.step and
              item['dispatch']==domain.dispatch and natural(item['expert']) and
              item['expert']==physical and natural(item['rank']) and item['rank']==ownership[physical] and natural(position), 'DESTINATION')
        check((i,col) not in seen and (physical,position) not in addresses, 'DUPLICATE_SLOT')
        seen.add((i,col))
        addresses[physical,position]=(i,col)
    check(len(seen)==sum(map(len,selection.logical)), 'INCOMPLETE_ORDER')
    # Within a single uniquely owned expert, only its actual slot order matters.
    ordered=tuple(addresses[key] for key in sorted(addresses))
    plan=Dispatch(selection.logical,selection.valid,ordered,selection.local_start,
                  selection.local_end,selection.mapping,selection.width)
    result, metrics=overflow_weights(plan,weights,CONTRACTS[OVERFLOW_NAME])
    return result, dict(metrics,valid_pairs=len(seen), actual_consumption=False,
                        effective_weight_deltas=int((weights!=result).sum().item()))


def selector_reference(domain, left, right, gate, prepared, selector, order, *, hash_router):
    """Compare observed inner selections separately from logical-to-physical mapping."""
    check(domain == left.domain == right.domain, 'UNALIGNED_CONTROL')
    left,right=left.plan,right.plan
    check(hash_router is False and domain.origins and len(set(order))==len(domain.origins)==len(order)
          and set(order)==set(domain.origins), 'SELECTOR_ORIGIN')
    check(tuple(gate.shape)==(len(order),len(left.mapping)) and
          left.valid==right.valid==tuple(range(len(order))) and
          len(left.logical)==len(right.logical)==len(order), 'GATE_GEOMETRY')
    actual=gate[[domain.origins.index(o) for o in order]]
    check(prepared.dtype==actual.dtype and torch.equal(prepared,actual), 'GATE_PREPARE')
    expected,info=quantize_scores(prepared,[Span('offline',0,len(order))],CONTRACTS[ROUTING_NAME])
    check(selector.dtype==expected.dtype and torch.equal(selector,expected), 'SELECTOR_INPUT')
    return dict(compare_selection(left,right),changed_score_rows=info['changed_rows'],
                selector_order_verified=True, consumer_proven=False)


def allgather_layout(identity, observation):
    """Compare one registered AllGather path against its measured ordered groups.

    Call after verifying the API/worker census. An agreement here cannot prove
    the path was selected at runtime, or establish destination slot order.
    """
    from fault_injection.b3.service_moe_sources import SOURCES
    group=identity['replica']
    profile=identity['profile']
    rank=identity['rank']
    tp,dp,ep=group['tp'], group['dp'], group['ep']
    check(profile==group['profile'] and replica_shape(profile,len(tp))
          and natural(rank) and group['rank']==rank and tp==identity['tp'] and ep==identity['ep']
          and len(ep)==len(tp)*2 and len(dp)==2 and rank in dp and rank in tp
          and set(tp)&set(dp)=={rank} and set(tp+dp)<=set(ep)
          and all(natural(i) for i in tp+dp+ep)
          and all(len(set(g))==len(g) for g in (tp,dp,ep))
          and group['engine']==dp.index(rank), 'LAYOUT_GROUP')
    registry=observation['registry']
    prefix='vllm_ascend.ops.fused_moe.'
    sources=SOURCES[profile]
    check(isinstance(registry['registered'],dict) and 'ALLGATHER' in registry['registered'],
          'UNPROVEN_REGISTRY')
    path=registry['registered']['ALLGATHER']
    implementation=path['prepare']
    check(implementation and implementation['module']==prefix+'prepare_finalize'
          and implementation['name']=='PrepareAndFinalizeWithAllGather', 'UNPROVEN_PREPARE')
    # Historical registrations omitted the match flag. Compare the measured
    # values ourselves and retain any warning without inferring dispatch.
    pending=[prefix+module for module,record,field in (
            ('moe_comm_method',registry,'source'), ('prepare_finalize',implementation,'sha256'))
            if record.get(field)!=sources[prefix+module] or
            record.get('source_matches_registration',True) is not True]
    expected=dict(tp_size=1,tp_rank=0,dp_size=len(dp),dp_rank=dp.index(rank),
                  ep_size=len(ep),ep_rank=ep.index(rank),pcp_size=1,pcp_rank=0)
    for layout in (observation['expert_layout'],path['communication_layout'],path['prepare_layout']):
        check(isinstance(layout,dict) and all(natural(layout.get(k)) and layout[k]==v
                                               for k,v in expected.items()), 'EXPERT_OWNER_LAYOUT')
        check(type(layout.get('is_sequence_parallel')) is bool and natural(layout.get('sp_size'))
              and layout['sp_size']==(len(tp) if layout['is_sequence_parallel'] else 1)
              and (len(tp)>1 or not layout['is_sequence_parallel'])
              and type(layout.get('all2all_backend')) is str and layout['all2all_backend'],
              'UNPROVEN_SP')
    layout=observation['expert_layout']
    check(layout==path['communication_layout']==path['prepare_layout']
          and observation['flags']['mlp_sp'] is layout['is_sequence_parallel'], 'PREPARE_LAYOUT_DRIFT')
    return dict(sequence_parallel=layout['is_sequence_parallel'],ep_index=layout['ep_rank'],
                upstream_unverified=pending,
                same_config=path['same_expert_config'],dispatch_proven=False,consumption_proven=False)


def tp_routes(run, tp, reports):
    """Audit independent TP sequences. Ranks within a TP group must agree."""
    check(len(tp)==2 and all(len(group)>1 for group in tp), 'TP_SUM_REQUIRES_MULTIPLE_MEMBERS')
    members=checked_tp(run, tp)
    check(len(reports)==len(members) and {r['rank'] for r in reports}==set(members), 'TP_RECEIPTS')
    summaries=[]
    for e,group in enumerate(tp):
        observed=None
        for r in reports:
            if r['rank'] not in group:
                continue
            check(natural(r['rank']) and natural(r['engine']) and r['engine']==e
                  and r['run']==run and r['ok'] is True, 'TP_OWNERSHIP')
            current=[]
            for call in r['calls']:
                check(type(call['dummy']) is bool and natural(call['sequence']) and
                      (not current or call['sequence']>current[-1]['sequence']), 'TP_SEQUENCE')
                events=call['events']
                shape=tuple(call['input_shape'])
                route=classify(events, group, shape, call['alias'])
                if len(events)==1 and events[0]['op']=='REDUCE_SCATTER':
                    route='REDUCE_SCATTER'
                current.append(dict(route=route,shape=shape,sequence=call['sequence'],
                                    dummy=call['dummy'],site=call['site']))
            check(observed in (None,current), 'TP_DISAGREEMENT')
            observed=current
        summaries.append(dict(engine=e, calls=observed, group=group,
                              business_bf16_arguments=sum(c['route']=='BF16_SUM_ARGUMENT' and
                                                         not c['dummy'] for c in observed)))
    return dict(groups=summaries, native_proven=False, qualification_granted=False)

def mc2_source_rows(domain, *, model, runner, prepared, global_bs, runner_padding,
                    dispatch_mask, combine_mask):
    """Check a source shard, not remote destinations. None denotes non-business rows.

    Active transport lanes alone prove no business. The scheduler and prepare
    map must first identify each source row. Do not use this for fused MC2.
    """
    check(domain.dispatch=='MC2' and (model,runner) in (('q4','v2'),('v41','v1')),
          'MC2_STACK')
    check(natural(global_bs), 'GLOBAL_BS')
    def mask(x):
        return type(x) in (tuple,list) and len(x)==len(prepared) and all(type(i) is bool for i in x)
    if model=='q4' or runner_padding is not None:
        check(mask(runner_padding),'RUNNER_PADDING')
    if global_bs==0:
        check(mask(dispatch_mask) and mask(combine_mask) and
              tuple(dispatch_mask)==tuple(combine_mask),'MC2_MASK')
    else:
        check(dispatch_mask is None and combine_mask is None,'MC2_UNEXPECTED_MASK')
    rows=[]
    extra=[]
    for i,o in enumerate(prepared):
        if o is None:
            if global_bs==0 and dispatch_mask[i]:
                extra.append(i)
            continue
        check(o in domain.origins and o not in rows and
              (runner_padding is None or not runner_padding[i]),'MC2_UNPROVEN_SOURCE')
        check(global_bs>0 or dispatch_mask[i],'MC2_INACTIVE_BUSINESS')
        rows.append(o)
    return dict(origins=tuple(rows),masked_transport=global_bs==0,
                active_nonbusiness=tuple(extra),remote_contributions_known=False)
