"""Non-SP DP-column AllGather operands at selector and unpermute boundaries.

An installed layer binding supplies the actual group, selector and dispatcher.
This adapter owns no hooks and grants no permission. The calling transaction
must validate the matching returns from the other columns before acceptance.
"""
from dataclasses import replace

import torch

from fault_injection.b3.environment import fingerprint
from fault_injection.b3.quant import same
from fault_injection.b3.service_catalogue import CONTRACTS, OVERFLOW_NAME, ROUTING_NAME
from fault_injection.b3.service_dispatch_ops import active_overflow, quantize_scores
from fault_injection.b3.service_projection_grouped import ScaleRead
from fault_injection.b3.service_expert_ownership import local_experts, natural, require
from fault_injection.b3.service_expert_replica import whole_expert
from fault_injection.b3.service_dispatch_ops import checked_dispatch
from fault_injection.b3.service_expert_ownership import join_gather
from fault_injection.b3.service_expert_exchange import _digest
from fault_injection.b3.quant_squeeze import Span
from .service_ep_frames import available
from .service_ep_gather_step import _hash, _row_hashes, check_column_steps
from .service_ep_scale import step_layout, GatherReads, bits, bad_rows
from .service_ep_gather_return import GatherReturn, capture, check_returns


def merge_operand(operand, masked, active):
    """Validate the actual BF16 cast without inventing bytes for dummy NaNs.

    Host casts can canonicalize NaN to 0xffff. A non-business row may
    carry another NaN payload, never a finite/nonfinite substitution.
    Preserve the actual incoming bytes in every such row through merge.
    """
    actual=operand.detach().cpu().contiguous().clone()
    require(actual.dtype==torch.bfloat16 and actual.shape==masked.shape and
            actual.ndim==2,'EP_ROUTE_PROB_LAYOUT')
    expected=masked.to(actual.dtype).contiguous()
    live=list(active)
    require(torch.isfinite(actual[live]).all().item() and torch.isfinite(masked[live]).all().item(),
            'EP_ROUTE_PROB_NONFINITE')
    mismatch=actual.view(torch.int16)!=expected.view(torch.int16)
    require(not mismatch[live].any().item(),'EP_ROUTE_PROB_ACTIVE')
    require(not (mismatch & ~(torch.isnan(actual)&torch.isnan(masked))).any().item(),
            'EP_ROUTE_PROB_PADDING')
    return actual,dict(reference=_hash(expected),nan_payload_rows=mismatch.any(1).nonzero().flatten().tolist(),
                       nan_payload_count=int(mismatch.sum().item()))


class GatherRoute(GatherReturn,GatherReads):
    """One semantic call. Never infer a business row from a finite payload."""

    permitted = (OVERFLOW_NAME, ROUTING_NAME)

    def __init__(self, identity, site, context, *, frames, tokens, extent, layer, step, name, operation):
        group=identity['replica']
        cfg=site.module.moe_config
        self.topology=whole_expert(group,cfg)
        require(group['profile']==identity['profile']=='q4' and len(group['tp']) in (1,2)
                and self.topology['sp'] is False and self.topology['sp_size']==1
                and identity['runtime']['capacity']==identity['capacity']
                and group['rank']==identity['rank'] and type(identity['boot']) is str and identity['boot']
                and site.fused is True and site.layer==layer and natural(step) and step>0 and natural(layer)
                and _digest(operation) and name in self.permitted,'EP_ROUTE_SCOPE')
        self.site,self.context,self.group=site,context,group
        self.binding=identity
        self.dp=self.column=cfg.dp_group
        self.tp=tuple(group['tp'])
        self.call={}
        self.router=site.module.router
        self.mapping=site.module.ascend_expert_map
        self.frames=frames
        self.schedule=fingerprint(frames)
        self.dispatcher=site.comm.token_dispatcher
        self.spec=CONTRACTS[name]
        self.phase='prepared'
        self.extent=extent
        from fault_injection.b3.service_expert_join import valid_rows
        limit=step_layout(identity,site,extent,frames=frames)
        self.origins,self.spans=available(frames,group['dp'],extent,capacity=identity['capacity'])
        self.local_rows=frames[group['engine']]['total']
        local=frames[group['engine']]
        # tokens is the independently observed V2 state-slot mapping with
        # request incarnation, choice and absolute position, including cached prefixes.
        self.frame=tuple(tokens)
        require(len(tokens)==self.local_rows,'EP_ROUTE_POSITIONS')
        if local['dummy']:
            require(all(x is None for x in tokens),'EP_ROUTE_DUMMY')
        else:
            at=0
            for request,size in zip(local['requests'],local['counts'],strict=True):
                key,choice,start=tokens[at]
                require(natural(choice) and natural(start) and key==request
                        and all(tokens[at+i]==(key,choice,start+i) for i in range(size)),'EP_ROUTE_POSITIONS')
                at+=size
            require(at==valid_rows(local) and all(x is None for x in tokens[at:]),'EP_ROUTE_PADDING')
        seen=set()
        for frame in frames:
            if not frame['dummy']:
                require(seen.isdisjoint(frame['requests']),'EP_ROUTE_DUPLICATE')
                seen.update(frame['requests'])
        self.active=tuple(i for i,src in enumerate(self.origins) if src is not None)
        self.local=local_experts(site.module.ascend_expert_map.detach().cpu().tolist(),
                                 site.experts,cfg.num_local_experts)
        begin=cfg.ep_rank*cfg.num_local_experts
        require(self.local==tuple(range(begin,begin+cfg.num_local_experts))
                and cfg.num_local_experts*cfg.ep_size==site.experts,
                'EP_ROUTE_OWNER')
        self.record=dict(name=name,operation=operation,extent=extent,branch="AllGather",sp=False,version=self.spec.version,rank=group['rank'],step=step,
            run=group['run'],boot=identity['boot'],layer=layer,column=list(group['dp']),tp=list(group['tp']),
            ep=list(group['ep']),schedule=fingerprint(frames),valid_rows=len(self.active),
            active=fingerprint(self.origins),valid_by_engine=[valid_rows(f) for f in frames],
            max_batched_tokens=limit,runner_extent=local.get('runner_extent'))
        self._check('prepared')

    def _check(self,phase=None):
        module=self.site.module
        cfg=module.moe_config
        require((self.phase==phase if phase is not None else self.phase!='finished')
                and self.context.moe_comm_type.name=='ALLGATHER'
                and self.binding['boot']==self.record['boot'] and self.site.layer==self.record['layer']
                and self.site.fused is True and self.binding['replica'] is self.group
                and module.router is self.router and module.ascend_expert_map is self.mapping
                and not getattr(module,'dynamic_eplb',False)
                and self.group['rank']==self.record['rank'] and self.group['run']==self.record['run']
                and list(self.group['tp'])==self.record['tp'] and list(self.group['ep'])==self.record['ep']
                and self.context.moe_comm_method is self.site.comm and not self.context.in_profile_run
                and self.site.comm.token_dispatcher is self.dispatcher
                and self.column is cfg.dp_group and list(self.column.ranks)==self.record['column']
                and whole_expert(self.group,cfg)==self.topology and cfg.pcp_size==1
                and not module.global_redundant_expert_num and not module.apply_router_weight_on_input
                and getattr(module,'log2phy',None) is None and not getattr(module,'mix_placement',False),
                'EP_ROUTE_BRANCH')

    def scores(self, *, gate, padded, column, gathered, selector, router):
        """Prove local gate -> zero padding -> DP part -> actual inner selector."""
        self._check('prepared')
        i=self.group['engine']
        n=self.extent
        width=self.site.experts
        pool=getattr(getattr(router,'_expert_pool_binding',None),'dspark_expert_pool',None)
        require(router is self.router and not (pool is not None and pool.active) and router.eplb_state is None
                and not getattr(router,'_use_gating_top_k_with_map',False)
                and not getattr(router,'hash',False) and getattr(router,'tid2eid',None) is None,
                'EP_ROUTE_SELECTOR')
        require(self.schedule==fingerprint(self.frames) and column is self.column and same(selector,gathered)
                and gate.dtype==padded.dtype==gathered.dtype==torch.float32
                and gate.shape==(self.local_rows,width) and padded.shape==(n,width)
                and gathered.shape==(2*n,width) and bits(gate,padded[:len(gate)])
                and not torch.count_nonzero(padded[len(gate):]).item()
                and bits(padded,gathered[i*n:(i+1)*n]),'EP_ROUTE_SCORE_SOURCE')
        valid=list(self.active)
        require(not valid or torch.isfinite(gathered[valid]).all().item(),'EP_ROUTE_NONFINITE')
        actual=selector
        if not valid:
            self.record.update(reason='NO_ACTIVE_ROUTES')
        elif self.spec.mode=='router_round':
            actual,stats=quantize_scores(selector,self.spans,self.spec)
            self.record.update(rounding=stats)
        hashes=_row_hashes(gathered)
        base=i*n
        self.record.update(source=[None if pos is None else [*pos,hashes[base+j]]
                                   for j,pos in enumerate(self.frame)],score_rows=hashes,
                           bad_scores=bad_rows(gathered.detach().cpu()))
        self.record.update(part=_hash(padded),parts=[_hash(v) for v in gathered.chunk(2)],
                           before_scores=_hash(selector[valid]),selector_input=_hash(actual[valid]))
        self.input=actual
        self.original=selector
        self.initial=_hash(selector)
        self.sent=_hash(actual)
        self.phase='scores'
        return actual

    def selected(self, operand, weights, logical):
        self._check('scores')
        valid=list(self.active)
        require(same(operand,self.input) and _hash(operand)==self.sent and _hash(self.original)==self.initial
                and logical.shape==weights.shape==(2*self.extent,self.site.k)
                and logical.dtype in (torch.int32,torch.int64) and weights.is_floating_point()
                and torch.isfinite(weights[valid]).all().item(),'EP_ROUTE_LOGICAL')
        self.logical=logical.detach().cpu().clone()
        self.weights=weights.detach().cpu().clone()
        selected=self.logical[valid].long()
        self.record.update(logical=_hash(selected),logical_sets=_hash(selected.sort(1).values),
                           selected_weights=_hash(self.weights[valid]))
        self.call.update(ids=self.logical,weights=self.weights)
        self.phase='selected'

    def dispatch_output(self, dispatcher, packet, result):
        self._check('selected')
        require(dispatcher is self.dispatcher and packet.routing.expert_map is self.mapping
                and local_experts(self.mapping.detach().cpu().tolist(),self.site.experts,len(self.local))==self.local,
                'EP_ROUTE_DISPATCH')
        super().dispatch((),dict(token_dispatch_input=packet),result)
        t=self.call
        # GatherReads has checked the original full allocation, inverse
        # permutation, count mode and the non-local probability mask.
        plan=t['plan']
        self.plan=replace(plan,valid=self.active)
        active=set(self.active)
        self.record.update(choices=self.site.k,ids=self.logical.tolist(),sizes=t['sizes'],
                           local=list(self.local),expanded=t['signed'].flatten().tolist(),
                           valid_local_pairs=sum(i in active for i,_ in plan.local_order))
        self.phase='w13'

    def projection_input(self, gate, kwargs):
        self._check('w13' if gate else 'w2')
        require(type(gate) is bool and 'reading' not in self.call,'EP_ROUTE_READER')
        role=self.phase
        t=self.call
        check=ScaleRead(t['rows'],self.spec,self.site.module,role,t['packet'],None,observe_only=True)
        _,q,s=check.arguments(kwargs,gate)
        self.record[role]=dict(codes=_hash(q),scales=_hash(s))
        t['reading']=(gate,kwargs)

    def projection_output(self, gate, kwargs, result):
        self._check('w13' if gate else 'w2')
        t=self.call
        require('reading' in t and t['reading'][0] is gate and t['reading'][1] is kwargs,
                'EP_ROUTE_READER')
        del t['reading']
        t['rows'].check(kwargs['group_list'])
        self.projected(gate,result)
        self.record[self.phase]['output']=_hash(result[0])
        self.phase='w2' if gate else 'projected'

    def combine_input(self, dispatcher, hidden, metadata):
        self._check('projected')
        t=self.call
        require(dispatcher is self.dispatcher and metadata is t['md'] and same(t['projected'],hidden)
                and _hash(hidden)==self.record['w2']['output'],'EP_ROUTE_PROJECTED')
        self.phase='combine'

    def probabilities(self, kwargs):
        """Replace only the physical reader argument. The dispatcher owns its original."""
        self._check('combine')
        t=self.call
        original=kwargs['probs']
        require(same(kwargs['permuted_tokens'],t['projected']) and
                _hash(kwargs['permuted_tokens'])==self.record['w2']['output'],'EP_ROUTE_UNPERMUTE_W2')
        require(torch.equal(kwargs['sorted_indices'].detach().cpu(),t['signed'].abs()),
                'EP_ROUTE_UNPERMUTE_INDEX')
        require(original.dtype==t['projected'].dtype and original.device==t['projected'].device
                and bits(t['md'].topk_weights.detach().cpu(),t['masked']),'EP_ROUTE_UNPERMUTE_SOURCE')
        before,self.record['weight_cast']=merge_operand(original,t['masked'],self.active)
        operand=original
        if self.active and self.spec.mode=='expert_overflow':
            operand,stats=active_overflow(self.plan,original,self.spec)
            after=operand.detach().cpu()
            active=list(self.active)
            outside=sorted(set(range(len(before)))-set(active))
            require(bits(before[outside],after[outside]) and bits(original.detach().cpu(),before),
                    'EP_ROUTE_UNTOUCHED_ROWS')
            touched=(before[active]!=after[active]).nonzero().tolist()
            zeros=((before[active]==0)&t['local'][active]).nonzero().tolist()
            self.record.update(overflow=stats,omitted=[[active[i],j] for i,j in touched],
                               zero_owned=[[active[i],j] for i,j in zeros])
        t.update(before=original,actual=operand)
        self.record.update(bad_prob=bad_rows(original.detach().cpu()),before_weights=_hash(original),merge_weights=_hash(operand),
                           sorted_indices=_hash(kwargs['sorted_indices']))
        self.phase='operand'
        return operand

    def unpermuted(self, kwargs, result):
        self._check('operand')
        t=self.call
        require(same(kwargs['permuted_tokens'],t['projected']) and same(t['actual'],kwargs['probs'])
                and self.record['merge_weights']==_hash(kwargs['probs'])
                and self.record['before_weights']==_hash(t['before'])
                and self.record['sorted_indices']==_hash(kwargs['sorted_indices'])
                and _hash(kwargs['permuted_tokens'])==self.record['w2']['output']
                and result.shape==(len(self.origins),self.site.hidden)
                and torch.isfinite(result[list(self.active)]).all().item(),'EP_ROUTE_CONSUMER')
        t.update(back=result)
        self.record.update(unpermuted=_hash(result),bad_input=bad_rows(result.detach().cpu()))
        self.phase='returned'

    def combined(self,dispatcher,kwargs,result):
        self._check('returned')
        require(dispatcher is self.dispatcher and _hash(result)==self.record['unpermuted'],
                'EP_ROUTE_COMBINE')
        super().combine((),kwargs,result)
        self.phase='reduced_input'

    def finish(self,crop,reader):
        self._check('reduced_input')
        t=self.call
        require('receive' in t and (len(self.tp)==2 or 'tp' not in t) and same(crop,t['receive'][:self.local_rows]) and same(crop,reader)
                and (len(self.tp)==1 or 'next_reader' in t and same(reader,t['routed'])),
                'EP_ROUTE_RETURN')
        consumed=self.record.get('routed_pre_sum') or capture(reader)
        require(self.record['dp_crop']==consumed,'EP_ROUTE_DRIFT')
        self.record.update(local_crop_read=consumed,local_reader=consumed['sha256'],
                           final=self.record['dp_crop']['sha256'])
        self.record['bad_output']=(self.record['bad_before_sum'] if 'routed_pre_sum' in self.record
                                   else bad_rows(crop.detach().cpu()))
        self.record['returned']=[None if pos is None else [i,fingerprint(pos)]
                                 for i,pos in enumerate(self.frame)]
        self.record['observation']=fingerprint(self.record)
        self.phase='finished'
        self.call.clear()
        self.input=self.original=self.weights=self.logical=None
        return self.record


def _verify_omissions(plan,row,spec):
    """Recompute coordinates in destination order, including natural zero weights."""
    owned=set(plan.local_order)
    active=set(plan.valid)
    allowed={(i,j) for i,j in owned if i in active}
    zeros=row['zero_owned']
    require(len(zeros)==len({tuple(x) for x in zeros}) and
            all(tuple(x) in allowed and all(map(natural,x)) for x in zeros),'EP_ROUTE_ZERO')
    present=allowed-{tuple(x) for x in zeros}
    weights=torch.zeros(len(plan.logical),plan.width)
    if present:
        i,j=zip(*present)
        weights[list(i),list(j)]=1
    after,expected=active_overflow(plan,weights,spec)
    changed=torch.nonzero(weights!=after).tolist()
    require(fingerprint(expected)==fingerprint(row['overflow']) and
            fingerprint(changed)==fingerprint(row['omitted']) and
            bool(changed)==(row['before_weights']!=row['merge_weights']),'EP_ROUTE_OMISSIONS')
    return len(changed)


def verify_selector(row,origins,active,set_active,k,local):
    """Reconcile logical TopK, ordering and masked probabilities on one owner."""
    cast=row['weight_cast']
    payload=cast['nan_payload_rows']
    count=cast['nan_payload_count']
    require(_digest(cast['reference']) and natural(count) and
            payload==sorted(set(payload)) and len(payload)<=count<=len(payload)*k and
            all(natural(i) and i<len(origins) and i not in set_active and
                i in row['bad_prob'] for i in payload) and
            ((count==0)==(cast['reference']==row['before_weights'])),
            'EP_ROUTE_PROB_REFERENCE')
    ids=torch.tensor(row['ids'])
    require(ids.shape==(len(origins),k) and len(row['sizes'])==len(local)
            and _hash(ids[list(active)])==row['logical']
            and _hash(ids[list(active)].sort(1).values)==row['logical_sets'],'EP_ROUTE_TOPK')
    return ids


def review_routes(owners,placement,records,*,operation,layer,step,name,k):
    """Validate the whole step. No cross-rank RPC or provider re-execution."""
    members=owners.members
    require(_digest(operation) and name in (OVERFLOW_NAME,ROUTING_NAME) and natural(k) and k>0
            and natural(layer) and natural(step) and step>0
            and placement.members==owners.ep and len(set(owners.boots))==len(members)
            and set(owners.ep)==set(members),'EP_ROUTE_ROSTER')
    spec=CONTRACTS[name]
    engines={rank:e for e,team in enumerate(owners.tp) for rank in team}
    bindings=tuple(zip(members,owners.boots,strict=True))
    rows,excluded=check_column_steps(owners.tp,bindings,records,layer,step)
    origins=tuple(None if x is None else tuple(x[:2]) for x in rows[0]['prepared'])
    active=tuple(i for i,key in enumerate(origins) if key is not None)
    by_engine=[sum(x is not None and x[0]==e for x in origins) for e in range(2)]
    set_active=set(active)
    plans={}
    changed=0
    first=rows[0]
    for row in rows:
        rank=row['rank']
        team=owners.tp[engines[rank]]
        local=placement.slots[owners.ep.index(rank)]
        require(row['run']==owners.service and row['operation']==operation and row['name']==name
                and row['version']==spec.version and tuple(row['ep'])==owners.ep
                and tuple(row['tp'])==team and ('tp_tail' in row)==(len(team)>1)
                and tuple(row['local'])==local and row['choices']==k
                and row['valid_rows']==len(active) and row['active']==fingerprint(origins)
                and row['valid_by_engine']==by_engine,'EP_ROUTE_IDENTITY')
        keys=('before_scores','selector_input','logical','logical_sets','selected_weights')
        require(all(_digest(row[key]) and row[key]==first[key] for key in keys)
                and all(_digest(row[key]) for key in ('merge_weights','before_weights','unpermuted'))
                and all(_digest(row[role][key]) for role in ('w13','w2')
                        for key in ('codes','scales','output')),'EP_ROUTE_OPERANDS')
        ids=verify_selector(row,origins,active,set_active,k,local)
        plan=checked_dispatch(ids,ids,torch.tensor(row['expanded']),torch.tensor(row['sizes']),
                [Span('physical',0,len(origins))],experts=len(placement.physical_to_logical),
                local_start=local[0])
        plan=plans[rank]=replace(plan,valid=active)
        require(sum(i in set_active for i,_ in plan.local_order)==row['valid_local_pairs'],
                'EP_ROUTE_COUNTS')
        if not active:
            require(row['reason']=='NO_ACTIVE_ROUTES' and 'overflow' not in row and 'rounding' not in row
                    and row['before_weights']==row['merge_weights'],'EP_ROUTE_EMPTY')
        elif name==OVERFLOW_NAME:
            require('rounding' not in row and row['before_scores']==row['selector_input'],'EP_ROUTE_GATE')
            changed+=_verify_omissions(plan,row,spec)
        else:
            rr=row['rounding']
            require('overflow' not in row and row['before_weights']==row['merge_weights']
                    and rr==first['rounding'] and rr['valid_rows']==len(active)
                    and rr['levels']==spec.gain and natural(rr['changed'])
                    and rr['changed']==rr['changed_rows']<=len(active)
                    and bool(rr['changed'])==(row['before_scores']!=row['selector_input']),'EP_ROUTE_SCORES')
            # The selector was replicated. Count unique source rows once.
            changed=rr['changed']
    tail=check_returns(owners.tp,records)
    details=dict(name=name,version=spec.version,step=step,layer=layer,operation=operation,
                 valid_by_engine=by_engine,excluded_observations=excluded,changed=changed,
                 change_unit='probability' if name==OVERFLOW_NAME else 'score_row',
                 selection_change_proven=False,final_effect_proven=False,
                 observations=[row['observation'] for row in rows],**tail)
    if not active:
        return dict(details,total=0,reason='NO_ACTIVE_ROUTES')
    join=join_gather(placement,[(r,plans[r]) for r in owners.ep],origins=origins,engines=engines)
    require(join['total']==len(active)*k,'EP_ROUTE_TOTAL')
    return dict(details,**join)


def route_packets(reports,placement,group,*,k,epoch,mode,owners,name,layer=0,path=None):
    """Attribute changes after complete cross-engine evidence, never by rank totals."""
    require(tuple(group)==owners.members and tuple(owners.ep)==placement.members
            and len(group)==len(reports) and mode==CONTRACTS[name].mode and
            name in (OVERFLOW_NAME,ROUTING_NAME),'EP_ROUTE_GROUP')
    if any('stream' in r for r in reports):
        from fault_injection.b3.service_expert_join import stream_join
        return stream_join(reports,placement,group,k,lambda selected:route_packets(
                selected,placement,group,k=k,epoch=epoch,mode=mode,owners=owners,name=name,layer=layer,path=path),
                mode=mode,owners=owners)
    n=reports[0]['steps']
    require(natural(n) and all(r['pending_join'] is True and r['epoch']==epoch and
            r['placement']==placement.identity and not r['first_failure'] and
            r['open_step'] is False and n==r['steps']==r['completed_steps']==len(r['records'])
            for r in reports),'EP_ROUTE_PENDING')
    joins=[]
    for step,records in enumerate(zip(*(r['records'] for r in reports),strict=True),1):
        require(all(r['path']==records[0]['path'] and (
                    r['path']==path if path is not None else layer==0 and r['path'].endswith('.0.mlp.experts.routed_experts'))
                    and r['producer'] in ('_apply_router_linear','_compute_router_logits')
                    and r['local_join'] in ('shared_output_gate','add','foreach') and
                    _digest(r['mlp']) for r in records),'EP_ROUTE_READER')
        joins.append(review_routes(owners,placement,records,operation=epoch,layer=layer,step=step,name=name,k=k))
    results=[]
    for index,(rank,report) in enumerate(zip(group,reports,strict=True)):
        engine=index//len(owners.tp[0])
        def routes(item,origin=None):
            return sum(c for e,d,c in item.get('counts',[]) if d==rank and (origin is None or e==origin))
        active=[s['step'] for s in joins if routes(s)]
        changed=[]
        for r in report['records']:
            c=r.get('overflow',r.get('rounding',{})).get('changed',0)
            if c:
                changed.append(r['step'])
        # Different units: owned unpermute weights vs replicated selector
        # score rows. The per-step aggregate is already de-duplicated.
        hits=len(changed)
        results.append(dict(report,pending_join=False,readers=2*len(active),
            attempts=dict(attempts=n,hits=hits,consumed=hits,skips=n-hits,failed=0),
            active_pairs=sum(routes(item) for item in joins),
            from_peer=sum(routes(item,1-engine) for item in joins),
            remote_to_idle=sum(routes(item) for item in joins if not item['valid_by_engine'][engine]),
            active_steps=active,changed_steps=changed,domain_changes=[j['changed'] for j in joins],
            domain_sha256=fingerprint(joins),change_unit='probability' if name==OVERFLOW_NAME else 'score_row',
            selection_change_proven=False,final_effect_proven=False))
    return results

def route_changes(streams, mode):
    """Unique consumed values: probabilities have one owner, score rows are replicas."""
    values = [s['route_changes'] for s in streams]
    require(values and all(natural(v) for v in values), 'EP_ROUTE_COUNTER')
    if mode == 'expert_overflow':
        require(all(not s['selector_reads'] and v <= s['active_pairs']
                    for s,v in zip(streams,values,strict=True)), 'EP_ROUTE_UNIT')
        return sum(values)
    require(mode == 'router_round' and len(set(values)) == 1
            and len({(s['selector_reads'],s['hits']) for s in streams}) == 1
            and all(v <= s['tokens'] and s['hits'] <= s['selector_reads']
                    for s,v in zip(streams,values,strict=True)), 'EP_ROUTE_SELECTOR')
    return values[0]


def route_layers(reports,placement,group,*,k,epoch,mode,owners,name,paths):
    """Join each actual layer, retaining a single scheduler axis for all selection domains."""
    from collections import Counter
    from fault_injection.b3.service_expert_layers import layer_prefix,layer_reports
    from fault_injection.b3.service_expert_binding import FILTER
    require(tuple(group)==owners.members and len(group) in (2,4),'EP_ROUTE_GROUP')
    suffix=FILTER['module_glob']
    require(all(p.endswith('.'+suffix.replace('*.',str(i)+'.')) for i,p in enumerate(paths)),
            'EP_ROUTE_PATHS')
    decoded,common=layer_prefix(reports,group,epoch,paths,width=len(owners.members),paged=False,routes=True)
    summaries=[{} for _ in group]
    changes=[0]*common
    valid=[row['valid_rows'] for row in decoded[0][0][:common]]
    for layer,path in enumerate(paths):
        columns=[entries[layer][:common] for entries in decoded]
        selected=layer_reports(reports,layer,columns,common)
        joined=route_packets(selected,placement,group,k=k,epoch=epoch,mode=mode,
                             owners=owners,name=name,layer=layer,path=path)
        # The selector is replicated. Its per-domain changes are already
        # deduplicated by review_routes; never multiply by EP or TP width.
        for i,n in enumerate(joined[0]['domain_changes']):
            changes[i]+=n
        streams = [p.get('stream',{}) for p in joined]
        have_counts = any('route_changes' in s for s in streams)
        if have_counts:
            require(all('route_changes' in s for s in streams), 'EP_ROUTE_COUNTER')
            total = route_changes(streams,mode)
            seen = sum(joined[0]['domain_changes'])
            require(seen <= total and (common < reports[0]['steps'] or seen == total),
                    'EP_ROUTE_COUNTER')
        for dst,p in zip(summaries,joined,strict=True):
            dst[path]={key:p[key] for key in ('attempts','readers','active_pairs','from_peer',
                         'remote_to_idle','active_steps','changed_steps','domain_changes','domain_sha256',
                         'change_unit','selector_reads','dispatch_steps','orders_sha256') if key in p}
            if have_counts:
                dst[path]['consumed_changes'] = total
    result=[]
    for report,ledger in zip(reports,summaries,strict=True):
        counts=Counter()
        for item in ledger.values():
            counts.update(item['attempts'])
        totals={k:sum(item.get(k,0) for item in ledger.values()) for k in (
            'readers','active_pairs','from_peer','remote_to_idle','selector_reads','dispatch_steps')}
        steps={k:sorted({s for item in ledger.values() for s in item[k]})
               for k in ('active_steps','changed_steps')}
        result.append(dict(report,pending_join=False,by_path=ledger,attempts=dict(counts),
            retained_steps=len(report['records']),replayed_steps=common,sample_complete=common==report['steps'],
            valid_tokens=valid,domain_changes=changes,change_unit=ledger[paths[0]]['change_unit'],
            domain_sha256=fingerprint([(path,ledger[path]['domain_sha256']) for path in paths]),
            selection_change_proven=False,final_effect_proven=False,**steps,**totals))
    return result
