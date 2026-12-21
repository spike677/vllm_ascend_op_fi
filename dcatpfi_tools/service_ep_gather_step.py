"""Bounded W4 AllGather observations for one unsharded dispatch.

The DP column gathers scores, not scheduler facts. Join the two actual source
schedules only after both engines return. This adapter makes no collective,
does not decide whether a write is allowed and never alters operator inputs.
"""
from hashlib import sha256

import torch

from fault_injection.b3.environment import fingerprint
from fault_injection.b3.quant import same
from fault_injection.b3.service_expert_ownership import local_experts, natural, require
from fault_injection.b3.service_expert_replica import whole_expert
from fault_injection.b3.service_expert_exchange import _digest, _source
from fault_injection.b3.readonly_v2_rows import request_rows
from fault_injection.b3.service_expert_scale_write import OwnerWrites
from .service_ep_gather_return import GatherReturn, capture, check_returns
from .service_ep_scale import GatherReads, SCORE_WORK_BYTES, bits, bad_rows, local_extent, step_layout


def _hash(x):
    t=x.detach().contiguous().view(torch.uint8).cpu()
    return fingerprint((str(x.dtype),tuple(x.shape),sha256(t.numpy().tobytes()).hexdigest()))


def _row_hashes(scores):
    return [_hash(row) for row in scores.detach().cpu()]


def from_v2(runner,batch,positions,requests,*,local):
    """Use observed state slots, not the order in which the API enqueued work."""
    return schedule(request_rows(runner,batch),positions,requests,dummy=False,local=local)


def schedule(rows,positions,requests,*,dummy,local):
    """Prepare V2 facts after state-slot validation, in batch order.

    requests maps each local runner id to (request-generation digest, choice).
    The runner's slot order can differ from scheduler dictionary iteration.
    A real dummy has a local tensor but no legitimate source positions.
    """
    # Guard the source list allocation only. The model-facing call verifies
    # the actual scheduler budget and DP score layout before any copy.
    require(type(dummy) is bool and natural(local) and 0<local and local*128<=SCORE_WORK_BYTES,
            'EP_SOURCE_LENGTH')
    if dummy:
        require(not requests and rows is None and positions is None,'EP_DUMMY_REQUEST')
        return [None]*local
    require(rows is not None and rows['status']=='OBSERVED' and rows['token_row_status']=='OBSERVED'
            and len(rows['request_ids'])==len(requests)
            and set(rows['request_ids'])==set(requests)==set(rows['token_row_ranges'])
            and type(positions) in (tuple,list) and len(positions)==local
            and all(map(natural,positions)),'EP_V2_SOURCE')
    result=[]
    for rid in rows['request_ids']:
        start,end=rows['token_row_ranges'][rid]
        key,choice=requests[rid]
        require(natural(start) and natural(end) and start==len(result)<end<=local
                and _digest(key)
                and natural(choice) and all(positions[t]==positions[start]+t-start
                    for t in range(start,end)),'EP_V2_REQUEST')
        result.extend((key,choice,pos) for pos in positions[start:end])
    require(len(result)==local==len(set(result)),'EP_V2_DUPLICATE')
    return result


class ColumnReaders:
    """Bind pinned W4 readers before preparation, then verify the actual step.

    No install, scheduler, or credential is issued here. A complete applied
    round is required to associate any read with an edit. Do not substitute
    the two-rank reader for the two independent DP columns.
    """
    layer_scope=True

    def __init__(self,owner,ops,*,inventory=None):
        from fault_injection.b3.service_expert_binding import Inventory
        require(isinstance(owner,OwnerWrites) and owner.phase=='ready' and owner.prepared is None
                and owner._review.restart_key is not None,'EP_COLUMN_PREPARE')
        group=owner._review
        group.check(owner.identity,owner.operation,owner.proposal)
        layout=group.column_placement()
        if inventory is None:
            inventory=Inventory(owner.runner,owner.identity,owner.cache,ops,
                                names=(),ep_reader=type(self),ep_layers=True)
        else:
            require(isinstance(inventory,Inventory) and inventory.identity is owner.identity
                    and inventory.runner is owner.runner and inventory.cache is owner.cache
                    and inventory.ops is ops and inventory.adapter is type(self),'EP_COLUMN_PIN')
            inventory.check_observer()
        require(inventory.columns and not inventory.targets and inventory.placement==layout,
                'EP_COLUMN_BINDING')
        self.owner=owner
        self.inventory=inventory
        self.group=group.digest
        self.decision=None
        self.session=None
        self.active=None
        self.last={}
        self.sites={s.layer:s for s in inventory.layers if s.layer in owner.by_layer}
        self.column=self.inventory.layers[0].module.moe_config.dp_group
        require(tuple(self.sites)==tuple(owner.by_layer)
                and all(s.module is owner.by_layer[i].pin.methods[0] and s.fused
                        and s.module.moe_config.dp_group is self.column and s.k==group.routing[3]
                        for i,s in self.sites.items()),'EP_COLUMN_SITE')

    def applied(self,receipts):
        owner=self.owner
        require(self.decision is None and owner.phase=='applied' and self.group==owner.group
                and owner._review.digest==self.group,'EP_COLUMN_PHASE')
        proof=owner.confirm(receipts)
        require(owner.ballot==proof['ballot'] and owner.ballot is not None,'EP_COLUMN_BALLOT')
        self.inventory.check_observer()
        self.decision=owner.ballot
        self.readbacks=fingerprint(receipts)

    def begin(self,layer,*,step,dispatch,frame,axis=None):
        owner=self.owner
        require(self.decision is not None and owner.phase=='applied' and owner.ballot==self.decision
                and self.group==owner.group and natural(layer) and layer in self.sites,
                'EP_COLUMN_PHASE')
        require(self.active is None and natural(step) and step>self.last.get(layer,0),
                'EP_COLUMN_SEQUENCE')
        site=self.sites[layer]
        pin=owner.cache.pins['experts',layer]
        require(pin is owner.by_layer[layer].pin and site.module.moe_config.dp_group is self.column
                and owner.boot==owner.identity['boot'] and owner.runner.model is owner.cache.model,
                'EP_COLUMN_DRIFT')
        pin.check_live(owner.cache.model,owner.cache.prefix)
        self.active=GatherStep(owner,site,step=step,dispatch=dispatch,frame=frame,axis=axis)
        return self.active

    def complete(self,observation):
        item=self.active
        require(item is not None and item.call.get('finished') is True
                and item.record is observation and observation['decision']==self.decision
                and observation['observation']==fingerprint({k:v for k,v in observation.items()
                                                            if k!='observation'}),'EP_COLUMN_PENDING')
        self.last[item.site.layer]=observation['step']
        self.active=None

    def attach(self):
        """Only after a successful all-owner ballot, still under external drain."""
        from .service_ep_column_call import ColumnSession
        require(self.decision is not None and self.session is None and not self.last
                and self.active is None,'EP_COLUMN_SESSION')
        try:
            session=ColumnSession(self)
            self.session=session
            session.attach()
            return session
        except BaseException:
            # The writer already changed memory. Do not retry another reader
            # or infer rollback from removal of a partial set of hooks.
            self.owner.phase='uncertain'
            raise

    def activate(self,receipts):
        """Under the current hold, confirm all readbacks and bind this owner's readers once."""
        from .service_ep_commit import attached_record
        self.applied(receipts)
        session=self.attach()
        try:
            report=session.report()
            require(report and all(row['steps']==0 for row in report),'EP_COLUMN_UNDRAINED')
            own,=(row for row in receipts if row['rank']==self.owner.rank)
            require(self.owner.readback==fingerprint(own) and fingerprint(receipts)==self.readbacks,
                    'EP_COMMIT_READBACK')
            return attached_record(own,self.readbacks)
        except BaseException:
            self.owner.phase='uncertain'
            raise

    def stop(self,ctx,operation):
        """The owner of actual hooks must detach them before terminal readback."""
        if self.session is not None:
            require(self.session.columns is self and self.active is None
                    and not self.session.first_failure,'EP_COLUMN_UNRESOLVED')
            return self.session.stop(ctx,operation)
        owner=self.owner
        group=owner._review
        group.check_stop(ctx,operation)
        require(self.active is None and owner.phase=='applied' and self.decision is not None
                and self.decision==owner.ballot and self.group==group.digest,'EP_STOP_BUSY')
        try:
            torch.npu.synchronize()
            self.inventory.check_observer()
            measured=owner.verify()
            torch.npu.synchronize()
            receipt=group.stop_record(measured,ctx=ctx,operation=operation)
            owner.phase='restart_pending'
            return receipt
        except BaseException:
            owner.phase='uncertain'
            raise


class GatherStep(GatherReturn,GatherReads):
    """Record actual arguments at the existing observer boundaries.

    Selected W13 uses the fused grouped gate. W2 is ordinary grouped matmul.
    TP partials are traced up to the first reader of the local cropped value.
    """
    def __init__(self,owner,site,*,step,dispatch,frame,axis=None):
        require(isinstance(owner,OwnerWrites) and owner.phase=='applied' and
                owner.ballot is not None and natural(step) and step>0 and
                site.layer in owner.by_layer and site.fused is True and
                owner.by_layer[site.layer].pin.methods[0] is site.module,'EP_LIVE_READER')
        review=owner._review
        group=owner.identity['replica']
        tp,ep,count,k,layouts=review.routing
        require(review.encoding=='W4A8_DYNAMIC' and group['profile']=='q4'
                and (site.layer,False,1) in layouts and site.experts==count and site.k==k
                and tuple(group['ep'])==ep and tuple(group['tp'])==tp[group['engine']]
                and len(ep)==2*len(group['tp']) and len(group['tp']) in (1,2)
                and len(tp)==2 and tuple(group['dp'])==tuple(col[group['tp'].index(owner.rank)]
                     for col in tp),'EP_GATHER_TOPOLOGY')
        cfg=site.module.moe_config
        topology=whole_expert(group,cfg)
        self.topology=topology
        self.tp=tuple(group['tp'])
        require(topology['sp'] is False and topology['sp_size']==1 and cfg.pcp_size==1
                and not site.module.global_redundant_expert_num and not site.module.apply_router_weight_on_input
                and getattr(site.module,'log2phy',None) is None and not getattr(site.module,'mix_placement',False)
                and tuple(cfg.dp_group.ranks)==tuple(group['dp']),'EP_GATHER_LAYOUT')
        slots=cfg.num_local_experts
        self.local=local_experts(site.module.ascend_expert_map.detach().cpu().tolist(),count,slots)
        start=ep.index(owner.rank)*slots
        require(len(ep)*slots==count and self.local==tuple(range(start,start+slots)),
                'EP_GATHER_OWNERSHIP')
        self.persistent=owner
        self.spec=owner.by_layer[site.layer].spec
        self.site=site
        self.dp=cfg.dp_group
        self.dispatcher=site.comm.token_dispatcher
        self.context=dispatch
        self.frame=tuple(frame)
        active=[x for x in self.frame if x is not None]
        from fault_injection.b3.service_expert_join import valid_rows
        limit=step_layout(owner.identity,site,len(self.frame))
        if axis is not None:
            require(axis['total']==len(self.frame) and valid_rows(axis)==len(active),'EP_GATHER_AXIS')
        proof=axis.get('runner_extent') if axis is not None else None
        _physical(self.frame,proof,limit,len(self.tp))
        require(len(self.frame)>0
                and all(type(x) is tuple and len(x)==3 and _digest(x[0])
                        and natural(x[1]) and natural(x[2]) for x in active)
                and len(set(active))==len(active),'EP_GATHER_FRAME')
        self.call={}
        self.record=dict(rank=owner.rank,boot=owner.boot,decision=owner.ballot,group=review.digest,
                         ep=list(ep),column=list(group['dp']),step=step,layer=site.layer,
                         sp=False,sp_size=1,branch='AllGather',encoding=review.encoding,
                         max_batched_tokens=limit,runner_extent=proof)
        self._check()

    def _check(self):
        ctx=self.context
        mod=self.site.module
        group=self.persistent.identity['replica']
        require(whole_expert(group,mod.moe_config)==self.topology
                and self.persistent.rank==self.record['rank']==group['rank']
                and self.persistent.by_layer[self.site.layer].pin.methods[0] is mod
                and tuple(group['ep'])==tuple(self.record['ep'])
                and mod.moe_config.pcp_size==1 and not mod.apply_router_weight_on_input
                and not mod.global_redundant_expert_num and getattr(mod,'log2phy',None) is None
                and not getattr(mod,'mix_placement',False),'EP_GATHER_PLACEMENT')
        require(ctx.moe_comm_method is self.site.comm and self.site.comm.token_dispatcher is self.dispatcher
                and ctx.moe_comm_type.name=='ALLGATHER' and not ctx.in_profile_run
                and self.dp is self.site.module.moe_config.dp_group
                and list(self.dp.ranks)==self.record['column']
                and self.persistent.phase=='applied' and self.persistent.ballot==self.record['decision']
                and self.persistent.boot==self.record['boot'],'EP_GATHER_BRANCH')

    def selection(self,*,gate,padded,gathered,column,selector,weights,ids):
        """Check the DP group and the actual score edges, including local padding."""
        self._check()
        n=len(self.frame)
        width=self.site.experts
        total=len(gathered)
        extent=len(padded)
        limit=step_layout(self.persistent.identity,self.site,extent,gathered=gathered)
        require(limit==self.record['max_batched_tokens'] and not self.call and column is self.dp
                and 0<n<=extent and gate.shape==(n,width) and padded.shape==(extent,width)
                and gathered.shape==(total,width) and same(gathered,selector)
                and gate.dtype==padded.dtype==gathered.dtype and gate.is_floating_point()
                and ids.shape==weights.shape==(total,self.site.k) and weights.is_floating_point()
                and ids.dtype in (torch.int32,torch.int64),'EP_GATHER_INPUT')
        local=padded.detach().cpu()
        parts=gathered.detach().cpu().chunk(2)
        index=self.record['column'].index(self.record['rank'])
        require(bits(parts[index],local) and bits(local[:n],gate.detach().cpu())
                and not torch.count_nonzero(local[n:]).item(),'EP_GATHER_PAD')
        source=[None if pos is None else [*pos,_hash(local[i])] for i,pos in enumerate(self.frame)]
        self.record.update(source=source,extent=extent,part=_hash(local),parts=[_hash(x) for x in parts],
                           score_rows=_row_hashes(gathered),bad_scores=bad_rows(gathered.detach().cpu()))
        self.call.update(ids=ids.detach().cpu().clone(),weights=weights.detach().cpu().clone())

    def dispatched(self,dispatcher,token,result):
        self._check()
        require(dispatcher is self.dispatcher and 'ids' in self.call,'EP_GATHER_DISPATCH')
        super().dispatch((),dict(token_dispatch_input=token),result)
        self.record.update(ids=self.call['ids'].tolist(),physical=token.topk_ids.detach().cpu().tolist(),
                           counts=self.call['sizes'],expanded=self.call['signed'].reshape(-1).tolist(),
                           dispatch_output=_hash(result.hidden_states))

    def before_projection(self,gate,kwargs):
        # Some operators reuse the input storage. Observe it before invocation.
        self._check()
        t=self.call
        require(type(gate) is bool and 'reading' not in t and 'packet' in t
                and 'projected' not in t and gate==('first' not in t),'EP_GATHER_ORDER')
        value=kwargs['x'] if gate else kwargs['x'][0]
        require(same(value,t['packet'][0]),'EP_GATHER_PACKET')
        t['reading']=(gate,kwargs,_hash(value))

    def projected_call(self,gate,kwargs,out):
        self._check()
        t=self.call
        require('reading' in t and t['reading'][0] is gate and t['reading'][1] is kwargs,
                'EP_GATHER_READER')
        _,_,observed=t.pop('reading')
        # ScaleRead additionally proves the scale/bias/group and exact packet views.
        super().gmm(gate,(),kwargs,out)
        if gate:
            self.record.update(w13_input=observed,activation=_hash(out[0]))
        else:
            self.record.update(w2_input=observed,w2_output=_hash(out[0]))

    def unpermuted(self,kwargs,result):
        self._check()
        super().unpermute((),kwargs,result)
        self.record.update(unpermute=kwargs['sorted_indices'].detach().cpu().reshape(-1).tolist(),
                           bad_prob=self.call['bad_prob'])

    def combined(self,dispatcher,kwargs,result):
        self._check()
        require(dispatcher is self.dispatcher and 'combined' not in self.call,'EP_GATHER_COMBINE')
        super().combine((),kwargs,result)
        self.record.update(combine_input=_hash(kwargs['hidden_states']),bad_input=bad_rows(result.detach().cpu()))

    def returned(self,*,column,scatter_input,received,crop,reader):
        self._check()
        t=self.call
        n=len(self.frame)
        require('finished' not in t and column is self.dp and 'receive' in t
                and same(scatter_input,t['send']) and same(t['receive'],received)
                and ('tp' not in t or 'next_reader' in t and same(t['routed'],reader))
                and received.dtype==scatter_input.dtype==torch.bfloat16
                and received.device==scatter_input.device
                and received.shape==(self.record['extent'],self.site.hidden)
                and same(crop,received[:n]) and same(crop,reader),'EP_GATHER_LOCAL_READER')
        # A routed-first all-reduce may already have overwritten the DP
        # receive view. Only its pre-collective observation is a DP reader.
        if 'shared_dp' in t:
            require('next_reader' in t and 'joined' in self.record['tp_tail'],'EP_ROUTED_INCOMPLETE')
            local=self.record['routed_pre_sum']
            self.record.update(bad_output=self.record['bad_before_sum'],
                               final=self.record['dp_crop']['sha256'],
                               local_reader=local['sha256'])
        else:
            local=capture(reader)
            self.record.update(bad_output=bad_rows(crop.detach().cpu()),final=_hash(crop),
                               local_reader=_hash(reader))
        self.record.update(local_crop_read=local,reads=t['physical_reads'],
                           returned=[None if pos is None else [i,fingerprint(pos)]
                                     for i,pos in enumerate(self.frame)])
        self.record['observation']=fingerprint(self.record)
        self.call.clear()
        self.call['finished']=True
        return self.record


def _checked_columns(group,records,layer,step):
    """Validate complete TP replicas, actual DP columns and one joint step."""
    tp,ep,count,k,layouts=group.routing
    require(group.encoding=='W4A8_DYNAMIC' and len(tp)==2 and len(tp[0]) in (1,2)
            and len(records)==len(ep) and len(tp[0])==len(tp[1])
            and (layer,False,1) in layouts,'EP_GATHER_GROUP')
    return check_column_steps(tp,group.bindings,records,layer,step)


def _physical(source,proof,limit,width):
    valid=sum(x is not None for x in source)
    n=len(source)
    local_extent(limit,width,valid,n)
    require(all((x is not None)==(i<valid) for i,x in enumerate(source)),'EP_GATHER_PREFIX')
    if proof is None:
        require(valid in (0,n),'EP_GATHER_PAD_PROOF')
    else:
        scheduled=proof.get('valid') if isinstance(proof,dict) else None
        require(natural(scheduled) and valid in (0,scheduled) and 0<scheduled<n and
                proof==dict(valid=scheduled,physical=n,padding=n-scheduled,tp_width=width,
                            mask='valid_prefix'),'EP_GATHER_PAD_PROOF')
        local_extent(limit,width,scheduled,n)


def check_column_steps(tp,bindings,records,layer,step):
    """Cross-check the same DP and TP edges for temporary and persistent readers."""
    require(len(tp)==2 and len(tp[0])==len(tp[1]) in (1,2)
            and len(records)==len(bindings)==len(set(tp[0]+tp[1]))==2*len(tp[0])
            and {b[0] for b in bindings}==set(tp[0]+tp[1]),'EP_GATHER_GROUP')
    columns={rank:[team[i] for team in tp] for team in tp for i,rank in enumerate(team)}
    by_rank={}
    for binding,r in zip(bindings,records,strict=True):
        rank,boot=binding[:2]
        require(r['observation']==fingerprint({x:v for x,v in r.items() if x!='observation'})
                and r['rank']==rank and rank not in by_rank and r['boot']==boot
                and r['column']==columns[rank] and all(map(natural,r['column']))
                and r['step']==step and r['layer']==layer
                and r['branch']=='AllGather' and r['sp'] is False,'EP_GATHER_RECEIPT')
        by_rank[rank]=r
    source=_source(tp,by_rank)
    extent=max(len(r['source']) for r in records)
    # Archived packets without a scheduler identity keep their original
    # gather ceiling. Current packets must agree on the effective budget.
    budgeted='max_batched_tokens' in records[0]
    limit=records[0].get('max_batched_tokens')
    require(all(('max_batched_tokens' in r)==budgeted and r.get('max_batched_tokens')==limit
                for r in records),'EP_GATHER_BUDGET_DRIFT')
    if not budgeted:
        require(not any(r.get('runner_extent') for r in records),'EP_GATHER_LEGACY')
        limit=4096//len(tp)
    local_extent(limit,len(tp[0]),0,extent)
    data=[]
    exclusions=[]
    for row in records:
        rank=row['rank']
        column=columns[rank]
        observed=row['score_rows']
        expected=[None if s is None else [i,fingerprint(s[:3])]
                  for i,s in enumerate(row['source'])]
        _physical(row['source'],row.get('runner_extent'),limit,len(tp[0]))
        require(0<len(expected)<=extent and
                fingerprint(row['returned'])==fingerprint(expected),'EP_GATHER_CROP')
        require(natural(row['extent']) and row['extent']==extent and len(observed)==2*extent
                and all(map(_digest,observed)) and _digest(row['part'])
                and row['parts']==[by_rank[i]['part'] for i in column],
                'EP_GATHER_TRANSFER')
        prepared=[]
        for engine,member in enumerate(column):
            inputs=by_rank[member]['source']
            for index in range(extent):
                key=(engine,index)
                actual=observed[engine*extent+index]
                if key not in source:
                    prepared.append(None)
                    continue
                require(index<len(inputs) and inputs[index][-1]==actual==source[key],
                        'EP_GATHER_GATE_MISMATCH')
                prepared.append([engine,index,actual])
        ignored={}
        for label in ('bad_scores','bad_prob','bad_input','bad_output'):
            bad=row[label]
            positions=row['source'] if label=='bad_output' else prepared
            require(len(set(bad))==len(bad) and all(natural(i) and i<len(positions)
                    and positions[i] is None for i in bad),'EP_GATHER_BUSINESS_'+label)
            ignored[label]=len(bad)
        data.append(dict(row,mask=[True]*len(prepared),prepared=prepared))
        exclusions.append(dict(rank=rank,**ignored))
    return data,exclusions


def review(group,applied,records,*,layer,step):
    """Reconstruct from *both* DP slices after the native calls have completed."""
    data,excluded=_checked_columns(group,records,layer,step)
    result=group.reconcile_step(applied,data,layer=layer,step=step)
    return dict(result,excluded_observations=excluded,
                final_contribution_proven=False,**check_returns(group.routing[0],records))
