"""Read-only AllGather edge bindings for the reviewed W4 owner transaction.

The gate, DP column and TP epilogue are also used by the two route
operations. This session never substitutes a selector or merge operand.
The caller owns admission, write coordination and restart isolation.
"""
from functools import partial

from fault_injection.b3.quant import same
from fault_injection.b3.service_expert_ownership import require
from .service_ep_gather_step import ColumnReaders, _hash
from .service_ep_gather_return import capture
from .service_ep_scale import PhysicalSession, step_layout
from .service_ep_route_call import GatherEdges, local_schedule


class ColumnSession(GatherEdges,PhysicalSession):
    """Observe already applied owner fields. Receipts require a four-member join."""

    def __init__(self,columns):
        require(isinstance(columns,ColumnReaders) and columns.decision is not None
                and not columns.last and columns.active is None and columns.session is None,
                'EP_COLUMN_SESSION')
        owner=columns.owner
        inv=columns.inventory
        require(owner.phase=='applied' and owner.ballot==columns.decision
                and owner.group==columns.group and owner._review.restart_key is not None,
                'EP_COLUMN_GENERATION')
        self.columns=columns
        self.decision=columns.decision
        self.inv=inv
        self.sites=tuple(columns.sites.values())
        self.group=owner.identity['replica']
        self.site=self.sites[0]
        self.dp=columns.column
        spec=owner.by_layer[self.site.layer].spec
        require(all(s.fused and s.comm is self.site.comm and
                    s.module.moe_config.dp_group is self.dp and
                    owner.by_layer[s.layer].spec==spec for s in self.sites),
                'EP_COLUMN_SHARED_DISPATCHER')
        self._init_schedule(owner.runner,None,inv.ops,spec,False)
        self.persistent=owner
        self._installed_hooks=self.call=self.local_tokens=None
        self.active=False
        self.failures=self.total=self.cursor=0
        self.records=[]
        self.tracks=[[] for _ in self.sites]
        self.totals=[0 for _ in self.sites]

    def check_scope(self):
        require(self.columns.session is self and self.persistent.ballot==self.decision
                and self.persistent.phase=='applied' and not self.columns.last,'EP_COLUMN_SETUP')
        super().check_scope()

    def bind_layers(self):
        self.team=None
        self.shared_registered=False
        self.targets=tuple(self.bind_mlp(site,partial(self.visit,i))
                           for i,site in enumerate(self.sites))

    def source(self,frame):
        self.moe=self.targets[self.cursor]
        require(self.moe.routed_experts is self.site.module
                and self.moe.moe_config.tp_group is self.team,'EP_COLUMN_TARGET')
        identity=self.persistent.identity
        capacity=identity['runtime']['capacity']
        require(capacity==identity['capacity'],'EP_COLUMN_CAPACITY')
        facts,self.local_tokens=local_schedule(frame,self.runner,capacity)
        return facts

    def begin(self):
        self.check_pair()
        self.call['route']=self.columns.begin(self.site.layer,step=self.steps,
            dispatch=self.extra,frame=self.local_tokens,axis=self.call['frame'])

    def gather(self,args,kw,out):
        value=args[0] if args else kw['input_']
        if value.ndim!=2 or value.shape[1]!=self.site.experts:
            return
        dim=args[1] if len(args)>1 else kw.get('dim',0)
        require(dim==0 and 'gathered' not in self.call and 'gate' in self.call
                and len(value)>0,'EP_COLUMN_GATHER')
        step_layout(self.inv.identity,self.site,len(value),gathered=out)
        self.total+=len(out)
        self.call.update(padded=value,gathered=out,prepared=_hash(out))
        self.call['frames'],_,_=self.account_pages.consume(self.steps,self.call['frame'],len(value))
        step_layout(self.inv.identity,self.site,len(value),frames=self.call['frames'])

    def selector(self,args,kw,out):
        t=self.call
        require(len(args)>=2 and 'router_logits' not in kw and
                _hash(t['gate'])==t['initial'] and _hash(t['gathered'])==t['prepared'],
                'EP_COLUMN_SCORE_DRIFT')
        weights,ids=out
        t['route'].selection(gate=t['gate'],padded=t['padded'],gathered=t['gathered'],
            column=self.dp,selector=args[1],weights=weights,ids=ids)

    def before(self,fn,args,kw):
        route=self.call['route']
        if getattr(fn,'func',None)==self.gmm:
            require(not args,'EP_COLUMN_POSITIONAL')
            route.before_projection(fn.args[0],kw)
        elif fn in (self.combine,self.unpermute,self.dispatch):
            require(not args,'EP_COLUMN_READER_ARGS')
        elif fn==self.selector:
            require(len(args)>=2 and same(args[1],self.call['gathered']),'EP_COLUMN_SELECTOR')
        else:
            return self.before_return(fn,args,kw)
        return args,kw

    def after(self,fn,base,args,kw,out):
        route=self.call['route']
        if fn==self.gate:
            self.gate(base,args,kw,out)
        elif fn==self.gather:
            self.gather(args,kw,out)
        elif fn==self.selector:
            self.selector(args,kw,out)
        elif fn==self.dispatch:
            route.dispatched(self.site.comm.token_dispatcher,kw['token_dispatch_input'],out)
        elif getattr(fn,'func',None)==self.gmm:
            route.projected_call(fn.args[0],kw,out)
        elif fn==self.unpermute:
            route.unpermuted(kw,out)
        elif fn==self.combine:
            route.combined(self.site.comm.token_dispatcher,kw,out)
        else:
            self.after_return(fn,args,kw,out)

    def finish(self,out):
        self.check_pair()
        t=self.call
        r=t['route']
        require(same(t['out'],out) and out.shape==(len(r.frame),self.site.hidden)
                and 'next_reader' in r.call,'EP_COLUMN_MLP')
        tail=r.record['tp_tail']
        endpoint=tail['next_read'] if 'shared_dp' in r.record else tail['consumer']
        require(capture(out)==endpoint,'EP_COLUMN_OUTPUT_DRIFT')
        r.record.update(gate_method=t['method'],merge_method=t['method_add'],mlp=endpoint['sha256'])
        t['plan']=r.call['plan']
        receipt=r.returned(column=self.dp,scatter_input=r.call['combined'],
                           received=r.call['receive'],crop=t['final'],reader=t['reader'])
        self.columns.complete(receipt)
        self.records.append(receipt)
        self.completed+=1
        self.local_tokens=None

    def report(self):
        require(self._installed_hooks and len(self.pins)==len(self._installed_hooks)
                and all(pin is installed and getattr(pin[0],pin[1]) is pin[2]
                        for pin,installed in zip(self.pins,self._installed_hooks,strict=True)),
                'EP_COLUMN_ROSTER')
        return super().report()


def reconcile_columns(group,applied,workers):
    """Join a bounded, post-call sample from the four ordered W4 owners.

    The physical ballot covers all declared layers. Compare *positions* across
    those layers, never activations or router scores. A scheduled request has
    one origin, even if its TP copies or its remote EP destinations are many.
    """
    from fault_injection.b3.environment import fingerprint
    from fault_injection.b3.service_expert_exchange import _digest
    from fault_injection.b3.service_expert_ownership import natural
    from fault_injection.b3.service_expert_join import SAMPLE_ROWS, SAMPLE_STEPS

    placement=group.column_placement()
    proof=group.reconcile(applied,phase='applied')
    layers=[v[0] for v in group.bindings[0][-1]]
    require(group.restart_key is not None and len(workers)==len(group.bindings)
            and all(len(rows)==len(layers) for rows in workers),'EP_COLUMN_MEMBERS')
    steps=workers[0][0]['steps']
    streamed='stream' in workers[0][0]
    kept=len(workers[0][0]['records'])
    require(natural(steps) and steps>0 and kept<=min(steps,SAMPLE_STEPS)
            and (streamed or steps==kept),'EP_COLUMN_STEPS')
    for binding,rows in zip(group.bindings,workers,strict=True):
        for layer,row in zip(layers,rows,strict=True):
            require(natural(row['layer']) and layer==row['layer'] and natural(row['rank'])
                    and (row['rank'],row['boot'])==binding[:2]
                    and row['placement']==placement.identity and row['group']==proof['group']
                    and row['decision']==proof['ballot'] and row['pending_join'] is True
                    and row['open_step'] is False and row['first_failure'] is None
                    and natural(row['steps']) and natural(row['completed_steps'])
                    and row['steps']==row['completed_steps']==steps
                    and streamed==('stream' in row) and len(row['records'])==kept
                    and sum(2*v['extent'] for v in row['records'])<=SAMPLE_ROWS,
                    'EP_COLUMN_REPORT')
    samples=[]
    for i in range(kept):
        axis=None
        for j,layer in enumerate(layers):
            records=[rows[j]['records'][i] for rows in workers]
            current=[[None if token is None else token[:3] for token in r['source']] for r in records]
            require(axis is None or axis==current,'EP_COLUMN_SCHEDULE')
            axis=current
            for row in records:
                tail=row.get('tp_tail') or {}
                end='next_read' if 'shared_dp' in row else 'consumer'
                require(row['gate_method'] in ('_apply_router_linear','_compute_router_logits')
                        and row['merge_method'] in ('add','foreach')
                        and tail.get('mode')==('routed_first_' if 'shared_dp' in row else '')+row['merge_method']
                        and _digest(row['mlp']) and row['mlp']==tail[end]['sha256'],
                        'EP_COLUMN_MLP_READER')
            sample=group.reconcile_gather_calls(applied,records,layer=layer,step=i+1)
            require(sample['tp_reduction_observed'] and sample['shared_join_observed']
                    and sample['business_pairs']==sample['tokens']*group.routing[3],
                    'EP_COLUMN_RETURN')
            samples.append(sample)
    tokens=sum(sample['tokens'] for sample in samples if sample['layer']==layers[0])
    if streamed:
        from .service_ep_commit import column_summary
        cumulative,observations=column_summary(group,placement,applied,proof['ballot'],
                                                workers,layers,samples,steps)
        proof.update(retained_steps=kept,sample_complete=kept==steps,sampled_tokens=tokens,
                     owner_layers=cumulative)
        tokens=cumulative[0][0]['tokens']
        owners=[row for stats in cumulative for row in stats]
    else:
        # Historical reports contain a complete bounded trace and no stream.
        owners=[row for sample in samples for row in sample['owners']]
        observations=fingerprint(samples)
    totals={role:{k:sum(row['operands'][role][k] for row in owners)
                  for k in ('changed','unchanged','unresolved')} for role in ('w13','w2')}
    pairs=tokens*group.routing[3]*len(layers)
    require(all(sum(row.values())==pairs for row in totals.values()),'EP_COLUMN_PAIRS')
    return dict(proof,steps=steps,layers=layers,placement=placement.identity,branch='AllGather',
                tokens=tokens,
                layer_pairs=pairs,remote_pairs=sum(x['remote'] for x in owners),
                remote_to_idle=sum(x['remote_idle'] for x in owners),
                operand_pairs=totals,observations=observations,
                by_layer_step=samples,final_contribution_proven=False,
                restart_required=True,traffic_released=False,qualification_granted=False)
