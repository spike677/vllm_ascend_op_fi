"""Bound Q4 temporary W4 inputs on two DP columns and two TP rows.

The original dispatch supplies the inverse order. Only RoutedInput may
change a packet. Neither the gate nor the combine probabilities are targets.
"""
from functools import partial
import threading

from fault_injection.b3.environment import fingerprint
from fault_injection.b3.quant import same
from fault_injection.b3.service_expert_binding import EP_ALL
from fault_injection.b3.service_expert_ownership import require
from .service_ep_gather_return import capture
from .service_ep_gather_step import _hash
from .service_ep_route import GatherRoute, verify_selector
from .service_ep_route_call import GatherEdges, local_schedule
from .service_ep_scale import step_layout
from .service_ep_temporary import LayerSession


class PacketEdges(GatherRoute):
    """Keep the verified producer and return path, substitute the existing GMM reader."""
    permitted = EP_ALL

    def projected_packet(self, fused, out):
        self._check('w13' if fused else 'w2')
        self.projected(fused,out)
        self.record[self.phase]=dict(output=_hash(out[0]))
        self.phase='w2' if fused else 'projected'


class ColumnLayerSession(GatherEdges,LayerSession):
    """One per activation. Native dispatch, GMM and collectives run exactly once."""
    column_packets=True

    def __init__(self,runner,target,ops,spec,*,measure):
        super().__init__(runner,target,ops,spec,measure=measure)
        from fault_injection.b3.service_worker import RECIPES
        from fault_injection.b3.service_catalogue import CONTRACTS
        contract=CONTRACTS[target.scope.name]
        require(self.inv.columns and len(self.group['tp'])==2 and len(self.group['ep'])==4
                and not contract.persistent and spec==RECIPES[target.scope.name] and target.facts['dispatch']['column_return']=='dp_tp.1',
                'EP_STACK_TOPOLOGY')
        self.local_tokens=None

    def bind_layers(self):
        self.team=None
        self.shared_registered=False
        self.targets=tuple(self.bind_mlp(site,partial(self.visit,i))
                           for i,site in enumerate(self.sites))

    def source(self,frame):
        self.moe=self.targets[self.cursor]
        cap=self.inv.identity['capacity']
        require(self.moe.routed_experts is self.site.module and self.moe.moe_config.tp_group is self.team
                and self.pages is not None and self.pages.capacity==cap and self.route_observer is None,
                'EP_STACK_TARGET')
        facts,self.local_tokens=local_schedule(frame,self.runner,cap)
        return facts

    def gather(self,args,kw,out):
        value=args[0] if args else kw['input_']
        if value.ndim!=2 or value.shape[1]!=self.site.experts:
            return
        dim=args[1] if len(args)>1 else kw.get('dim',0)
        t=self.call
        require(dim==0 and 'gate' in t and 'route' not in t and len(value)>0,'EP_STACK_GATHER')
        step_layout(self.inv.identity,self.site,len(value),gathered=out)
        self.total+=len(out)
        # Synchronize the real gather before consuming both published frames.
        proof=_hash(out)
        frames,origins,spans=self.pages.consume(self.steps,t['frame'],len(value))
        route=PacketEdges(self.inv.identity,self.site,self.extra,frames=frames,tokens=self.local_tokens,
                          extent=len(value),layer=self.site.layer,step=self.steps,name=self.module.scope.name,
                          operation=self.epoch)
        require(route.origins==origins and self.local==route.local and route.spec.mode==self.spec.mode,
                'EP_STACK_PLACEMENT')
        route.record.update(producer=t['method'],path=self.site.path)
        t.update(frames=frames,route=route,padded=value,gathered=out,prepared=proof,frame_hash=route.schedule,
                 origins=origins,spans=spans)

    def selector(self,args,kw):
        t=self.call
        require(len(args)>=2 and 'router_logits' not in kw and _hash(t['gate'])==t['initial']
                and _hash(t['gathered'])==t['prepared'],'EP_STACK_GATE')
        require(t['route'].scores(gate=t['gate'],padded=t['padded'],column=self.dp,gathered=t['gathered'],
                                  selector=args[1],router=self.site.module.router) is args[1],
                'EP_STACK_GATE_CHANGED')

    def observe(self,fn,base,*args,**kw):
        if self.thread!=threading.get_ident() or self.first_failure:
            return base(*args,**kw)
        if getattr(fn,'func',None)==self.gmm:
            return self.consume(base,args,kw,fn.args[0])
        out=super().observe(fn,base,*args,**kw)
        if fn==self.dispatch and not self.first_failure:
            return self.call['input'].out
        return out

    def before(self,fn,args,kw):
        t=self.call
        if fn==self.selector:
            self.selector(args,kw)
        elif fn==self.combine:
            require(not args,'EP_STACK_COMBINE_ARGS')
            t['route'].combine_input(self.site.comm.token_dispatcher,kw['hidden_states'],kw['combine_metadata'])
        elif fn==self.unpermute:
            require(not args and t['route'].probabilities(kw) is kw['probs'],'EP_STACK_MERGE_CHANGED')
        else:
            return self.before_return(fn,args,kw)
        return args,kw

    def after(self,fn,base,args,kw,out):
        t=self.call
        if fn==self.gate:
            self.gate(base,args,kw,out)
        elif fn==self.gather:
            self.gather(args,kw,out)
        elif fn==self.selector:
            weights,ids=out
            t['route'].selected(args[1],weights,ids)
        elif fn==self.dispatch:
            require(not args,'EP_STACK_DISPATCH_ARGS')
            token=kw['token_dispatch_input']
            route=t['route']
            route.dispatch_output(self.site.comm.token_dispatcher,token,out)
            t.update({key:route.call[key] for key in ('plan','md','weights')})
            self.prepare_packet(t,token,out)
        elif fn==self.combine:
            t['route'].combined(self.site.comm.token_dispatcher,kw,out)
        elif fn==self.unpermute:
            t['route'].unpermuted(kw,out)
        else:
            self.after_return(fn,args,kw,out)

    def projected(self,fused,out):
        self.call['route'].projected_packet(fused,out)

    def finish(self,out):
        from fault_injection.b3.service_expert_join import column_binding
        self.check_pair()
        t=self.call
        packet=t['input']
        route=t['route']
        require(packet.pending is packet.emission is packet.packet is None
                and [e['role'] for e in packet.events]==['w13','w2']
                and same(t['out'],out) and tuple(out.shape)==(route.local_rows,self.site.hidden),
                'EP_STACK_PAIR')
        tail=route.record['tp_tail']
        final=tail['next_read'] if 'shared_dp' in route.record else tail['consumer']
        require(capture(out)==final,'EP_STACK_OUTPUT')
        route.record.update(mlp=final['sha256'],local_join=t['method_add'],
                            reads_sha256=fingerprint(packet.events))
        edge=route.finish(t['final'],t['reader'])
        # Keep one signed copy of the large inverse and score arrays.
        row={k:edge[k] for k in ('step','extent','part','parts','ids','sizes','expanded',
                                 'bad_scores','bad_prob','bad_input','bad_output')}
        row.update(frame=t['frame'],returned=route.local_rows,order=fingerprint(route.plan.local_order),
                   column_binding=column_binding(self.inv.identity),
                   calls=['w13','w2','combine','reduce_scatter'],
                   edges={k:v for k,v in edge.items() if k not in row})
        self.records.append(row)
        self.packet_details(t,packet)
        self.completed+=1
        self.local_tokens=None

def review_step(owners,placement,sites,*,path,layer,step,epoch,name,k):
    """Rebuild the signed column proof from the same step as the GMM events."""
    from fault_injection.b3.service_catalogue import CONTRACTS
    from fault_injection.b3.service_expert_exchange import _digest
    from .service_ep_gather_return import check_returns
    from .service_ep_gather_step import check_column_steps
    edges=[]
    keys=('step','extent','part','parts','ids','sizes','expanded',
          'bad_scores','bad_prob','bad_input','bad_output')
    for rank,row in zip(owners.members,sites,strict=True):
        edge=dict(row['edges'])
        require(not set(keys).intersection(edge),'EP_STACK_DUPLICATE')
        edge.update({key:row[key] for key in keys})
        tail=edge['tp_tail']
        early='shared_dp' in edge
        end='next_read' if early else 'consumer'
        frame=row['frame']
        source=edge['source']
        expected=[] if frame['dummy'] else [v for v,c in zip(frame['requests'],frame['counts'],strict=True)
                                             for _ in range(c)]
        begin=0
        for key,size in zip(frame['requests'],frame['counts'],strict=True):
            if not frame['dummy']:
                first=source[begin]
                require(first is not None and all(p and p[:3]==[key,first[1],first[2]+i]
                        for i,p in enumerate(source[begin:begin+size])),'EP_STACK_POSITION')
            begin+=size
        require(len(source)==frame['total'] and
                ([p[0] for p in source if p is not None]==expected) and
                edge['reads_sha256']==fingerprint(row['reads']) and edge['schedule']==row['frame_hash']
                and edge['run']==owners.service and edge['name']==name and edge['operation']==epoch
                and edge['version']==CONTRACTS[name].version and edge['path']==path
                and edge['rank']==rank and tuple(edge['ep'])==placement.members==owners.ep
                and tuple(edge['local'])==placement.slots[owners.ep.index(rank)]
                and tuple(edge['tp'])==tuple(tail['members']) and edge['choices']==k,
                'EP_STACK_EDGE')
        require(edge['before_scores']==edge['selector_input'] and edge['before_weights']==edge['merge_weights']
                and edge['producer'] in ('_apply_router_linear','_compute_router_logits')
                and edge['local_join'] in ('add','foreach')
                and tail['mode']==('routed_first_' if early else '')+edge['local_join']
                and _digest(edge['mlp']) and edge['mlp']==tail[end]['sha256']
                and edge['final']==edge['local_reader']==edge['dp_crop']['sha256']
                and all(_digest(edge[key]['output']) for key in ('w13','w2'))
                and _digest(edge['unpermuted']), 'EP_STACK_NEXT_READER')
        edges.append(edge)
    checked,_=check_column_steps(owners.tp,tuple(zip(owners.members,owners.boots,strict=True)),edges,layer,step)
    origins=tuple(None if x is None else tuple(x[:2]) for x in checked[0]['prepared'])
    active=tuple(i for i,pos in enumerate(origins) if pos is not None)
    by_dp=[sum(pos is not None and pos[0]==e for pos in origins) for e in range(2)]
    for edge,site in zip(edges,sites,strict=True):
        rank=edge['rank']
        team=next(team for team in owners.tp if rank in team)
        require(tuple(edge['tp'])==team and edge['valid_rows']==len(active)
                and edge['active']==fingerprint(origins) and edge['valid_by_engine']==by_dp
                and edge['valid_local_pairs']==site['reads'][0]['valid']==site['reads'][1]['valid']
                and _digest(edge['merge_weights']), 'EP_STACK_LOCAL')
        verify_selector(edge,origins,active,set(active),k,edge['local'])
    for key in ('before_scores','logical','logical_sets','selected_weights'):
        require(_digest(edges[0][key]) and all(e[key]==edges[0][key] for e in edges),'EP_STACK_SELECTOR')
    proof=check_returns(owners.tp,edges)
    require(proof['tp_reduction_observed'] and proof['shared_join_observed'],'EP_STACK_TAIL')
    return dict(proof,step=step,observations=fingerprint([e['observation'] for e in edges]))


def stack_packets(reports,placement,group,*,owners,name,paths,k,epoch,mode,columns):
    """Join the native dispatch and the temporary operands before counting a hit."""
    from fault_injection.b3.service_catalogue import CONTRACTS
    from fault_injection.b3.service_expert_layers import layer_packets
    require(name in EP_ALL and CONTRACTS[name].mode==mode and len(group)==4
            and owners.members==tuple(group)==columns.members and owners.ep==columns.ep
            and len(owners.tp)==2 and all(len(t)==2 for t in owners.tp),'EP_STACK_GROUP')
    positions={}
    def review(layer,path,visits):
        for step,rows in enumerate(zip(*visits,strict=True),1):
            axis=fingerprint([[token[:3] if token is not None else None for token in row['edges']['source']]
                              for row in rows])
            require(positions.setdefault(step,axis)==axis,'EP_STACK_LAYER_DRIFT')
        return [review_step(owners,placement,rows,path=path,layer=layer,step=i,epoch=epoch,name=name,k=k)
                for i,rows in enumerate(zip(*visits,strict=True),1)]
    return layer_packets(reports,placement,group,k=k,epoch=epoch,mode=mode,
                         paths=paths,columns=columns,review_edges=review)
