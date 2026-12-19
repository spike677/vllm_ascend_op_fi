"""V1 single-engine EP development binding for routed W4A8 input packets.

No persistent change, device RPC, new collective, or evaluation of a second
expert forward. Both TP ranks execute their original AllGather path.
"""
import threading

import torch

from fault_injection.b3.environment import fingerprint
from fault_injection.b3.quant import same
from fault_injection.b3.service_admission import deployment, location_identity
from fault_injection.b3.service_catalogue import CONTRACTS
from fault_injection.b3.service_expert_binding import FILTER, dimensions
from fault_injection.b3.service_moe import expert_domain, gather_for, owning_range
from fault_injection.b3.service_projection_dispatch import LinearSet
from fault_injection.b3.service_projection_events import require, storage
from fault_injection.b3.service_qsa_prebound import (
    Inventory as BaseInventory, ProducerBinding as BaseBinding, Target, producer_report,
)
from fault_injection.b3.service_routed_inputs import RoutedInput
from fault_injection.b3.service_shared_prebound import Session as SharedSession, current_pair
from fault_injection.b3.service_shared_reference import SharedReaders, physical_index
from fault_injection.b3.service_v41_prebound import BATCHED, NAMES, stream
from fault_injection.b3.service_v41_rows import BatchAxis, bind_decoder
from .service_ep_reference import Trace

METHOD='V1RoutedPacket'
ADAPTER='v1_w4a8_ep_inputs.1'
CALL_LIMIT=128
PAIR_LIMIT=24576
BATCH_SCHEMA='v1_routed_suffix.1'


def contract(name,*,batched=False):
    spec=CONTRACTS[name]
    require(name in (BATCHED if batched else NAMES) and not spec.persistent,'EP_TEMPORARY_ONLY')
    return dict(temporary=name,mode=spec.mode,version=spec.version,
                affected=['w13','w2'] if spec.mode in ('previous','transfer') else ['w13'],
                recovery='restore_borrowed_codes' if spec.mode=='previous' else 'release_private')


def reader_plan(dispatch):
    """Bound W4A8 methods: this adapter only accepts the fused W13 path.

    Actual calls and changed roles are checked independently in joined().
    This descriptor is never a substitute for the step's operand receipts.
    """
    from fault_injection.b3.service_reader_bindings import grouped_readers
    require(dispatch['adapter']==ADAPTER and dispatch['required']=='AllGather/count'
            and len(dispatch['paths'])==dispatch['layers']>0,'EP_READER_PLAN')
    return grouped_readers([True for _ in dispatch['paths']])


def verify_group(rows,members):
    require(tuple(members)==(0,1) and len(rows)==len(members),'EP_MEMBERS')
    d=rows[0]['dispatch']
    batched='batch_axis' in d
    if batched:
        require(d['batch_axis']==BATCH_SCHEMA and d['replay'] and d['replay']['window']>0,'EP_REPLAY_AXIS')
    spec=contract(d['temporary'],batched=batched)
    suffix='.'+FILTER['module_glob']
    stem=rows[0]['site'].removesuffix(suffix)
    n=d['experts']
    names=[stem+f'.{i}.mlp.experts.routed_experts' for i in range(d['layers'])]
    require(stem and d['adapter']==ADAPTER and all(d[k]==v for k,v in spec.items())
            and d['filter']==FILTER and d['paths']==names and names and d['partial_scope']
            and d['artifact']=='development_dummy' and d['required']=='AllGather/count'
            and 0<d['k']<=n and n%len(members)==0
            and all(len({r[key] for r in rows})==len(rows) for key in ('witness','ticket')),
            'EP_SELECTION')
    width=n//len(members)
    for pos,(row,rank) in enumerate(zip(rows,members,strict=True)):
        require(row['method']==METHOD and row['site']==stem+suffix and row['rank']==rank
                and row['tp']==row['ep']==list(members) and row['dispatch']==d
                and row['ownership']==dict(start=pos*width,stop=(pos+1)*width,order='contiguous'),
                'EP_SHARD')


class Inventory(BaseInventory):
    def __init__(self,runner,identity,cache,ops,*,names,links):
        cfg=identity['runtime']
        self.batched=names==BATCHED
        self.names=names
        require(names in (NAMES,BATCHED) and identity['profile']=='v41-tp2-ep2'
                and identity['ep']==identity['tp']==[0,1] and not identity['plugin']
                and not identity['measure'] and cfg==deployment(runner)
                and cfg['runner']=='v1' and cfg['capacity']==(8 if self.batched else 1) and cache.profile=='v41'
                and cache.load_format=='dummy' and cache.scope=='development_dummy'
                and links.cache is cache and links.rank==identity['rank'],'EP_LOCAL_PROFILE')
        self.runner,self.identity,self.cache,self.ops=runner,identity,cache,ops
        self.epoch=identity['boot']
        self.site=cache.prefix+'.'+FILTER['module_glob']
        self.replay_plan=bind_decoder(runner,cache.geometry)
        require(not self.batched or self.replay_plan,'EP_MISSING_REPLAY_PLAN')
        self.replay=getattr(runner,'decoder_replay',None)
        self.adapter=Session
        view=SharedReaders(self,None)
        view.resolve_layers()
        self.links=view.pairs,view.experts,view.controls
        proof=Trace(view)
        self.dispatchers=proof.resolve()
        self.sites=proof.sites
        self.extra=proof.extra
        plan=cache.view(runner,identity,self.epoch,**FILTER)
        size=len(self.sites)
        require(size==plan['selected']==plan['referenced'] and list(self.sites)==list(range(size))
                and {('experts',i) for i in self.sites}==
                {(r['role'],r['layer']) for r in plan['records']},'EP_PLAN')
        first=self.sites[0]
        self.geometry=(first.experts,first.k,first.hidden,first.local,first.start,first.stop)
        self.protected={storage(t) for pin in cache.pins.values() for _,t,_ in pin.pointers}
        physical=[]
        self.methods={}
        for i,s in self.sites.items():
            pin=cache.pins['experts',i]
            method=pin.methods[4]
            require(cache.aliases['experts',i]=={('experts',i)}
                    and (s.experts,s.k,s.hidden,s.local,s.start,s.stop)==self.geometry
                    and s.module.quant_method.quant_method is method
                    and type(method).__name__=='AscendW4A8DynamicFusedMoEMethod'
                    and not method.use_expert_weight_list and method.is_per_channel_weight
                    and method.supports_fused_activation(s.module.activation)
                    and type(s.comm.token_dispatcher).__name__=='TokenDispatcherWithAllGather',
                    'EP_W4_PATH')
            dimensions(pin,s.stop-s.start,s.hidden,s.local,ops.get_npu_format,
                       mapping=s.module.ascend_expert_map)
            self.methods[i]=(method.apply_gmm1_act_quant,method.apply_gmm2)
            physical.append((pin.path,(('experts',i,pin.split),)))
        owner=dict(start=first.start,stop=first.stop,order='contiguous')
        self.targets={}
        for name in names:
            scope=LinearSet(plan['manifest'],plan['selection'],plan['binding'],name,
                            tuple(physical),(),CONTRACTS[name].version,self.epoch)
            d=dict(adapter=ADAPTER,manifest=plan['manifest'],selection=plan['selection'],
                   paths=[p for p,_ in physical],layers=size,filter=FILTER,partial_scope=True,
                   experts=first.experts,k=first.k,hidden=first.hidden,width=first.local,
                   sources=proof.versions,required='AllGather/count',replay=self.replay_plan,
                   artifact=cache.scope,**contract(name,batched=self.batched))
            if self.batched:
                d['batch_axis']=BATCH_SCHEMA
            witness=location_identity(identity,self.site,METHOD,owner,dict(ticket=scope.ticket,dispatch=d))
            self.targets[name]=Target(self,scope,dict(site=self.site,role='projection',method=METHOD,
                dispatch=d,tp=identity['tp'],ep=identity['ep'],rank=identity['rank'],
                ownership=owner,ticket=scope.ticket,witness=witness))

    def current(self,scope):
        self.cache.check_generation(self.runner,self.identity,self.epoch)
        require(self.targets[scope.name].scope is scope and
                getattr(self.runner,'decoder_replay',None) is self.replay,'EP_SCOPE_CHANGED')
        if self.replay is not None:
            start,_,active=expert_domain(self.runner)
            require(active is self.replay and start==self.replay_plan['start']
                    and active.window==self.replay_plan['window'],'EP_REPLAY_CHANGED')
        pairs,experts,controls=self.links
        ep=self.identity['ep']
        for i,s in self.sites.items():
            pin=self.cache.pins['experts',i]
            pin.check_live(self.cache.model,self.cache.prefix)
            current_pair(self.cache,i,pairs[i],controls[i],experts[i],self.identity)
            method=pin.methods[4]
            layer=self.cache.model.get_submodule(self.cache.prefix+f'.{i}')
            d=s.comm.token_dispatcher
            require(s.module is layer.mlp.experts.routed_experts and s.comm is gather_for(s.module)
                    and self.dispatchers.get(id(d)) is d and d.top_k==s.k
                    and owning_range(layer.mlp,d,len(ep),ep.index(self.identity['rank']))==(s.start,s.stop)
                    and (method.apply_gmm1_act_quant,method.apply_gmm2)==self.methods[i],
                    'EP_METHOD_CHANGED')


class InputTrace(Trace):
    """Keep the original selection, mask, return-index and join checks."""
    def __init__(self, parent):
        super().__init__(parent)
        self.spec=parent.spec
        self.sites=parent.inv.sites
        self.extra=parent.inv.extra
        self.assignments=0

    def selection(self,i,args,kw,out):
        p=self.parent
        require(not self.extra.in_profile_run,'EP_PROFILE')
        mapping=physical_index(p.logical,i,p.inv.replay_plan,p.inv.replay,p.experts[i])
        super().selection(i,args,kw,out)
        self.assignments+=self.call['ids'].numel()
        require(self.assignments<=PAIR_LIMIT and len(p.proofs)+len(p.records)<CALL_LIMIT,'EP_BOUNDED_TRACE')
        self.call['mapping']=mapping

    def change(self,dispatcher,args,kw,out):
        self.observed_dispatch(dispatcher,args,kw,out)
        t=self.call
        domain=None
        if self.spec.mode=='shared_int8':
            # V1's one unsharded scheduler supplies a complete ordered input
            # on each TP member. The experts differ, the source domain does
            # not. Spans already exclude rows dropped by decoder replay.
            require(self.parent.batch_axis is not None,'EP_BATCH_REQUIRED')
            domain=(self.site.start,self.site.stop,[(0,i) for i in range(len(t['ids']))])
        t['input']=RoutedInput(self.spec,self.site,t,kw['token_dispatch_input'],
                               out,stream(),self.parent.inv.protected,domain=domain)
        p = self.parent
        if p.route_observer is not None:
            p.route_observer.observe(t['input'],kw['token_dispatch_input'],out,t,
                    [(0,i) for i in range(len(t['ids']))],p.dispatch.events['steps']+1,
                    p.logical,self.index,t['mapping'],p.inv.cache.pins['experts',self.index].path)
        return t['input'].out

    def intercept(self,fn,base,*args,**kw):
        p=self.parent
        if p.logical is None or self.failure or p.failure or p.thread!=threading.get_ident():
            return base(*args,**kw)
        if fn.func==self.gmm:
            t=self.call
            fused,=fn.args
            packet=t['input']
            # A native call must never be retried by an observer.
            try:
                out=packet.apply(base,args,kw,fused,stream)
            finally:
                if packet.pending is not None and packet.pending.unverified:
                    p.dispatch.uncertain=True
            self.check(self.projected,fused,out)
            return out
        result=base(*args,**kw)
        if fn.func==self.observed_dispatch:
            self.check(self.change,*fn.args,args,kw,result)
            if not self.failure:
                return self.call['input'].out
        else:
            self.check(fn,args,kw,result)
        return result

    def joined(self,args,shared):
        t=self.call
        p=self.parent
        path=p.inv.cache.pins['experts',self.index].path
        require(shared['logical']==p.logical and shared['physical']==self.index and
                shared['mapping']==t['mapping'] and shared['valid']==len(t['ids'])
                and same(args[1][0],t['return_value']) and not t['bad_prob'],'EP_JOIN_SOURCE')
        if p.batch_axis is not None:
            spans=t['spans']
            require([s.sequence for s in spans]==list(p.frame[0]['request_ids']),'EP_BATCH_IDS')
            if self.rows.mapped is None:
                require([s.stop-s.start for s in spans]==[p.frame[1][s.sequence] for s in spans],
                        'EP_BATCH_ORIGIN')
            else:
                require(spans==self.rows.mapped==p.rows.mapped,'EP_BATCH_REPLAY')
        op=t['input']
        require(op.pending is None and [e['role'] for e in op.events]==['w13','w2']
                and op.packet is None and op.emission is None,'EP_PAIR')
        super().join(args)
        fact=self.facts.pop()
        require(fact['direct_add_operand'] and fact['local_pairs']==len(op.batch.slots),
                'EP_LOCAL_PAIRS')
        if p.route_observer is not None:
            p.route_observer.received(op,p.dispatch.events['steps']+1,p.logical,self.index,t['mapping'],path)
        # Retain bounded assignment and inverse indices, no activations.
        # Each rank independently proves its signed inverse, not just a count sum.
        return dict(layer=p.logical,physical=self.index,dispatch=fact['dispatcher'],
                    mapping=t['mapping'],path=path,rows=fact['rows'],k=fact['k'],
                    assignment=fingerprint(fact['ids']),ids=fact['ids'],expanded=fact['expanded'],
                    counts=fact['sizes'],
                    local=fact['local_pairs'],order=fact['order'],allocation=op.rows.total,
                    adjacent=len(op.batch.previous),reads=op.events,
                    return_index=fingerprint(fact['expanded']),consumers=fact['readers']+['_foreach_add[1][0]'])


class Session(SharedSession):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.trace=InputTrace(self)
        self.route_observer=None
        self.proofs=[]
        self.batch_axis=BatchAxis() if getattr(self.inv,'batched',False) else None

    def attach(self):
        require(self.persistent is None and not self.pins and self.module.scope.name in self.inv.targets,
                'EP_ATTACH')
        try:
            self._bind(self.runner,'execute_model',self.execute)
            self.stage()
            self.trace.install(self.inv.dispatchers)
        except BaseException:
            self.detach()
            raise

    def check_lease(self,module):
        # Shared projections are observed to locate the real addition. The
        # actual target is a separate routed expert, never this operand.
        require(any(module is m for pair in self.pairs.values() for m in (pair.gate,pair.down)),
                'SHARED_OBSERVER_DRIFT')

    def join(self,base,*args,**kw):
        n=len(self.records)
        out=super().join(base,*args,**kw)
        if len(self.records)==n+1 and self.trace.failure is None:
            def commit():
                r=self.records[-1]
                r['route']=self.trace.joined(args,r)
            self.trace.check(commit)
        return out

    def execute(self,base,scheduler_output,*args,**kwargs):
        try:
            return super().execute(base,scheduler_output,*args,**kwargs)
        except Exception as exc:
            self.dispatch.abort(exc)
            raise
        finally:
            self.trace.rows.clear()
            self.trace.call=None
            self.trace.facts.clear()

    def commit_step(self):
        if self.trace.failure:
            self.failure=self.trace.failure
            return
        require(self.pending is None and self.logical is None and self.trace.call is None
                and [r['logical'] for r in self.records]==list(self.pairs),'SHARED_EP_STEP')
        d=self.dispatch
        require(len(self.proofs)+len(self.records)<=CALL_LIMIT,'SHARED_EP_EVIDENCE_LIMIT')
        for record in self.records:
            proof=record['route']
            key=proof['path']
            proof['step']=d.events['steps']
            self.proofs.append(proof)
            for event in proof['reads']:
                d.reads[key]+=1
                d.rows[key]+=proof['allocation']
                d.valid[key]+=proof['local']
                d.changed[key]+=event['changed']
                d.events.update(readers=1,changed_reads=int(event['changed']>0),
                                local_pairs_read=proof['local'],restored=event.get('restored',0))
            d.events.update(joins=1,gate_activations=1)
        if self.batch_axis is not None:
            require(self.rows.mapped==self.trace.rows.mapped,'EP_SHARED_REPLAY_AXIS')
            reads=[[r['route'][key] for key in ('layer','physical','rows','assignment')]
                   for r in self.records]
            self.batch_axis.capture(self.frame,self.trace.rows.mapped,reads)
        d.events['steps']+=1

    def detach(self):
        require(not self.dispatch.uncertain and self.trace.call is None,'EP_UNRESOLVED_READ')
        super().detach()

    def report(self):
        d=self.dispatch
        data=d.report()
        if self.route_observer is not None:
            data['numeric_sample']=self.route_observer.report()
        if self.batch_axis is not None:
            data['batch_axis']=self.batch_axis.evidence()
        reason=self.trace.failure or self.failure or d.failure
        data['events']['failed']=int(bool(reason))
        data.update(routes=self.proofs.copy(),axis=self.trace.rows.report(),first_failure=reason,
                    pins=len(self.pins),idle=not self.pins and self.thread is None and self.frame is None,
                    open_step=self.thread is not None or self.trace.call is not None)
        return producer_report(data,d.uncertain)


class ProducerBinding(BaseBinding):
    replica_field=None

    def __init__(self,runner,target,ops):
        super().__init__(runner,target,ops)
        self.adapter=Session

    def _weights(self,originals=None):
        # The only possible write-back is the short-lived INT8 buffer held
        # by ScaleRead. No writable weight pointer, snapshot or out-of-budget
        # physical copy. Record the distinction in both drained receipts.
        from fault_injection.b3.service_reload_evidence import bytes_of
        inv=self.target.inventory
        require(originals is None and self.target.scope.name in inv.names,'EP_NO_SNAPSHOT')
        inv.current(self.target.scope)
        packed,aux={},{}
        for i in inv.sites:
            pin=inv.cache.pins['experts',i]
            for key,t,layout in pin.pointers:
                if key in ('w13_weight','w2_weight'):
                    packed[pin.path+'.'+key]=layout
                else:
                    aux[pin.path+'.'+key]=bytes_of(t)
        n=len(inv.sites)
        require(len(packed)==2*n and len(aux)==7*n,'EP_FIELDS')
        return dict(sha256=fingerprint(aux),count=len(aux),bytes=sum(x['nbytes'] for x in aux.values()),
                    packed_layout=fingerprint(packed),packed_count=len(packed),packed_byte_check=False,
                    rank=inv.identity['rank'],ticket=self.target.scope.ticket,owner=self.target.facts['ownership'])


def prepared_shards(rows,discovery,members):
    if tuple(members)!=(0,1) or len(rows)!=len(members):
        return False
    for rank,row in zip(members,rows,strict=True):
        site=discovery[str(rank)]
        p=row.get('unmodified') or {}
        n=site['dispatch']['layers']
        if (site['dispatch']['adapter']!=ADAPTER or p.get('rank')!=rank
                or row.get('rank')!=rank or p.get('ticket')!=site['ticket']
                or p.get('owner')!=site['ownership'] or p.get('packed_byte_check') is not False
                or p.get('count')!=7*n or p.get('packed_count')!=2*n or p.get('bytes',0)<=0
                or any(not isinstance(p.get(k),str) or len(p[k])!=64 for k in ('sha256','packed_layout'))):
            return False
    return True
