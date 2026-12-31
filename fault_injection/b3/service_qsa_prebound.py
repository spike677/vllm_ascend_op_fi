"""Scoped QSA production on installed bindings, for a dedicated development run.

The inventory alone authorizes nothing. The isolated protocol is deliberately
limited to an explicit complete selection of the two QSA readers per layer.
Experts and merged QKV are not partial substitutes for those readers.
"""
from .service_catalogue import COMPUTE_MODES
from dataclasses import dataclass

import torch

from .environment import fingerprint
from .service_admission import deployment, location_identity, ownership, permit
from .service_catalogue import CONTRACTS, PROJECTION, SCALE_PREDECESSOR
from .service_profiles import PROFILES, Q4
from .service_projection_dispatch import BoundDispatch, adapter, selection
from .service_projection_events import ProductionStep, require
from .service_projection_readers import ReaderStep
from .service_projection_plan import producer_binding
from .service_qsa_input import check_call, readers_at, review_sources
from .service_qsa_production import QsaProduction
from .service_worker import Binding, RECIPES, trial_checks
from .target_filter import select

FILTER = {'module_glob':producer_binding('q4')['model']['module_glob']}
NAMES = tuple(k for k,spec in CONTRACTS.items()
              if spec.role==PROJECTION and spec.mode not in COMPUTE_MODES and adapter(spec)[0] is ProductionStep)
READERS = tuple(k for k,spec in CONTRACTS.items()
                if spec.role==PROJECTION and spec.mode not in COMPUTE_MODES and adapter(spec)[0] is ReaderStep)
PERSISTENT = tuple(k for k,spec in CONTRACTS.items() if spec.role==PROJECTION and spec.persistent)
METHOD = 'QsaProduction'


def fused_exclusions(cache, *, live=()):
    """Exclude only an intact, isolated fourth-slice pair, never unknown storage."""
    from .service_projection_plan import reviewed_groups
    require(cache.binding_groups==reviewed_groups(cache.profile),'QSA_BINDING_GROUPS')
    result=[]
    for (role,layer) in sorted(cache.logical):
        if role!='qkv':
            continue
        pair={('qkv',layer),('qsa_index',layer)}
        require(pair<=cache.pins.keys(),'QSA_MISSING_PAIR')
        main,side=(cache.pins[r,layer] for r in ('qkv','qsa_index'))
        if main.split is side.split is None:
            continue
        widths=main.split
        require(widths==side.split and type(widths) is tuple and len(widths)==2
                and all(type(n) is int and n>0 for n in widths)
                and main.path==side.path==cache.logical['qkv',layer]
                and main.methods[0] is side.methods[0]
                and all(cache.aliases[k]==pair for k in pair),'QSA_FUSED_CLOSURE')
        if layer not in live:
            for item in (main,side):
                item.check_live(cache.model,cache.prefix)
        result.append(dict(layer=layer,path=main.path,widths=list(widths)))
    return result


def _head_partition(q, kv, world, shard, reason):
    # A replicated head belongs to a contiguous group of TP ranks.
    require(world and q % world == 0 and type(kv) is int and kv > 0
            and (kv % world == 0 or world % kv == 0), reason)
    return q // world, max(1, kv // world), shard * kv // world


def joint_layers(runner,identity,cache,ops,evidence,pairs):
    """Bind a merged producer only with the original downstream joint preparation."""
    if not pairs:
        return ()
    from .service_qsa_input import _JOINT_OP, fused_at
    declaration, = (group['joint'] for group in cache.binding_groups if 'joint' in group)
    require(declaration['operator'] == _JOINT_OP and declaration['reader'] == 'joint_qkv_indexer.1',
            'QSA_JOINT_DECLARATION')
    reviewed=review_sources(evidence)
    if not reviewed:
        return ()
    result=[]
    tp,rank=identity['tp'],identity['rank']
    cfg=cache.geometry
    n=len(tp)
    q,kv,d=cfg['num_attention_heads'],cfg['num_key_value_heads'],cfg['head_dim']
    shard=tp.index(rank)
    h,k,start=_head_partition(q,kv,n,shard,'FUSED_QSA_SHARD')
    index=(cfg['indexer_n_heads']+cfg['indexer_kv_heads'])*cfg['indexer_head_dim']
    cols=[2*h*d,k*d,k*d]
    for pair in pairs:
        i,path=pair['layer'],pair['path']
        widths=tuple(pair['widths'])
        require(widths==(sum(cols),index),'FUSED_QSA_WIDTHS')
        main=cache.pins['qkv',i].methods[0]
        plan=fused_at(runner,main,path.rsplit('.',1)[0],reviewed,widths,tp,rank)
        if plan is None:
            continue
        owner=plan.owner
        require(plan.main is plan.index is owner.qkv_proj is main and plan.hot is True
                and owner.attn_output_gate is True and owner.num_heads==h and owner.num_kv_heads==k
                and owner.head_dim==d and owner.indexer.index_n_heads==cfg['indexer_n_heads']
                and owner.indexer.index_head_dim==cfg['indexer_head_dim']
                and main.tp_size==n and main.tp_rank==shard
                and list(main.output_partition_sizes)==[*cols,index],'FUSED_QSA_PARTITION')
        verify_layout(main,(cfg['hidden_size'],sum(widths)),ops.get_npu_format)
        if main.weight.device.type!='cpu' and not callable(getattr(ops,'npu_format_cast',None)):
            continue
        local=dict(layout='q_gate_k_v',q=[shard*h,(shard+1)*h],kv=[start,start+k],columns=cols)
        owners=dict(layer=i,main=local,index=dict(layout='replicated',columns=index))
        route=dict(layer=i,hot=True,share_eligible=False,qkv=path,index=path,fused=True)
        result.append((plan,owners,route))
    return tuple(result)


def paths(cache, *, omit=()):
    binding=cache.producer_binding
    require(binding==producer_binding(cache.profile),'QSA_ROLE_BINDING')
    names=select([(path,key) for key,path in cache.logical.items()],FILTER)
    expected={(role,i) for i,label in enumerate(cache.geometry['layer_types'])
              if label in ('full_attention','indexed_attention') for role in binding['model']['roles']}
    require(expected and {key for _,key in names}==expected and
            all(key in cache.pins and (cache.pins[key].split is None or key[1] in omit) for _,key in names),
            'QSA_SEPARATE_SCOPE')
    if not omit:
        return tuple(sorted(names))
    return tuple(sorted(((path,key) for path,key in names if key[1] not in omit),
                        key=lambda p:(p[1][1],p[0])))


def verify_layout(module,shape,get_format,*,profile=Q4):
    w,s=module.weight,module.weight_scale
    require(tuple(w.shape)==shape and tuple(s.shape)==(shape[1],)
            and w.dtype==torch.int8 and s.dtype==torch.bfloat16 and w.device==s.device
            and get_format(w)==profile.storage_format and getattr(module,'bias',None) is None
            and not getattr(module,'_fused_preprocess_managed',False),'LINEAR_FORMAT')
    for t in (w,s):
        require(t.is_contiguous() and not t.requires_grad and t.storage_offset()==0
                and t.untyped_storage().nbytes()==t.numel()*t.element_size(),'LINEAR_STORE')


def reviewed_layers(runner,identity,cache,get_format,evidence=None):
    """Resolve only release paths. No named_parameters walk, input or weight read."""
    runtime=identity['runtime']
    require(identity['profile']=='q4-tp2' and identity['ep'] is None and
            identity['tp']==[0,1] and not identity['plugin'] and not identity['measure']
            and runtime==deployment(runner) and runtime['runner']=='v2'
            and runner.batch_sharder is None and cache.profile=='q4','LOCAL_TP_SCOPE')
    return separate_layers(runner,identity,cache,get_format,evidence)


def separate_layers(runner,identity,cache,get_format,evidence=None,*,omit=()):
    """Called after the deployment-specific admission check."""
    refs=paths(cache,omit=omit)
    if not refs:
        return ()
    audited=review_sources({} if evidence is None else evidence)
    cfg=cache.geometry
    hidden=cfg['hidden_size']
    side_width=(cfg['indexer_n_heads']+cfg['indexer_kv_heads'])*cfg['indexer_head_dim']
    layers=[]
    for path,(role,layer) in refs:
        if role!='qkv':
            continue
        main=cache.pins[role,layer].methods[0]
        side=cache.pins['qsa_index',layer].methods[0]
        plan=readers_at(runner,main,path.rsplit('.',1)[0],audited)
        require(plan.index is side and plan.reusable and plan.owner.attn_output_gate
                and plan.owner.qkv_proj is main, 'LINEAR_READERS')
        owner=ownership(runner,main,Q4,identity['rank'],identity['tp'])
        cols=owner['columns']
        require(list(main.output_partition_sizes) in (cols,[sum(cols)])
                and side.output_size==side_width, 'PARTITION')
        verify_layout(main,(hidden,sum(cols)),get_format)
        verify_layout(side,(hidden,side_width),get_format)
        topology=cache.producer_binding['topology']
        require(owner['layout']==topology['qkv'],'QSA_SHARD')
        owners=dict(layer=layer,main=owner,index=dict(layout=topology['qsa_index'],columns=side_width))
        route=dict(layer=layer,hot=plan.hot,share_eligible=plan.reusable,
                   qkv=path,index=cache.pins['qsa_index',layer].path)
        layers.append((plan,owners,route))
    require(len(refs)==2*len(layers),'READER_COUNT')
    return tuple(layers)


@dataclass(frozen=True)
class Target:
    inventory: object
    scope: object
    facts: dict


def producer_methods(layers,framework):
    """Pin the actual two-operand call boundary once. No source scan or forward."""
    pinned=[]
    for plan,_,_ in layers:
        for module in (plan.main,plan.index):
            scheme=module.quant_method.quant_method
            for name in framework['entries']:
                method=getattr(scheme,name,None)
                check_call(method,name)
                pinned.append((scheme,name,method))
    return tuple(pinned)


class Inventory:
    """One generation, shared references and one owner ticket per contract."""
    method = METHOD
    qsa_entry = False
    bind_layers = staticmethod(reviewed_layers)

    snapshot_cohorts = (PERSISTENT,)
    receipt_layout = None
    extra_cohorts = (READERS+(SCALE_PREDECESSOR,),)

    def __init__(self,runner,identity,cache,ops,*,names=NAMES,weight_layers=None,combined=False):
        self.runner,self.identity,self.cache=runner,identity,cache
        self.epoch=identity['boot']
        evidence={}
        resident=names in self.snapshot_cohorts
        require(not combined or (not resident and names in (NAMES+READERS, NAMES+READERS+(SCALE_PREDECESSOR,))),'QSA_COMBINED_ONLY')
        has_edge=any(CONTRACTS[n].mode=='previous_scale' for n in names)
        self.exclusions=fused_exclusions(cache) if combined or has_edge else []
        omit=tuple(row['layer'] for row in self.exclusions)
        self.layers=self.bind_layers(runner,identity,cache,ops.get_npu_format,evidence,
                                     **(dict(omit=omit) if omit else {}))
        self.joint=joint_layers(runner,identity,cache,ops,evidence,self.exclusions) if combined else ()
        visible={o['layer'] for _,o,_ in self.joint}
        self.fusions=[p for p in self.exclusions if p['layer'] in visible]
        self.production_layers=tuple(sorted(self.layers+self.joint,key=lambda w:w[1]['layer'])) if visible else self.layers
        # Restart inventories also support a metadata-only comparison. The
        # restart writer has a separate device/reader fence. Snapshot sessions
        # must prove their ordinary QMM hooks before permit and before attach.
        self.entry_methods=None if resident else producer_methods(self.layers,cache.producer_binding['framework'])
        self.joint_methods=producer_methods(self.joint,cache.producer_binding['framework']) if self.joint else ()
        self.qsa_entry=True
        self.reader_review_pending=not self.layers or any(not plan.reusable or plan.main is plan.index
                                                         for plan,_,_ in self.layers)
        self.targets={}
        self.ops=ops
        self.site=cache.prefix+'.*.self_attn.*'
        require(resident or names in (NAMES,READERS,NAMES+READERS) or
                names in self.extra_cohorts,'COHORT')
        if weight_layers is not None:
            require(resident and any(CONTRACTS[n].mode=='weight' for n in names)
                    and type(weight_layers) is tuple and weight_layers
                    and all(type(i) is int and i>=0 for i in weight_layers)
                    and weight_layers==tuple(sorted(set(weight_layers))), 'QSA_WEIGHT_SELECTION')
        producer={}
        layouts={}
        for name in names:
            # Select complete physical pairs only. Resolve the full geometry once
            # so that omitted or aliased logical layers fail before admission.
            wanted=weight_layers if CONTRACTS[name].mode=='weight' else None
            merged=self.visible_pairs(name)
            layers=self.production_layers if merged else self.layers
            edge = CONTRACTS[name].mode=='previous_scale'
            if has_edge and not combined and self.exclusions and not edge:
                # This cohort has no audited partial selection for the other modes.
                continue
            if edge:
                require(not merged, 'PREDECESSOR_SCOPE')
                layers=tuple(v for v in layers if v[2]['share_eligible'])
                if not layers:
                    continue
                wanted=tuple(sorted(v[1]['layer'] for v in layers))
            if self.exclusions and not layers:
                continue
            if self.exclusions:
                wanted=tuple(sorted(x[1]['layer'] for x in layers))
            criteria=FILTER
            if wanted is not None:
                layers=tuple(rec for rec in layers if rec[1]['layer'] in wanted)
                if resident:
                    criteria=dict(FILTER,layers=','.join(map(str,wanted)))
            if name in NAMES and bool(merged) in producer:
                scope=producer[bool(merged)].for_producer(name)
            else:
                scope=selection(cache,runner,identity,self.epoch,name,layers=wanted,module_glob=FILTER['module_glob'])
                if name in NAMES:
                    producer[bool(merged)]=scope
            require(len(scope.separate)+len(merged)==len(layers) and CONTRACTS[name].persistent==resident,
                    'PHYSICAL_CLOSURE')
            cfg=cache.geometry
            geometry=dict(layers=sorted(record[1]['layer'] for record in layers),
                          q=cfg['num_attention_heads'],kv=cfg['num_key_value_heads'],dim=cfg['head_dim'],
                          index=(cfg['indexer_n_heads']+cfg['indexer_kv_heads'])*cfg['indexer_head_dim'])
            dispatch=dict(manifest=cache.digest,selection=scope.selection,variant=scope.version,geometry=geometry,
                          filter=criteria,readers=[x[2] for x in layers],partial_scope=True)
            omitted=self.omitted_pairs(name)
            if omitted:
                dispatch['excluded_pairs']=omitted
            if merged:
                dispatch['fused_pairs']=merged
            if CONTRACTS[name].mode=='previous_scale':
                dispatch['scale_edge']=dict(target='qkv', control='index', requires='shared',
                                            selector='eligible_pairs', distance=1,
                                            unshared=sorted(row['layer'] for _,_,row in self.layers
                                                            if not row['share_eligible']))
            if name in NAMES:
                # The bound structure is shared. Which call produced the packet
                # is established per event by QsaProduction.project/dq/qmm.
                dispatch['adapter']=cache.producer_binding['adapter']
            if resident:
                from .service_projection_snapshots import STRATEGY
                dispatch['recovery']=STRATEGY
            elif self.receipt_layout is not None:
                if scope.physical not in layouts:
                    layouts[scope.physical] = self.receipt_layout(cache, scope)
                dispatch['operand_layout'] = layouts[scope.physical]
            owners=[x[1] for x in layers]
            args=dict(ticket=scope.ticket,dispatch=dispatch)
            witness=location_identity(identity,self.site,self.method,owners,args)
            facts=dict(site=self.site,role='projection',method=self.method,dispatch=dispatch,
                       tp=identity['tp'],rank=identity['rank'],
                       ownership=owners,witness=witness,ticket=scope.ticket)
            facts['upstream']=evidence
            self.targets[name]=Target(self,scope,facts)

    def visible_pairs(self,name):
        if not self.fusions or name not in NAMES:
            return []
        from .service_combined_scope import joint_mode
        return self.fusions if joint_mode(self.cache.declaration, CONTRACTS[name].mode) else []

    def omitted_pairs(self,name):
        visible=self.visible_pairs(name)
        return [p for p in self.exclusions if p not in visible]

    def check_entry(self,scope,*,install=False):
        # Other adapters supply their own admission and share only resolve().
        # Readiness to install new hooks is not a precondition for rollback.
        if not self.qsa_entry:
            return
        if scope.name not in NAMES:
            if CONTRACTS[scope.name].mode=='previous_scale':
                eligible={(r['qkv'],r['index']) for _,_,r in self.layers if r['share_eligible']}
                require(eligible and set(scope.separate)==eligible,'QSA_PREDECESSOR_CLOSURE')
            else:
                require(not self.reader_review_pending,'QSA_READER_REVIEW_REQUIRED')
        framework=self.cache.producer_binding['framework']
        if self.entry_methods is None:
            require(scope.name in PERSISTENT,'QSA_READER_REVIEW_REQUIRED')
            if not install:
                return
            self.entry_methods=producer_methods(self.layers,framework)
        methods=self.entry_methods
        if getattr(self,'joint_methods',()) and self.visible_pairs(scope.name):
            methods+=self.joint_methods
        for scheme,key,fn in methods:
            current=getattr(scheme,key,None)
            require(callable(current) and not hasattr(current,'_d032_v2'),'D032_BUSY')
            require(current==fn,'QSA_PRODUCER_CHANGED')
        for entry in ('producer','consumer'):
            op=framework[entry]
            require(callable(getattr(self.ops,op,None)),'QSA_OPERATOR_'+op)

    def current(self,scope):
        self.cache.check_generation(self.runner,self.identity,self.epoch)
        if self.exclusions:
            require(fused_exclusions(self.cache)==self.exclusions,'QSA_EXCLUSION_DRIFT')
        for plan,_,_ in self.production_layers if self.visible_pairs(scope.name) else self.layers:
            plan.current()
        for _,owners in scope.physical:
            for role,layer,_ in owners:
                self.cache.pins[role,layer].check_live(self.cache.model,self.cache.prefix)

    def resolve(self,name,boots):
        target=self.targets[name]
        self.check_entry(target.scope,install=True)
        self.current(target.scope)
        facts=dict(target.facts)
        ident=self.identity
        adapter=getattr(self,'adapter',Session)
        trial_checks(self.runner,PROFILES[ident['profile']],name,target,adapter,ident,facts)
        facts['permit']=permit(name,facts['witness'],ident['rank'],ident['tp'],boots)
        return facts,target,adapter

    def discovery(self,names,boots):
        out={}
        for name in names:
            try:
                out[name]=self.resolve(name,boots)[0]
            except Exception as exc:
                reason=type(exc).__name__+' '+str(exc)[:180]
                # A missing grant at startup is expected. A rejected binding
                # cannot contribute a usable candidate to the test controller.
                item=dict(self.targets[name].facts) if reason=='ValueError SERVICE_READ_ONLY' else {}
                out[name]=dict(item,reason=reason)
        return out


class Session(QsaProduction):
    dispatch_type = BoundDispatch
    def __init__(self,runner,target,ops,spec,*,measure):
        inv,scope=target.inventory,target.scope
        require(inv.runner is runner and inv.ops is ops and spec is RECIPES[scope.name],
                'RUNNER_CHANGED')
        from .service_qsa_production import _stream
        inv.check_entry(scope,install=True)
        dispatch=self.dispatch_type(inv.cache,runner,inv.identity,inv.epoch,scope.name,
                               scope.ticket,measure=measure,target=target,current_stream=_stream)
        super().__init__(dispatch,ops)
        self.module=target

    def prepare(self,base,scheduler_output,*args,**kwargs):
        batch=super().prepare(base,scheduler_output,*args,**kwargs)
        history=self.dispatch.history
        if history is not None and self.frame is not None:
            from .service_qsa_production import _stream
            rows,_=self.frame
            spans=self._spans(scheduler_output.total_num_scheduled_tokens)
            require(spans[-1].stop==scheduler_output.total_num_scheduled_tokens,'PREDECESSOR_ROWS')
            history.prepare(batch,rows,spans,_stream())
        return batch

    def execute(self,base,scheduler_output,*args,**kwargs):
        for plan,_,_ in self.module.inventory.layers:
            plan.current()
        h=self.dispatch.history
        if h is None or self.module.inventory.method!=METHOD:
            return super().execute(base,scheduler_output,*args,**kwargs)
        try:
            h.retire(scheduler_output)
            if scheduler_output.total_num_scheduled_tokens==0:
                require(not scheduler_output.num_scheduled_tokens,'QSA_EMPTY_SCHEDULE')
                return base(scheduler_output,*args,**kwargs)
            result=super().execute(base,scheduler_output,*args,**kwargs)
            h.commit()
            return result
        except Exception as exc:
            self.dispatch.abort(exc)
            raise

    def detach(self):
        require(not self.dispatch.uncertain, 'READER_RECOVERY_REQUIRED')
        super().detach()
        if self.dispatch.history is not None:
            self.dispatch.history.clear()

    def report(self):
        rep=producer_report(super().report(),self.dispatch.uncertain)
        if self.dispatch.history is not None and rep['first_failure'] is None:
            from .service_quant_roles import verify_scale_edge
            verify_scale_edge(rep,self.module.facts['dispatch']['readers'])
        return rep


def producer_report(result,uncertain):
    events=result['events']
    readers=events.get('readers',0)
    hits=events.get('persistent_reads',events.get('changed_reads',0))
    failed=events.get('failed',0)
    return dict(result,steps=events.get('steps',0),readers=readers,
                recovery_required=uncertain,first_failure=result['first_failure'],rejected=0,
                attempts=dict(attempts=readers+failed,consumed=readers,hits=hits,
                              skips=readers-hits,failed=failed))


class ProducerBinding(Binding):
    """Reuse the service owner, transition, undo and generation protocol."""
    replica_role="qsa_index"
    replica_field="index_sha256"
    def __init__(self,runner,target,ops):
        self.runner,self.target,self.adapter,self.ops=runner,target,Session,ops
        self.measure,self.role=False,PROJECTION
        self.site=target.inventory.site
        self.live=self.key=None
        self.generation=0
        self._before=None
        self._verified=None
        self._journal=None

    def owns_target(self,runner):
        inv=self.target.inventory
        return (self.runner is runner is inv.runner and inv.cache.model is runner.model
                and not inv.cache.revoked and inv.targets[self.target.scope.name] is self.target)

    def matches(self):
        live=self.live
        return (live is not None and live.module is self.target and bool(live.pins)
                and live.scope is None and live.dispatch.step is None
                and live.dispatch.scope.ticket==self.target.scope.ticket
                and all(getattr(o,n) is h for o,n,h,_,_ in live.pins))

    def _replica(self,role,label):
        return role==self.replica_role

    def _fused_readbacks(self,originals):
        """Only a reviewed temporary producer can have two owners of one QMM."""
        from .service_snapshot_budget import OBJECT
        scope,inv=self.target.scope,self.target.inventory
        declared=self.target.facts.get('dispatch',{}).get('fused_pairs',[])
        groups=[(p,g) for p,g in scope.physical if len(g)!=1 or g[0][2] is not None]
        if not groups and not declared:
            return {}
        cache=inv.cache
        require(originals is None and cache.profile=='q4' and scope.name in NAMES
                and CONTRACTS[scope.name].mode in ('saturation','requant')
                and type(declared) is list and len(declared)==len(groups)>0,
                'QSA_FUSED_READBACK_SCOPE')
        result={}
        for path,owners in groups:
            require(len(owners)==2,'QSA_FUSED_READBACK_PAIR')
            role,layer,split=owners[0]
            require(role=='qkv' and type(split) is tuple and len(split)==2
                    and all(type(x) is int and x>0 for x in split)
                    and owners==(('qkv',layer,split),('qsa_index',layer,split))
                    and path not in result and dict(layer=layer,path=path,widths=list(split)) in declared,
                    'QSA_FUSED_READBACK_PAIR')
            pair={('qkv',layer),('qsa_index',layer)}
            main,side=(cache.pins[r,layer] for r in ('qkv','qsa_index'))
            require(main.path==side.path==path==cache.logical['qkv',layer]
                    and main.split==side.split==split and main.methods[0] is side.methods[0]
                    and all(cache.aliases[key]==pair for key in pair),'QSA_FUSED_READBACK_ALIAS')
            for pin in (main,side):
                pin.check_live(cache.model,cache.prefix)
            width=sum(split)
            seen=set()
            formats={'weight':torch.int8,'weight_scale':torch.bfloat16,
                     'weight_offset':torch.bfloat16,'weight_scale_fp32':torch.float32}
            for label,t,desc in main.pointers:
                shape=(cache.geometry['hidden_size'],width) if label=='weight' else (width,)
                require(formats.get(label)==t.dtype and tuple(t.shape)==shape
                        and t.device==main.methods[0].weight.device and t.device.type in ('cpu','npu')
                        and not t.requires_grad and t.is_contiguous() and t.storage_offset()==0
                        and desc[2]==t.numel()*t.element_size(),'QSA_FUSED_READBACK_LAYOUT')
                require(desc[:2] not in seen,'QSA_FUSED_READBACK_ALIAS')
                seen.add(desc[:2])
                require(desc[2]<=OBJECT['weight' if label=='weight' else 'weight_scale'],
                        'QSA_FUSED_READBACK_BUDGET')
            result[path]=split[0]
        return result

    def _index_copy(self,label,tensor,start):
        """The replicated index is a logical column suffix, never a raw NZ suffix."""
        from .service_reload_evidence import bytes_of
        nd=tensor
        if tensor.device.type=='npu':
            fmt=self.ops.get_npu_format(tensor)
            if label=='weight':
                require(fmt==Q4.storage_format,'QSA_FUSED_READBACK_FORMAT')
                nd=self.ops.npu_format_cast(tensor,2)
                require(isinstance(nd,torch.Tensor) and nd.device==tensor.device
                        and nd.dtype==tensor.dtype and nd.shape==tensor.shape
                        and self.ops.get_npu_format(nd)==2 and nd.is_contiguous()
                        and nd.storage_offset()==0 and nd.untyped_storage().nbytes()==tensor.numel()
                        and nd.untyped_storage().data_ptr()!=tensor.untyped_storage().data_ptr(),
                        'QSA_FUSED_READBACK_CAST')
            else:
                require(fmt==2,'QSA_FUSED_READBACK_FORMAT')
        return bytes_of(nd[...,start:].contiguous().cpu())

    def _weights(self,originals=None):
        # Only at the two drained boundaries. No model scan or digest on status,
        # list, show, permit resolution or the second admission check.
        from .service_reload_evidence import bytes_of
        inv=self.target.inventory
        fields={}
        replicas={}
        fused=self._fused_readbacks(originals)
        for path,owners in self.target.scope.physical:
            role,layer,_=owners[0]
            for label,tensor,_ in inv.cache.pins[role,layer].pointers:
                proof=bytes_of(tensor)
                require(proof['nbytes']==tensor.untyped_storage().nbytes(),'READER_STORAGE')
                fields[path+'.'+label]=proof
                if originals is not None:
                    originals[path+'.'+label]={k:proof[k] for k in ('nbytes','sha256')}
                if path in fused:
                    replicas[path+'.'+label]=self._index_copy(label,tensor,fused[path])
                elif self._replica(role,label):
                    replicas[path+'.'+label]=proof
        require(fields,'NO_OPERANDS')
        require(replicas,'INDEX_REPLICA_MISSING')
        result = dict(sha256=fingerprint(fields),count=len(fields),**{self.replica_field:fingerprint(replicas)},
                      bytes=sum(x['nbytes'] for x in fields.values()))
        expected = self.target.facts.get('dispatch', {}).get('operand_layout')
        if expected is not None:
            result['layout'] = fingerprint({k: v['nbytes'] for k, v in fields.items()})
            require({k: result[k] for k in ('count', 'bytes', 'layout')} == expected, 'QSA_READBACK_LAYOUT')
        return result

    def _persistent_lease(self):
        journal=self._journal
        require(journal is not None and journal.scope is self.target.scope
                and journal.spec is self.live.spec,'NO_PREPARED_SNAPSHOTS')
        self.live.dispatch.lease=journal
        return journal

    def _snapshot_set(self,spec):
        from .service_projection_snapshots import SnapshotSet
        return SnapshotSet(self.target,spec,self.replica_role)

    def step(self,stage,stamp,name,*,operation=None,vote=None):
        require(name==self.target.scope.name,'WRONG_CONTRACT')
        if stamp['action']=='enable' and CONTRACTS[name].persistent and stage!='rolled_back':
            require(operation and self.live is None and self.key is None
                    and stamp['generation']>self.generation,'QMM_BARRIER_OWNER')
            if stage=='budget':
                result=super().step('drained',stamp,name)
                self._journal=self._snapshot_set(RECIPES[name])
                self._journal.context=dict(stamp)
                return dict(result,**self._journal.measure(stage,operation))
            journal=self._journal
            require(journal is not None and journal.context==stamp
                    and journal.scope is self.target.scope,'QMM_BARRIER_BINDING')
            if stage=='reserved':
                return dict(ready=True,**journal.measure(stage,operation))
            require(stage in ('drained','applied'),'QMM_BARRIER_STAGE')
            journal.approve(stage,operation,vote)
            if stage=='drained':
                originals={}
                self._before=self._weights(originals)
                journal.capture()
                require(all(originals.get(k)==v for k,v in journal.saved.items()),'QMM_SET_ORIGIN')
                return dict(ready=True,undo=journal.prepared(),unmodified=self._before)
            require(self._before is not None,'NO_PREPARED_WEIGHTS')
        elif stamp['action']=='enable':
            if stage=='drained':
                result=super().step(stage,stamp,name)
                self._before=self._weights()
                return dict(result,unmodified=self._before)
            if stage=='applied':
                require(self._before is not None,'NO_PREPARED_WEIGHTS')
        history = self.live.dispatch.history if name==SCALE_PREDECESSOR and self.live is not None else None
        result=super().step(stage,stamp,name)
        if history is not None and self.live is None:
            require(not history.last and not history.lifetimes and history.pending is None
                    and history.positions is None and not history.tails, 'PREDECESSOR_RELEASE')
            result['scale_history_released']=True
        if stage=='applied' and stamp['action']=='enable' and self._journal is not None:
            result['written']=self._journal.evidence()
        if 'physical_recovery' in result.get('final',{}):
            # The last live report remains comparable to the last query.
            result['physical_recovery']=result['final'].pop('physical_recovery')
        return result

    def audit(self):
        require(self.live is None and self.key is None and self.owns_target(self.runner),
                'NOT_IDLE')
        inv=self.target.inventory
        inv.current(self.target.scope)
        if self._journal is not None and not self._journal.attempted:
            self._journal.discard()
            self._journal=None
        if self._before is not None:
            after=self._weights()
            require(after==self._before,'QSA_OPERAND_CHANGE')
            if self._journal is not None:
                require(not self._journal.attempted or self._journal.closed,'SNAPSHOT_NOT_RELEASED')
                self._journal=None
            self._verified=after
            self._before=None
        return dict(bytes_verified=True,restored=True,idle_audit=True,leases=0,bindings=0,
                    owners=0,hooks=0,operands=self._verified,scope=self.target.scope.ticket)

def verify_group(rows,members):
    """Check physical TP coverage separately from rank-private binding tickets."""
    require(tuple(members)==(0,1) and len(rows)==len(members),'GROUP')
    verify_partition(rows,members,METHOD)


def verify_partition(rows,members,method,*,weight_layers=None):
    require(members and len(rows)==len(set(members))==len(members),'GROUP')
    require(len({x['witness'] for x in rows})==len({x['ticket'] for x in rows})==len(members)
            and all(x['method']==method and x['dispatch']==rows[0]['dispatch']
                    and x['site']==rows[0]['site'] for x in rows),'PARTIES')
    dispatch=rows[0]['dispatch']
    geometry=dispatch['geometry']
    expected=FILTER
    if weight_layers is not None:
        require(tuple(geometry['layers'])==weight_layers, 'QSA_WEIGHT_SELECTION')
        expected=dict(FILTER,layers=','.join(map(str,weight_layers)))
    require(dispatch['partial_scope'] is True and dispatch['filter']==expected
            and len(geometry['layers'])==len(set(geometry['layers']))>0,'COVERAGE')
    layers=sorted(geometry['layers'])
    require(sorted(x['layer'] for x in dispatch['readers'])==layers,'MISSING_READER')
    for index,row in enumerate(rows):
        require(row['rank']==members[index] and row['tp']==list(members)
                and sorted(o['layer'] for o in row['ownership'])==layers,'PARTITION_ORDER')
        q,kv=geometry['q'],geometry['kv']
        n,k,start=_head_partition(q,kv,len(members),index,'PARTITION_BOUNDS')
        dim=geometry['dim']
        expected=dict(layout='q_gate_k_v',q=[index*n,(index+1)*n],kv=[start,start+k],
                      columns=[2*n*dim,k*dim,k*dim])
        require(all(o['main']==expected and o['index']==dict(layout='replicated',
                    columns=geometry['index']) for o in row['ownership']),'SHARD')
