"""Scoped QSA production on installed bindings, for a dedicated development run.

The inventory alone authorizes nothing. The isolated protocol is deliberately
limited to an explicit complete selection of the two QSA readers per layer.
Experts and merged QKV are not partial substitutes for those readers.
"""
from dataclasses import dataclass

import torch

from .environment import fingerprint
from .service_admission import deployment, location_identity, ownership, permit
from .service_catalogue import CONTRACTS, PROJECTION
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
              if spec.role==PROJECTION and adapter(spec)[0] is ProductionStep)
READERS = tuple(k for k,spec in CONTRACTS.items()
                if spec.role==PROJECTION and adapter(spec)[0] is ReaderStep)
PERSISTENT = tuple(k for k,spec in CONTRACTS.items() if spec.role==PROJECTION and spec.persistent)
METHOD = 'QsaProduction'


def fused_exclusions(cache):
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
        for item in (main,side):
            item.check_live(cache.model,cache.prefix)
        result.append(dict(layer=layer,path=main.path,widths=list(widths)))
    return result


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

    def __init__(self,runner,identity,cache,ops,*,names=NAMES,weight_layers=None,combined=False):
        self.runner,self.identity,self.cache=runner,identity,cache
        self.epoch=identity['boot']
        evidence={}
        resident=names in self.snapshot_cohorts
        require(not combined or (not resident and names==NAMES+READERS),'QSA_COMBINED_ONLY')
        self.exclusions=fused_exclusions(cache) if combined else []
        omit=tuple(row['layer'] for row in self.exclusions)
        self.layers=self.bind_layers(runner,identity,cache,ops.get_npu_format,evidence,
                                     **(dict(omit=omit) if omit else {}))
        # Restart inventories also support a metadata-only comparison. The
        # restart writer has a separate device/reader fence. Snapshot sessions
        # must prove their ordinary QMM hooks before permit and before attach.
        self.entry_methods=None if resident else producer_methods(self.layers,cache.producer_binding['framework'])
        self.qsa_entry=True
        self.reader_review_pending=not self.layers or any(not plan.reusable or plan.main is plan.index
                                                         for plan,_,_ in self.layers)
        self.targets={}
        self.ops=ops
        self.site=cache.prefix+'.*.self_attn.*'
        require(resident or names in (NAMES,READERS,NAMES+READERS),'COHORT')
        if weight_layers is not None:
            require(resident and any(CONTRACTS[n].mode=='weight' for n in names)
                    and type(weight_layers) is tuple and weight_layers
                    and all(type(i) is int and i>=0 for i in weight_layers)
                    and weight_layers==tuple(sorted(set(weight_layers))), 'QSA_WEIGHT_SELECTION')
        if self.exclusions and not self.layers:
            return
        producer=None
        for name in names:
            # Select complete physical pairs only. Resolve the full geometry once
            # so that omitted or aliased logical layers fail before admission.
            wanted=weight_layers if CONTRACTS[name].mode=='weight' else None
            layers=self.layers
            if self.exclusions:
                wanted=tuple(sorted(x[1]['layer'] for x in layers))
            criteria=FILTER
            if wanted is not None:
                layers=tuple(rec for rec in layers if rec[1]['layer'] in wanted)
                if resident:
                    criteria=dict(FILTER,layers=','.join(map(str,wanted)))
            if name in NAMES and producer is not None:
                scope=producer.for_producer(name)
            else:
                scope=selection(cache,runner,identity,self.epoch,name,layers=wanted,module_glob=FILTER['module_glob'])
                if name in NAMES:
                    producer=scope
            require(len(scope.separate)==len(layers) and CONTRACTS[name].persistent==resident,
                    'PHYSICAL_CLOSURE')
            cfg=cache.geometry
            geometry=dict(layers=sorted(record[1]['layer'] for record in layers),
                          q=cfg['num_attention_heads'],kv=cfg['num_key_value_heads'],dim=cfg['head_dim'],
                          index=(cfg['indexer_n_heads']+cfg['indexer_kv_heads'])*cfg['indexer_head_dim'])
            dispatch=dict(manifest=cache.digest,selection=scope.selection,variant=scope.version,geometry=geometry,
                          filter=criteria,readers=[x[2] for x in layers],partial_scope=True)
            if self.exclusions:
                dispatch['excluded_pairs']=self.exclusions
            if name in NAMES:
                # The bound structure is shared. Which call produced the packet
                # is established per event by QsaProduction.project/dq/qmm.
                dispatch['adapter']=cache.producer_binding['adapter']
            if resident:
                from .service_projection_snapshots import STRATEGY
                dispatch['recovery']=STRATEGY
            owners=[x[1] for x in layers]
            args=dict(ticket=scope.ticket,dispatch=dispatch)
            witness=location_identity(identity,self.site,self.method,owners,args)
            facts=dict(site=self.site,role='projection',method=self.method,dispatch=dispatch,
                       tp=identity['tp'],rank=identity['rank'],
                       ownership=owners,witness=witness,ticket=scope.ticket)
            facts['upstream']=evidence
            self.targets[name]=Target(self,scope,facts)

    def check_entry(self,scope,*,install=False):
        # Other adapters supply their own admission and share only resolve().
        # Readiness to install new hooks is not a precondition for rollback.
        if not self.qsa_entry:
            return
        if scope.name not in NAMES:
            require(not self.reader_review_pending,'QSA_READER_REVIEW_REQUIRED')
        framework=self.cache.producer_binding['framework']
        if self.entry_methods is None:
            require(scope.name in PERSISTENT,'QSA_READER_REVIEW_REQUIRED')
            if not install:
                return
            self.entry_methods=producer_methods(self.layers,framework)
        for scheme,key,fn in self.entry_methods:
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
        for plan,_,_ in self.layers:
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

    def execute(self,base,scheduler_output,*args,**kwargs):
        for plan,_,_ in self.module.inventory.layers:
            plan.current()
        return super().execute(base,scheduler_output,*args,**kwargs)

    def detach(self):
        require(not self.dispatch.uncertain, 'READER_RECOVERY_REQUIRED')
        super().detach()

    def report(self):
        return producer_report(super().report(),self.dispatch.uncertain)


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

    def _weights(self,originals=None):
        # Only at the two drained boundaries. No model scan or digest on status,
        # list, show, permit resolution or the second admission check.
        from .service_reload_evidence import bytes_of
        inv=self.target.inventory
        fields={}
        replicas={}
        for path,owners in self.target.scope.physical:
            (role,layer,_),=owners
            for label,tensor,_ in inv.cache.pins[role,layer].pointers:
                proof=bytes_of(tensor)
                require(proof['nbytes']==tensor.untyped_storage().nbytes(),'READER_STORAGE')
                fields[path+'.'+label]=proof
                if originals is not None:
                    originals[path+'.'+label]={k:proof[k] for k in ('nbytes','sha256')}
                if self._replica(role,label):
                    replicas[path+'.'+label]=proof
        require(fields,'NO_OPERANDS')
        require(replicas,'INDEX_REPLICA_MISSING')
        return dict(sha256=fingerprint(fields),count=len(fields),**{self.replica_field:fingerprint(replicas)},
                    bytes=sum(x['nbytes'] for x in fields.values()))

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
        result=super().step(stage,stamp,name)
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
        require(q%len(members)==kv%len(members)==0,'PARTITION_BOUNDS')
        n,k=q//len(members),kv//len(members)
        dim=geometry['dim']
        expected=dict(layout='q_gate_k_v',q=[index*n,(index+1)*n],kv=[index*k,(index+1)*k],
                      columns=[2*n*dim,k*dim,k*dim])
        require(all(o['main']==expected and o['index']==dict(layout='replicated',
                    columns=geometry['index']) for o in row['ownership']),'SHARD')
