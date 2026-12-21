"""Explicit grouped-read scope on an isolated Qwen4 instance.

Without EP, TP shards the intermediate axis. Whole-expert EP instead
shards expert IDs, even if the serving engine has several TP members.
"""
from dataclasses import dataclass
import sys

import torch

from .environment import fingerprint
from .service_admission import deployment, location_identity
from .service_catalogue import CONTRACTS, PROJECTION, OVERFLOW_NAME, ROUTING_NAME
from .service_projection_plan import UNITS, ROUTED_MODULE
from .service_expert_reads import GroupedSession
from .service_expert_storage import LEAVES, OFFSETS
from .service_reader_bindings import GMM, GMM_GATE, grouped_readers
from .service_expert_w13 import FIELD, KIND, DOMAIN, Journal
from .service_mlp import unsharded
from .service_moe import PREFIX, check_call, gather_for, inspect_path as _moe_path, shape, sources
from .service_projection_events import require
from .service_text import _method
from .service_qsa_prebound import Inventory as LinearInventory, Target, ProducerBinding


FILTER={'module_glob':ROUTED_MODULE}
NAMES=('b3.row31.scale_transfer_corruption',)
PERSISTENT=('b3.row21.weight_scale_corruption',)
# Explicit development selection. This is never an implicit fallback from a full selection.
W13_LAYER=0
W13_MODULE='*.'+str(W13_LAYER)+'.mlp.experts.routed_experts'
W13_FILTER={'module_glob':W13_MODULE+'.'+FIELD}
W13_METHOD='W4GroupedW13Scale'
ACTIVATIONS=tuple(n for n,c in CONTRACTS.items() if c.role==PROJECTION
                  and UNITS.get(c.mode) in ('producer','borrowed_input'))
EP_INPUTS=tuple(n for n in ACTIVATIONS+NAMES if CONTRACTS[n].mode!='shared_int8')
EP_SHARED=tuple(n for n in ACTIVATIONS if CONTRACTS[n].mode=='shared_int8')
EP_ALL=EP_INPUTS+EP_SHARED
EP_PREVIOUS=tuple(n for n in EP_INPUTS if CONTRACTS[n].mode=='previous')
ROUTE_NAMES=(OVERFLOW_NAME,ROUTING_NAME)
ROUTE_METHOD='W4AllGatherRouting'
ROUTE_AXIS='ep_routes.1'
EP_TRIAL_SCOPES=(EP_INPUTS,EP_SHARED,EP_ALL,EP_PREVIOUS,ROUTE_NAMES)


def routing_reader(spec):
    """Role-specific transient edge. No write to an expert or weight scale."""
    return dict(role=spec.role.key,levels_or_capacity_factor=spec.gain,
                producer=['_apply_router_linear','_compute_router_logits'],
                selector='_compute_routing',dispatch='token_dispatch',
                replacement='probs' if spec.mode=='expert_overflow' else 'router_logits',
                consumer='npu_moe_token_unpermute',tail='reduce_scatter')

EP_FILTER={'module_glob':W13_MODULE}
ADAPTER='w4a8_grouped.4'
METHOD='W4GroupedScaleRead'
ACT_METHOD='W4GroupedActivation'
SOURCES={
    PREFIX+'dataclass.token_dispatcher':'9f0841fcea304267b39a3c2bdfdace3177185ec1497055d083d06e0dd4e28284',
    PREFIX+'dataclass.moe_quant':'b9947ad0e059c0ff7f9a8e293ad357140c6eb0aff654e3962a47b0b272efa381',
    PREFIX+'moe_mlp':'b47a886e5c22fc6dcf9db539056a9874b68735a215dbb91a04fc8b690b0f10ca',
    PREFIX+'moe_utils':'9bc2ff1b61a4f24437841fc266de1191e7a3e7c3c2f4d0e30ecebc7fcff802ac',
    PREFIX+'dataclass.moe_mlp':'310a835bbcf3dd84707525407c0eaef7d4a4524b0b83b55fbf8aaa303841f841',
    PREFIX+'dataclass.fused_experts':'f329327b0223f788f69c40f53acc381aadf5c694b48740e907ee095b24fac9e8',
    'vllm_ascend.quantization.methods.base':'c1ca82a183e9279c5d900e4259a8dd9469d4256da32f8d0bddcb2227fc306e78',
}


@dataclass(frozen=True)
class GroupScope:
    name: str
    ticket: str
    physical: tuple=()


@dataclass(frozen=True)
class Site:
    layer: int
    path: str
    module: object
    scheme: object
    comm: object
    k: int
    experts: int
    hidden: int
    local: int
    fused: bool


def shard(module, rank, width):
    cfg=module.moe_config
    require(cfg.tp_size==width and cfg.tp_rank==rank and cfg.dp_size==cfg.ep_size==1
            and not cfg.is_sequence_parallel and module.ascend_expert_map is None and
            not module.global_redundant_expert_num and not module.apply_router_weight_on_input,
            'GROUP_PARALLEL')
    return cfg


def dimensions(pin,experts,hidden,local,fmt,*,mapping=None):
    require(local>0 and local%4==0 and hidden%8==0,'GROUP_GEOMETRY')
    expected={
        'w13_weight':((experts,hidden,local//4),torch.int32,29),
        'w13_weight_scale':((experts,2*local),torch.int64,2),
        'w13_scale_bias':((experts,2*local),torch.float32,2),
        'w2_weight':((experts,local,hidden//8),torch.int32,29),
        'w2_weight_scale':((experts,1,hidden),torch.int64,2),
        'w2_scale_bias':((experts,hidden),torch.float32,2),
        # ModelSlim creates both offsets and retains them after NZ repacking.
        # Neither is a target or a replaceable alias of the quantization scales.
        'w13_weight_offset':((experts,2*local,1),torch.float32,2),
        'w2_weight_offset':((experts,hidden,1),torch.float32,2),
    }
    if mapping is not None:
        require(mapping.dtype in (torch.int32,torch.int64) and mapping.ndim==1
                and mapping.numel()>experts,'GROUP_EXPERT_MAP')
        expected['ascend_expert_map']=((mapping.numel(),),mapping.dtype,2)
    labels={k for k,_,_ in pin.pointers}
    require(len(pin.pointers)==len(expected) and labels==expected.keys(),
            'GROUP_FIELDS '+str(sorted(labels^expected.keys())[:4]))
    for key,t,_ in pin.pointers:
        require((tuple(t.shape),t.dtype,int(fmt(t)))==expected[key] and
                t.is_contiguous() and not t.requires_grad and not t.storage_offset() and
                t.numel()*t.element_size()==t.untyped_storage().nbytes(),'GROUP_LAYOUT_'+key)


def inspect_path(mlp, fused):
    """Bind the selected W13/W2 call boundary. Actual operand checks run inside the reader."""
    comm = _moe_path(mlp, 'q4')
    module = mlp.experts.routed_experts
    scheme = module.quant_method.quant_method
    _method(comm, 'fused_experts', getattr(type(comm), 'fused_experts', None))
    check_call(comm.fused_experts, keywords=('fused_experts_input', 'quant_method'))
    compute = getattr(sys.modules.get(PREFIX+'moe_comm_method'), 'apply_moe_mlp', None)
    impl = sys.modules.get(PREFIX+'moe_mlp')
    require(callable(compute) and compute is getattr(impl, 'apply_moe_mlp', None), 'GROUP_MLP_OWNER')
    check_call(compute, ('mlp_compute_input', 'quant_method'))
    for method, args in (
            ('apply_gmm1_act_quant' if fused else 'apply_gmm1', ('mlp_compute_input',)),
            ('apply_gmm2', ('mlp_compute_input', 'hidden_states', 'act_out_scale'))):
        _method(scheme, method, getattr(type(scheme), method, None))
        check_call(getattr(scheme, method), args)
    ops = sys.modules.get('torch_npu')
    for name in (GMM, 'npu_dynamic_quant'):
        require(callable(getattr(ops, name, None)), 'GROUP_OPERATOR:'+name)
    if fused:
        require(callable(getattr(torch.ops._C_ascend, GMM_GATE, None)), 'GROUP_OPERATOR:'+GMM_GATE)
    else:
        check_call(getattr(impl, '_unified_apply_activation', None),
                   ('mlp_compute_input', 'hidden_states', 'quant_method'))
        _method(scheme, 'apply_act_quant', getattr(type(scheme), 'apply_act_quant', None))
        check_call(scheme.apply_act_quant, ('mlp_compute_input', 'hidden_states'))
    return comm


class Inventory(LinearInventory):
    """Local reference generation. Revalidate on use without looking for new targets."""
    def __init__(self,runner,identity,cache,ops,*,names,ep_reader=None,ep_layers=False):
        self.runner,self.identity,self.ops,self.cache=runner,identity,ops,cache
        self.epoch=identity['boot']
        # A bound reader has no executable name, ticket or permit. Its
        # per-operation write and recovery decisions belong to the owner.
        observer=names==() and ep_reader is not None and ep_layers is True
        # Column writes to persistent storage have a separate authorization.
        # Selection and unpermute use private operands on this explicit local scope.
        routing=names==ROUTE_NAMES and ep_reader is not None
        packets=names==EP_ALL and ep_layers is True and getattr(ep_reader,'column_packets',False) is True
        self.columns=(observer or routing or packets) and len(identity['tp'])==2
        require(not packets or self.columns,'GROUP_EP_PACKET_TOPOLOGY')
        persistent=names==PERSISTENT
        self.placement=None
        self.adapter=GroupedSession if ep_reader is None else ep_reader
        if ep_reader is not None:
            from .service_expert_replica import validate, describe
            require((observer or persistent or names in EP_TRIAL_SCOPES) and
                    validate(runner,identity,columns=self.columns),'GROUP_EP_TASK')
        else:
            require(identity['profile']=='q4-tp2' and identity['tp']==[0,1]
                    and identity['ep'] is None,'GROUP_PROFILE')
        require((observer or names in (NAMES,ACTIVATIONS,PERSISTENT) or (names in EP_TRIAL_SCOPES and ep_reader is not None)) and cache.profile=='q4' and not identity['plugin']
                and not identity['measure'] and runner.batch_sharder is None and
                identity['runtime']==deployment(runner) and identity['runtime']['runner']=='v2',
                'GROUP_PROFILE')
        ep_input=ep_reader is not None and not persistent
        require(type(ep_layers) is bool and ep_layers is bool(getattr(ep_reader,'layer_scope',False))
                and (not ep_layers or observer or ep_input and names==EP_ALL or routing and
                     getattr(ep_reader,'axis',None)==ROUTE_AXIS),'GROUP_LAYER_SCOPE')
        local=persistent or (ep_input and not ep_layers)
        selected=W13_FILTER if persistent else EP_FILTER if local else FILTER
        self.site=cache.prefix+'.'+selected['module_glob']
        plan=cache.view(runner,identity,self.epoch,module_glob=W13_MODULE if local else FILTER['module_glob'])
        cfg=runner.vllm_config.model_config.hf_text_config
        ids=(W13_LAYER,) if local else range(cfg.num_hidden_layers)
        n=len(ids)
        k=cfg.num_experts_per_tok
        hidden=cfg.hidden_size
        experts=cfg.num_experts
        width=len(identity['tp'])
        rank=identity['rank']
        require(rank in identity['tp'] and
                plan['referenced']==plan['selected']==plan['modules']==n and
                {(x['role'],x['layer']) for x in plan['records']}=={('experts',i) for i in ids},
                'GROUP_SCOPE')
        layers=[]
        self.expert_sources={}
        types=None
        stores=set()
        first_placement=None
        for i in ids:
            pin=cache.pins['experts',i]
            module=pin.methods[0]
            decoder=cache.model.get_submodule(cache.prefix+'.'+str(i))
            mlp=decoder.mlp
            require(decoder.layer_idx==i and module is mlp.experts.routed_experts
                    and unsharded(decoder,True) and shape(mlp)==(experts,0,hidden),
                    'GROUP_BLOCK')
            if ep_reader is None:
                layer_cfg=shard(module,rank,width)
                owned=experts
                mapping=None
            else:
                self.placement,layout,observed=describe(runner,identity,module,experts,columns=self.columns)
                layer_cfg=module.moe_config
                placement=(self.placement,layout,observed)
                if first_placement is None:
                    first_placement=placement
                require(placement==first_placement,'GROUP_EP_LAYER_PLACEMENT')
                owned=observed['slots']
                mapping=module.ascend_expert_map
            # The two checks above established the actual expert TP axis.
            local,rem=divmod(cfg.moe_intermediate_size,layer_cfg.tp_size)
            require(not rem,'GROUP_SCOPE')
            dimensions(pin,owned,hidden,local,ops.get_npu_format,mapping=mapping)
            for key,_,info in pin.pointers:
                require(info[:2] not in stores,'GROUP_ALIAS')
                stores.add(info[:2])
            scheme=module.quant_method.quant_method
            current=tuple(type(x) for x in (module.router,module.quant_method,scheme))
            if types is None:
                types=current
                sources(mlp,'q4',evidence=self.expert_sources,extra=SOURCES)
            require(current==types and type(scheme).__name__=='AscendW4A8DynamicFusedMoEMethod'
                    and not scheme.use_expert_weight_list and scheme.is_per_channel_weight
                    and getattr(module.activation,'value',module.activation)=='silu',
                    'GROUP_METHOD')
            fused=bool(scheme.supports_fused_activation(module.activation))
            comm=inspect_path(mlp,fused)
            require(comm.token_dispatcher.top_k==k and comm.token_dispatcher.num_experts_local==owned,
                    'GROUP_TOPOLOGY')
            layers.append(Site(i,pin.path,module,scheme,comm,k,experts,hidden,local,fused))
        self.layers=tuple(layers)
        self.objects={id(x.module):x for x in layers}
        self.paths={x.path for x in layers}
        require(len(self.objects)==len(self.paths)==n,'GROUP_DUPLICATE')
        self.edges={p+'.'+s for p in self.paths for s in ('w13','w2')}
        method=W13_METHOD if persistent else ACT_METHOD if names==ACTIVATIONS else METHOD
        self.methods=tuple((x.scheme.apply_gmm1_act_quant if x.fused else x.scheme.apply_gmm1,
                            x.scheme.apply_gmm2) for x in layers)
        common=dict(manifest=plan['manifest'],selection=plan['selection'],
                      filter=selected,partial_scope=True,paths=[x.path for x in layers],
                      fused=[x.fused for x in layers],experts=experts,k=k,
                      intermediate=cfg.moe_intermediate_size,hidden=hidden,
                      required='AllGather/count',adapter=ADAPTER,protected_offsets=list(OFFSETS),
                      readers=grouped_readers([x.fused for x in layers]))
        physical=()
        if persistent:
            common.update(reader_kind=KIND,field=FIELD,domain=DOMAIN,recovery='snapshot_with_readback')
            physical=tuple((x.path,(('experts',x.layer,None),)) for x in layers)
        owner=dict(layout='intermediate_shard',first=rank*local,stop=(rank+1)*local,
                   experts=[0,experts])
        if ep_reader is not None:
            from .service_expert_w13 import WHOLE
            common.update(domain=WHOLE,placement=layout,map_element_bytes=mapping.element_size())
            owner=observed
            if ep_input:
                require(common['fused']==[True]*n,'GROUP_EP_FUSION')
                if ep_layers:
                    require(n>1 and all(x.comm is layers[0].comm for x in layers),
                            'GROUP_EP_LAYER_TRANSPORT')
                    common.update(layer_axis=ROUTE_AXIS if routing else 'ep_stack.1',layers=list(ids))
                    if packets:
                        common.update(column_return='dp_tp.1')
                common.update(domain='allgather_source_to_local_slot.1',recovery='temporary_packet')
        self.targets={}
        self.observed_layout=(observed,layout) if observer else None
        for name in names:
            spec=CONTRACTS[name]
            if routing:
                unit='route_score' if name==ROUTING_NAME else 'merge_probability'
                method=ROUTE_METHOD
            else:
                unit=UNITS[spec.mode]
            if ep_input and not routing:
                method=METHOD if unit=='consumer_scale' else ACT_METHOD
            require((unit=='persistent_scale' and spec.persistent) if persistent else
                    ((routing or unit in ('consumer_scale','producer','borrowed_input')) and not spec.persistent),
                    'GROUP_RECIPE')
            opaque=[x.layer for x in layers if x.fused and unit=='producer']
            dispatch=dict(common,unit=unit,variant=spec.version,mode=spec.mode,
                          opaque_activation_layers=opaque)
            if routing:
                dispatch.update(routing_reader=routing_reader(spec),recovery='temporary_route')
            if ep_input and name in EP_SHARED:
                dispatch['scale_domain']='source_engine_valid_batch.1'
            ticket=fingerprint(dict(binding=plan['binding'],name=name,dispatch=dispatch,owner=owner))
            witness=location_identity(identity,self.site,method,owner,dict(ticket=ticket,dispatch=dispatch))
            facts=dict(site=self.site,role=spec.role.key if routing else 'projection',method=method,dispatch=dispatch,
                       tp=identity['tp'],rank=rank,ownership=owner,witness=witness,ticket=ticket,
                       upstream=self.expert_sources)
            self.targets[name]=Target(self,GroupScope(name,ticket,physical),facts)

    def current(self,scope):
        require(self.targets[scope.name].scope is scope,'GROUP_TICKET')
        facts=self.targets[scope.name].facts
        self._check_sites((facts['ownership'],facts['dispatch']['placement']) if self.placement else None)

    def check_observer(self):
        require(not self.targets and self.placement is not None and self.observed_layout is not None,
                'GROUP_OBSERVER_ONLY')
        self._check_sites(self.observed_layout)

    def _check_sites(self,layout):
        self.cache.check_generation(self.runner,self.identity,self.epoch)
        for site,methods in zip(self.layers,self.methods,strict=True):
            pin=self.cache.pins['experts',site.layer]
            pin.check_live(self.cache.model,self.cache.prefix)
            scheme=site.scheme
            if self.placement is None:
                shard(site.module,self.identity['rank'],len(self.identity['tp']))
            else:
                from .service_expert_replica import describe
                table,plan,local=describe(self.runner,self.identity,site.module,site.experts,columns=self.columns)
                require(table==self.placement and layout==(local,plan),'GROUP_EP_REBOUND')
            require(gather_for(site.module) is site.comm and
                    methods==(scheme.apply_gmm1_act_quant if site.fused else scheme.apply_gmm1,
                              scheme.apply_gmm2),'GROUP_REBOUND')

    def resolve(self,name,boots):
        if self.placement is None:
            return super().resolve(name,boots)
        from .service_admission import permit
        from .service_profiles import PROFILES
        from .service_worker import check_local_variant
        target=self.targets[name]
        facts=dict(target.facts)
        ident=self.identity
        check_local_variant(self.runner,PROFILES['q4'],name,target,ident['runtime'],facts)
        facts['permit']=permit(name,facts['witness'],ident['rank'],ident['replica']['world'],boots)
        return facts,target,self.adapter


def verify_group(records,members):
    require(records and records[0]['dispatch'].get('adapter')==ADAPTER,
            'GROUP_READER_VERSION')
    verify_record(records,members)


def verify_record(records,members):
    """Shape and ownership checks, including earlier sealed audit records."""
    require(tuple(members)==(0,1) and len(records)==len(members)
            and records[0]['method'] in (METHOD,ACT_METHOD,W13_METHOD)
            and all(r['method']==records[0]['method'] and r['dispatch']==records[0]['dispatch']
                    and r['site']==records[0]['site'] for r in records)
            and all(len({r[k]for r in records})==len(records) for k in ('ticket','witness')),
            'GROUP_PARTIES')
    info=records[0]['dispatch']
    if info.get('adapter')==ADAPTER:
        require(info.get('protected_offsets')==list(OFFSETS),'GROUP_OFFSET_SCOPE')
    else:
        require('protected_offsets' not in info,'GROUP_READER_VERSION')
    if info.get('adapter') in ('w4a8_grouped.3',ADAPTER):
        require(info['readers']==grouped_readers(info['fused']), 'GROUP_READER_SET')
    else:
        # Pinned historical development receipts predate the reader table.
        require(info.get('adapter') in ('w4a8_grouped.1','w4a8_grouped.2')
                and 'readers' not in info, 'GROUP_READER_VERSION')
    if records[0]['method']==ACT_METHOD:
        require(info['adapter'] in ('w4a8_grouped.2','w4a8_grouped.3',ADAPTER)
                and info['unit'] in ('producer','borrowed_input')
                and UNITS.get(info['mode'])==info['unit']
                and info['opaque_activation_layers']==[i for i,v in enumerate(info['fused'])
                    if v and info['unit']=='producer'], 'GROUP_ACTIVATION_SCOPE')
    persistent=records[0]['method']==W13_METHOD
    if persistent:
        require(info.get('reader_kind')==KIND and info.get('domain')==DOMAIN
                and info.get('field')==FIELD and info['adapter'] in ('w4a8_grouped.3',ADAPTER)
                and info['mode']=='weight_scale' and info['unit']=='persistent_scale'
                and len(info['paths'])==1 and info['paths'][0].endswith(W13_MODULE[1:])
                and info['recovery']=='snapshot_with_readback' and not info['opaque_activation_layers'],
                'GROUP_W13_PROFILE')
    else:
        require('reader_kind' not in info and info.get('unit')!='persistent_scale','GROUP_RECIPE')
    width,extra=divmod(info['intermediate'],len(records))
    require(width>0 and not extra and info['filter']==(W13_FILTER if persistent else FILTER) and info['partial_scope'] is True
            and info['required']=='AllGather/count' and
            len(set(info['paths']))==len(info['paths'])==len(info['fused'])>0,'GROUP_PLAN')
    for index,r in enumerate(records):
        require(r['rank']==members[index] and r['tp']==list(members) and
                r['ownership']==dict(layout='intermediate_shard',first=index*width,stop=(index+1)*width,
                                     experts=[0,info['experts']]),'GROUP_OWNERSHIP')


class GroupedBinding(ProducerBinding):
    def __init__(self,runner,target,ops):
        super().__init__(runner,target,ops)
        self.adapter=getattr(target.inventory,'adapter',GroupedSession)
        if getattr(getattr(target,'scope',None),'name',None) in ROUTE_NAMES:
            self.role=CONTRACTS[target.scope.name].role

    def matches(self):
        live=self.live
        return (live is not None and live.module is self.target and bool(live.pins)
                and live.call is None and not live.active and not live.recovery_required
                and all(getattr(o,n) is h for o,n,h,_,_ in live.pins))

    def _snapshot_set(self,spec):
        return Journal(self.target,spec)

    def _persistent_lease(self):
        journal=self._journal
        require(isinstance(journal,Journal) and journal.scope is self.target.scope
                and journal.spec is self.live.spec,'GROUP_W13_LEASE')
        return journal

    def step(self,stage,stamp,name,*,operation=None,vote=None,domain=None):
        w13=name in PERSISTENT and stamp['action']=='enable'
        extra={}
        if stage=='reserved' and w13:
            require(self._journal is not None and self._journal.context==stamp
                    and self._journal.operation==operation and domain is not None,
                    'GROUP_W13_STALE')
            extra=self._journal.agree(domain)
        else:
            require(domain is None,'GROUP_W13_UNEXPECTED')
        result=super().step(stage,stamp,name,operation=operation,vote=vote)
        if stage=='drained' and w13:
            extra=self._journal.proposal()
        return dict(result,**extra)

    def _weights(self,originals=None):
        from .service_reload_evidence import bytes_of
        fields={}
        inv=self.target.inventory
        for site in inv.layers:
            for key,value,_ in inv.cache.pins['experts',site.layer].pointers:
                proof=bytes_of(value,expert_weight=key in ('w13_weight','w2_weight'))
                require(proof['nbytes']==value.untyped_storage().nbytes(),'GROUP_BACKING')
                fields[site.path+'.'+key]=proof
                if originals is not None and key==FIELD:
                    originals[site.path+'.'+key]={k:proof[k] for k in ('nbytes','sha256')}
        paths=[s.path for s in inv.layers]
        dispatch=self.target.facts['dispatch']
        extra=tuple(dispatch.get('protected_offsets',()))
        if 'placement' in dispatch:
            require(getattr(inv,'placement',None) is not None,'GROUP_EP_BINDING')
            extra=extra+('ascend_expert_map',)
        protected_keys=OFFSETS+(('ascend_expert_map',) if 'placement' in dispatch else ())
        require(extra==(protected_keys if dispatch.get('adapter')==ADAPTER else ()) and
                set(fields)=={p+'.'+k for p in paths for k in LEAVES+extra},'GROUP_FIELD_COUNT')
        protected={p+'.'+k:fields[p+'.'+k]['sha256']for p in paths for k in extra}
        # Retain comparability to six-field cold-load references, while the
        # full digest and exact clean audit also cover the protected offsets.
        core=fingerprint({k:v for k,v in fields.items() if k not in protected})
        return dict(sha256=fingerprint(fields),count=len(fields),quant_sha256=core,offsets=protected,
                    bytes=sum(x['nbytes']for x in fields.values()),rank=inv.identity['rank'],
                    ticket=self.target.scope.ticket)

def prepared_shards(rows,discovery,members,*,route_owners=None,column_name=None):
    """Shards are distinct. Match each to its own drained rank and site ticket."""
    if len(rows)!=len(members):
        return False
    if route_owners is None:
        if column_name is not None or tuple(members)!=(0,1):
            return False
    else:
        if (tuple(members)!=route_owners.members or len(members) not in (2,4)
                or set(discovery)!=set(map(str,members))):
            return False
        ordered=[discovery[str(rank)] for rank in members]
        if column_name is not None:
            from .service_expert_replica import verify_inputs
            if (column_name not in EP_ALL or len(members)!=4
                    or not all(s['dispatch'].get('column_return')=='dp_tp.1' for s in ordered)):
                return False
            verify_inputs(ordered,route_owners,column_name,layered=True)
        else:
            route_owners.expert_placement(ordered)
            if not all(s['method']==ROUTE_METHOD and s['dispatch'].get('routing_reader') for s in ordered):
                return False
        if not all(s['dispatch']['adapter']==ADAPTER and row['rank']==rank and row['boot']==boot
                for row,s,rank,boot in zip(rows,ordered,members,route_owners.boots,strict=True)):
            return False
    for row,rank in zip(rows,members):
        proof=row.get('unmodified') or {}
        site=discovery[str(rank)]
        dispatch=site['dispatch']
        protected=dispatch.get('adapter')==ADAPTER
        extras=OFFSETS+(('ascend_expert_map',) if 'placement' in dispatch else ())
        expected={p+'.'+k for p in dispatch['paths'] for k in extras} if protected else set()
        offsets=proof.get('offsets',{})
        if (not isinstance(offsets,dict) or offsets.keys()!=expected
                or any(not isinstance(v,str) or len(v)!=64 for v in offsets.values())
                or (protected and (dispatch.get('protected_offsets')!=list(OFFSETS)
                                   or len(proof.get('quant_sha256',''))!=64))):
            return False
        if (proof.get('rank')!=rank or proof.get('ticket')!=site['ticket'] or
                proof.get('count')!=len(LEAVES)*len(dispatch['paths'])+len(expected) or
                not isinstance(proof.get('bytes'),int) or proof['bytes']<=0 or
                type(proof.get('sha256')) is not str or len(proof['sha256'])!=64):
            return False
    return True

@dataclass(frozen=True)
class _RoutePolicy:
    """One selection or return edge across the boot-bound routed modules."""
    target: object
    method = 'temporary_route'

    def check_entry(self, session):
        b = session.binding
        inv = self.target.inventory
        require(b.target is self.target and inv.targets[session.name] is self.target
                and b.runner is inv.runner is session.runner and b.ops is inv.ops
                and b.adapter is inv.adapter and b.live is b.key is None
                and inv.identity['boot'] == session.plan.boot and inv.identity['rank'] == session.plan.rank
                and inv.identity['replica']['run'] == session.service, 'ROUTE_PLAN_DRIFT')

    def installed(self, session, key, operation):
        b = session.binding
        inv = self.target.inventory
        require(b.key == key and b.live.spec is CONTRACTS[session.name]
                and b.live.epoch == fingerprint([list(key),operation,inv.placement.identity])
                and b.live.inv is inv and tuple(b.live.sites)==tuple(inv.layers)
                and len(b.live.targets)==len(inv.layers)
                and all(m.routed_experts is s.module for m,s in zip(b.live.targets,inv.layers,strict=True)),
                'ROUTE_PLAN_INSTALL')

    def live(self, session):
        obj = session.binding.live
        return (obj.inv is self.target.inventory and obj.thread is obj.frame is obj.pending is None
                and not obj.recovery_required and not obj.active and obj.call is None)

    def audit(self, session, rows):
        self.check_entry(session)
        r = rows[session.binding.role.key]
        require(r['scope']==self.target.scope.ticket and r['idle_audit'] is r['bytes_verified']
                is r['restored'] is True and all(r[k]==0 for k in ('owners','leases','bindings','hooks')),
                'ROUTE_PLAN_AUDIT')
        return r

    def finish(self, session, rows):
        r=self.audit(session,rows)
        require(type(r.get('final')) is dict and type(r['final'].get('pins')) is int,
                'ROUTE_PLAN_FINAL')
        return r


def route_plan(name, binding):
    from .service_composite import BranchSpec, CompositePlan
    require(name in ROUTE_NAMES and type(binding) is GroupedBinding and not binding.measure,
            'ROUTE_PLAN_SCOPE')
    target=binding.target
    inv=target.inventory
    facts=target.facts
    spec=CONTRACTS[name]
    dispatch=facts['dispatch']
    require(not spec.persistent and binding.role==spec.role and inv.targets[name] is target
            and target.scope.name==name and target.scope.ticket==facts['ticket']
            and dispatch['layer_axis']==ROUTE_AXIS and dispatch['mode']==spec.mode
            and dispatch['recovery']=='temporary_route' and dispatch['routing_reader']==routing_reader(spec)
            and facts['role']==spec.role.key and facts['method']==ROUTE_METHOD
            and getattr(inv.adapter,'axis',None)==ROUTE_AXIS and inv.placement is not None,
            'ROUTE_PLAN_TARGET')
    sites=tuple((s.path,dispatch['routing_reader']['replacement']) for s in inv.layers)
    require([p for p,_ in sites]==dispatch['paths'] and tuple(s.layer for s in inv.layers)==tuple(dispatch['layers']),
            'ROUTE_PLAN_PATHS')
    edge=BranchSpec(spec.role.key,binding,sites,(dispatch['routing_reader']['consumer'],))
    return CompositePlan.resolve(name,inv.identity,(edge,),_RoutePolicy(target))
