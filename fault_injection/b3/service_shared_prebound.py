"""Dedicated V1 shared FFN leases. The routed FFN has a distinct dispatch domain."""
from collections import Counter
import threading

import torch

from .environment import fingerprint
from .service_admission import deployment, location_identity
from .service_catalogue import CONTRACTS
from .service_gate import A8
from .service_profiles import V41
from .service_projection_dispatch import BoundDispatch, selection
from .service_projection_events import require
from .service_projection_snapshots import STRATEGY
from .service_qsa_prebound import (
    Inventory as LinearInventory, PERSISTENT, ProducerBinding as LinearBinding,
    Target, producer_report, verify_layout,
)
from .service_shared_projection import Pair
from .service_shared_reference import SharedReaders
from .service_v41_rows import bind_decoder
from .service_worker import RECIPES

METHOD='SharedIntegerFFN'
FILTER={'module_glob':'*.mlp.shared_experts.*'}
ROLES=('shared_gate_up','shared_down')


def partition(rank,width):
    interval=[rank*width,(rank+1)*width]
    return dict(gate=interval,up=interval,down_input=interval,down_scale='replicated')


def current_pair(cache,index,pair,control,expert,identity):
    layer=cache.model.get_submodule(f'{cache.prefix}.{index}')
    require(layer.mlp.experts is expert and expert.ascend_shared_experts is control
            and control.layer is layer.mlp.shared_experts and control.moe_config is expert.moe_config,
            'SHARED_LAYER_DRIFT')
    actual=Pair.bind(index,control,identity['rank'],identity['tp'])
    require(actual.mode==pair.mode=='TENSOR_PARALLEL' and actual.member==pair.member
            and pair.gate is actual.gate and pair.down is actual.down,'SHARED_METHOD_DRIFT')
    for role,mod in zip(ROLES,(pair.gate,pair.down),strict=True):
        key=role,index
        pin=cache.pins[key]
        require(cache.aliases[key]=={key} and pin.methods[0] is mod,'SHARED_STORAGE')
        pin.check_live(cache.model,cache.prefix)


class Session(SharedReaders):
    """Observe actual gate, fused activation, down, reduction and first addition."""
    def __init__(self,runner,target,ops,spec,*,measure):
        inv=target.inventory
        scope=target.scope
        require(not measure and runner is inv.runner and ops is inv.ops and spec is RECIPES[scope.name],
                'SHARED_SESSION_IDENTITY')
        super().__init__(inv,None)
        self.module=target
        self.spec=spec
        self.persistent=None
        self.scope=None
        self.dispatch=BoundDispatch(inv.cache,runner,inv.identity,inv.epoch,scope.name,scope.ticket,target=target)
        self.pairs,self.experts,self.controls=inv.links
        self.routes=Counter()
        self.counts=Counter()
        self.first={}

    def check_lease(self,module):
        path=self.dispatch.paths[id(module)]
        self.persistent.reader(path,module)

    def attach(self):
        require(self.persistent is self.dispatch.lease and self.persistent.active
                and not self.pins and not self.counts,'SHARED_INSTALL')
        try:
            self._bind(self.runner,'execute_model',self.execute)
            self.stage()
        except Exception:
            self.detach()
            raise

    def execute(self,base,scheduler_output,*args,**kw):
        if not scheduler_output.total_num_scheduled_tokens:
            return base(scheduler_output,*args,**kw)
        require(self.thread is None,'SHARED_CONCURRENT_FORWARD')
        self.thread=threading.get_ident()
        try:
            self.check(self.inv.current,self.dispatch.scope)
            result=base(scheduler_output,*args,**kw)
            self.check(self.commit_step)
            return result
        finally:
            self.thread=self.logical=self.frame=self.input=self.pending=None
            self.rows.clear()
            self.records.clear()

    def commit_step(self):
        require(self.frame is not None and self.pending is None and self.logical is None
                and [r['logical'] for r in self.records]==list(self.pairs),'SHARED_SEQUENCE')
        d=self.dispatch
        for r in self.records:
            require(r['mode']=='TENSOR_PARALLEL' and r['consumed']
                    and 0<r['valid']==r['rows']==r['executed'] and r['start']==0,'SHARED_ROW_COUNT')
            pair=self.pairs[r['physical']]
            name=f"{r['logical']}/{pair.layer}/{r['mapping']}"
            self.routes[name]+=1
            self.counts[name]+=r['valid']
            self.first.setdefault(name,r)
            for mod in (pair.gate,pair.down):
                path=d.paths[id(mod)]
                d.reads[path]+=1
                d.valid[path]+=r['valid']
                d.rows[path]+=r['executed']
                d.events.update(readers=1,persistent_reads=1,persistent_rows=r['valid'],
                                valid_rows_read=r['valid'])
            d.events.update(gate_activations=1,joins=1)
        d.events['steps']+=1

    def report(self):
        d=self.dispatch
        data=d.report()
        data['events']['failed']=int(self.failure is not None)
        data.update(shared_calls=dict(self.routes),shared_rows=dict(self.counts),
                    first_shared=self.first,axis=self.rows.report(),first_failure=self.failure,
                    pins=len(self.pins),idle=not self.pins and self.thread is None and self.frame is None,
                    open_step=self.thread is not None)
        return producer_report(data,False)


class ProducerBinding(LinearBinding):
    replica_role='shared_down'
    replica_field='down_scale_sha256'

    def __init__(self,runner,target,ops):
        super().__init__(runner,target,ops)
        self.adapter=Session

    def _replica(self,role,label):
        return role==self.replica_role and label in ('weight_scale','weight_scale_fp32')


class Inventory(LinearInventory):
    adapter=Session
    cohort=PERSISTENT
    batched=False

    def __init__(self,runner,identity,cache,ops,*,names,links):
        runtime=identity['runtime']
        require(names==self.cohort and identity['profile']=='v41-tp2-ep2'
                and identity['tp']==identity['ep']==[0,1] and identity['plugin'] is False
                and identity['measure'] is False and runtime==deployment(runner)
                and runtime['runner']=='v1' and runtime['capacity']==(8 if self.batched else 1)
                and identity['capacity']==runtime['capacity'] and cache.profile=='v41'
                and cache.load_format=='dummy' and cache.scope=='development_dummy'
                and links.cache is cache and links.rank==identity['rank'],'SHARED_LOCAL_PROFILE')
        self.runner,self.identity,self.cache,self.ops=runner,identity,cache,ops
        self.epoch=identity['boot']
        self.site=cache.prefix+'.'+FILTER['module_glob']
        self.replay_plan=bind_decoder(runner,cache.geometry)
        self.replay=getattr(runner,'decoder_replay',None)
        view=SharedReaders(self,None)
        view.resolve_layers()
        self.links=view.pairs,view.experts,view.controls
        cfg=runner.vllm_config.model_config.hf_text_config
        width=cfg.moe_intermediate_size*cache.geometry['n_shared_experts']
        hidden=cache.geometry['hidden_size']
        self.geometry=dict(hidden=hidden,width=width,layers=list(view.pairs))
        tp=identity['tp']
        self.targets={}
        owners=[]
        readers=[]
        for i,pair in view.pairs.items():
            current_pair(cache,i,pair,view.controls[i],view.experts[i],identity)
            local=pair.down.weight.shape[0]
            require(local*len(tp)==width,'SHARED_PARTITION_SIZE')
            for role,module,shape in zip(ROLES,(pair.gate,pair.down),
                                         ((hidden,local*2),(local,hidden)),strict=True):
                pin=cache.pins[role,i]
                require(type(pin.methods[4]).__name__==V41.method
                        and pin.methods[4].act_quant_type==torch.int8
                        and module.weight_scale_fp32.dtype==torch.float32
                        and module.weight_scale_fp32.shape==module.weight_scale.shape,
                        'SHARED_FIELD_BINDING')
                verify_layout(module,shape,ops.get_npu_format,profile=V41)
            owners.append(dict(layer=i,**partition(pair.member,local)))
            readers.append(dict(layer=i,gate=cache.pins[ROLES[0],i].path,down=cache.pins[ROLES[1],i].path,
                                mode=pair.mode,method=A8,activation='npu_dequant_swiglu_quant',
                                join='torch._foreach_add[0][0]'))
        for name in names:
            temporary=self.cohort!=PERSISTENT
            scope=selection(cache,runner,identity,self.epoch,name,shared_inputs=temporary,**FILTER)
            expected={(r,i) for r in ROLES for i in view.pairs}
            require(CONTRACTS[name].persistent is (not temporary) and len(scope.physical)==len(expected)
                    and {(r,i) for _,owners_ in scope.physical for r,i,_ in owners_}==expected,
                    'SHARED_SCOPE')
            dispatch=dict(manifest=cache.digest,selection=scope.selection,variant=scope.version,
                          geometry=self.geometry,filter=FILTER,readers=readers,reader_kind='shared_a8_tp',
                          partial_scope=True,artifact=cache.scope,replay=self.replay_plan,recovery=STRATEGY)
            if temporary:
                dispatch.update(input_contract(name,batched=self.batched))
            args=dict(ticket=scope.ticket,dispatch=dispatch)
            facts=dict(site=self.site,role='projection',method=METHOD,dispatch=dispatch,
                       tp=tp,ep=identity['ep'],rank=identity['rank'],ownership=owners,ticket=scope.ticket,
                       witness=location_identity(identity,self.site,METHOD,owners,args))
            self.targets[name]=Target(self,scope,facts)

    def current(self,scope):
        self.cache.check_generation(self.runner,self.identity,self.epoch)
        cfg=self.runner.vllm_config.model_config.hf_text_config
        require(cfg.moe_intermediate_size*cfg.n_shared_experts==self.geometry['width']
                and self.targets[scope.name].scope is scope
                and getattr(self.runner,'decoder_replay',None) is self.replay,'SHARED_CONFIG_DRIFT')
        if self.replay is not None:
            from .service_moe import expert_domain
            start,_,active=expert_domain(self.runner)
            require(active is self.replay and start==self.replay_plan['start']
                    and active.window==self.replay_plan['window'],'SHARED_REPLAY_DRIFT')
        pairs,experts,controls=self.links
        for i,pair in pairs.items():
            current_pair(self.cache,i,pair,controls[i],experts[i],self.identity)


def input_contract(name,*,batched=False):
    from .service_v41_prebound import BATCHED, NAMES
    require(name in (BATCHED if batched else NAMES),'SHARED_INPUT_VARIANT')
    mode=CONTRACTS[name].mode
    result=dict(temporary=name,affected=['gate','down'] if mode in ('previous','transfer') else ['gate'],
                recovery='restore_borrowed_codes' if mode=='previous' else 'release_private')
    if batched:
        result['batch_axis']='v1_shared_suffix.1'
    return result


def verify_group(rows,members,*,inputs=False):
    require(len(rows)==len(members)>1 and all(type(i) is int for i in members)
            and len(set(members))==len(members),'SHARED_MEMBERS')
    dispatch=rows[0]['dispatch']
    cfg=dispatch['geometry']
    layers=cfg['layers']
    readers=dispatch['readers']
    if inputs:
        expected=input_contract(dispatch['temporary'],batched='batch_axis' in dispatch)
        require(all(dispatch[k]==v for k,v in expected.items()),'SHARED_INPUT_MODE')
    else:
        require('temporary' not in dispatch and 'batch_axis' not in dispatch and dispatch['recovery']==STRATEGY,'SHARED_RECOVERY')
    require(dispatch['reader_kind']=='shared_a8_tp' and dispatch['filter']==FILTER
            and dispatch['partial_scope'] is True
            and dispatch['artifact']=='development_dummy'
            and layers and layers==list(range(len(layers)))==[r['layer'] for r in readers]
            and cfg['width']>0 and not cfg['width']%len(members) and cfg['hidden']>0
            and len({r['ticket'] for r in rows})==len({r['witness'] for r in rows})==len(members),
            'SHARED_GROUP_SELECTION')
    site=rows[0]['site']
    suffix='.'+FILTER['module_glob']
    require(site.endswith(suffix),'SHARED_SITE')
    prefix=site.removesuffix(suffix)
    for i,row in enumerate(readers):
        expected=prefix+f'.{i}.mlp.shared_experts.'
        require(row==dict(layer=i,gate=expected+'gate_up_proj',down=expected+'down_proj',
                          mode='TENSOR_PARALLEL',method=A8,activation='npu_dequant_swiglu_quant',
                          join='torch._foreach_add[0][0]'),'SHARED_PATH')
    width=cfg['width']//len(members)
    for pos,(rank,row) in enumerate(zip(members,rows,strict=True)):
        expected=[dict(layer=i,**partition(pos,width)) for i in layers]
        require(row['rank']==rank and row['tp']==row['ep']==list(members)
                and row['site']==site and row['method']==METHOD and row['dispatch']==dispatch
                and fingerprint(row['ownership'])==fingerprint(expected),'SHARED_GROUP_SHARD')
