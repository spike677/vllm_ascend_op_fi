"""V1 local query and replicated index-query leases on a dedicated instance.

The projection manifest owns paths and readers. An intact declared edge does
not establish that MLA read a different index or that a request changed.
"""
import torch

from .environment import fingerprint
from .service_admission import deployment, location_identity
from .service_catalogue import CONTRACTS
from .service_profiles import V41
from .service_projection_dispatch import BoundDispatch, selection
from .service_projection_events import require
from .service_qsa_prebound import (
    FILTER, NAMES as PRODUCERS, READERS, PERSISTENT, Target, Inventory as LinearInventory,
    ProducerBinding as LinearBinding, verify_layout, producer_report,
)
from .service_v41_production import V41Production
from .service_v41_rows import bind_decoder
from .service_worker import RECIPES


METHOD='V41Production'
# This development profile has capacity one. Do not infer B2 from two TP replicas.
BATCHED=PRODUCERS+READERS
NAMES=tuple(n for n in BATCHED if CONTRACTS[n].mode!='shared_int8')


def stream():
    return torch.npu.current_stream().npu_stream


class Session(V41Production):
    def __init__(self,runner,target,ops,spec,*,measure):
        inv,scope=target.inventory,target.scope
        require(inv.runner is runner and inv.ops is ops and spec is RECIPES[scope.name],
                'V41_RUNNER_CHANGED')
        dispatch=BoundDispatch(inv.cache,runner,inv.identity,inv.epoch,scope.name,
                               scope.ticket,measure=measure,target=target,current_stream=stream)
        super().__init__(dispatch,inv.links,ops,stream=stream,replay_plan=inv.replay_plan)
        if inv.batched:
            from .service_v41_rows import BatchAxis
            self.batch_axis=BatchAxis()
        self.module=target

    def detach(self):
        require(not self.dispatch.uncertain,'READER_RECOVERY_REQUIRED')
        super().detach()

    def report(self):
        return producer_report(super().report(),self.dispatch.uncertain)


def local_view(links,runner,identity):
    view=links.view(runner,identity)
    require(not view['unresolved'] and not view['upstream_unresolved'],
            'V41_BINDING '+str(view['unresolved'])[:120])
    return view


class Inventory(LinearInventory):
    adapter=Session

    def __init__(self,runner,identity,cache,ops,*,names,links):
        runtime=identity['runtime']
        require(names in (NAMES,PERSISTENT,BATCHED) and identity['profile']=='v41-tp2-ep2'
                and identity['tp']==identity['ep']==[0,1] and identity['plugin'] is False
                and identity['measure'] is False and runtime==deployment(runner)
                and runtime['runner']=='v1' and runtime['capacity']==(8 if names==BATCHED else 1)
                and identity['capacity']==runtime['capacity'] and cache.profile=='v41'
                and cache.load_format=='dummy' and cache.scope=='development_dummy'
                and links.cache is cache and links.rank==identity['rank'],'V41_LOCAL_PROFILE')
        self.batched=names==BATCHED
        self.runner,self.identity,self.cache,self.ops=runner,identity,cache,ops
        self.epoch=identity['boot']
        self.links=links
        self.targets={}
        self.site=cache.prefix+'.*.self_attn.*'
        view=local_view(links,runner,identity)
        self.links_sha=view['links_sha256']
        cfg=cache.geometry
        self.replay_plan=bind_decoder(runner,cfg)
        self.replay=getattr(runner,'decoder_replay',None)
        layers=list(range(cfg['num_hidden_layers']))
        indices=cfg['index_source_layer_ids']
        expected={('query',i) for i in layers}|{('index_query',i) for i in indices}
        require([x['layer_idx'] for x in view['layers']]==layers and indices,'V41_TARGET_COVERAGE')
        geometry=dict(layers=layers,indices=indices,heads=cfg['num_attention_heads'],
                      dim=cfg['head_dim'],index_heads=cfg['index_n_heads'],
                      index_dim=cfg['index_head_dim'],input=cfg['q_lora_rank'])
        readers=[]
        owners=[]
        for row in view['layers']:
            i=row['layer_idx']
            heads=row['local_heads']
            entry={k:v for k,v in row.items() if k not in ('local_heads','index_partition')}
            owners.append(dict(layer=i,main=heads,index=row['index_partition']))
            for role in (('query','index_query') if i in indices else ('query',)):
                pin=cache.pins[role,i]
                module=pin.methods[0]
                scheme=pin.methods[4]
                require(type(scheme).__name__==V41.method and scheme.act_quant_type==torch.int8
                        and cache.aliases[role,i]=={(role,i)},'V41_DYNAMIC_OWNER')
                width=((heads[1]-heads[0])*geometry['dim'] if role=='query' else
                       geometry['index_heads']*geometry['index_dim'])
                verify_layout(module,(geometry['input'],width),ops.get_npu_format,profile=V41)
                if role=='index_query':
                    entry['index_weight']=pin.path
            readers.append(entry)
        for name in names:
            scope=selection(cache,runner,identity,self.epoch,name,module_glob=FILTER['module_glob'])
            require(CONTRACTS[name].persistent==(names==PERSISTENT) and not scope.separate
                    and len(scope.physical)==len(expected)
                    and {(r,i) for _,group in scope.physical for r,i,_ in group}==expected,
                    'V41_PHYSICAL_CLOSURE')
            dispatch=dict(manifest=cache.digest,selection=scope.selection,variant=scope.version,
                          geometry=geometry,filter=FILTER,readers=readers,sharing=cache.links,
                          partial_scope=True,artifact=cache.scope,replay=self.replay_plan)
            if self.batched:
                dispatch['batch_axis']='v1_request_suffix.1'
            if names==PERSISTENT:
                from .service_projection_snapshots import STRATEGY
                dispatch['recovery']=STRATEGY
            args=dict(ticket=scope.ticket,dispatch=dispatch,links=self.links_sha)
            facts=dict(site=self.site,role='projection',method=METHOD,dispatch=dispatch,
                       tp=identity['tp'],ep=identity['ep'],rank=identity['rank'],
                       ownership=owners,ticket=scope.ticket,
                       witness=location_identity(identity,self.site,METHOD,owners,args))
            self.targets[name]=Target(self,scope,facts)

    def current(self,scope):
        self.cache.check_generation(self.runner,self.identity,self.epoch)
        require(getattr(self.runner,'decoder_replay',None) is self.replay,'V41_REPLAY_DRIFT')
        if self.replay is not None:
            from .service_moe import expert_domain
            start,_,replay=expert_domain(self.runner)
            require(replay is self.replay and start==self.replay_plan['start']
                    and replay.window==self.replay_plan['window'],'V41_REPLAY_OWNER')
        live=local_view(self.links,self.runner,self.identity)
        require(live['links_sha256']==self.links_sha,'V41_LINK_DRIFT')
        for _,owners in scope.physical:
            for role,i,_ in owners:
                self.cache.pins[role,i].check_live(self.cache.model,self.cache.prefix)


class ProducerBinding(LinearBinding):
    replica_role='index_query'

    def __init__(self,runner,target,ops):
        super().__init__(runner,target,ops)
        self.adapter=Session


def verify_group(rows,members):
    """Verify ordered ownership separately from the unanimous logical selection."""
    require(len(rows)==len(members)>1 and all(type(m) is int for m in members)
            and len(set(members))==len(members),'V41_GROUP')
    common=rows[0]['dispatch']
    require(len({r['ticket'] for r in rows})==len({r['witness'] for r in rows})==len(members)
            and all(r['method']==METHOD and r['dispatch']==common and r['site']==rows[0]['site']
                    for r in rows) and common['filter']==FILTER and common['partial_scope'] is True
            and common['artifact']=='development_dummy','V41_GROUP_SELECTION')
    cfg=common['geometry']
    layers,indices=cfg['layers'],cfg['indices']
    require(cfg['heads']%len(members)==0 and cfg['heads']>0 and cfg['index_heads']>0
            and layers and layers==list(range(len(layers))) and indices
            and [r['layer_idx'] for r in common['readers']]==layers
            and [r['layer_idx'] for r in common['readers'] if r['is_index_source']]==indices
            and all(('index_weight' in r)==r['is_index_source'] for r in common['readers']),
            'V41_GROUP_READERS')
    width=cfg['heads']//len(members)
    for pos,(row,rank) in enumerate(zip(rows,members,strict=True)):
        require(type(row['rank']) is int and row['rank']==rank
                and row['tp']==row['ep']==list(members),'V41_GROUP_ORDER')
        required=[dict(layer=i,main=[pos*width,(pos+1)*width],
                       index=dict(layout='replicated',heads=[0,cfg['index_heads']])
                       if i in indices else None) for i in layers]
        require(fingerprint(row['ownership'])==fingerprint(required),'V41_GROUP_SHARD')
