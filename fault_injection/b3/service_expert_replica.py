"""Owner placement for two engine groups, and the local AllGather adapter.

Selection is explicit and unchanged by capacity. The expected table is a
constraint. Every replica reports its own observed map for reconciliation.
"""
from .environment import fingerprint
from .service_admission import deployment, identify
from .service_expert_ownership import Placement, local_experts
from .service_expert_w13 import WHOLE
from .service_profiles import Q4
from .service_projection import require


def whole_expert(group,cfg):
    """Observe a layer's topology independently of its communication choice.

    EP can replace the expert-internal TP group. Its size is therefore
    not a substitute for the service TP width. The controller checks the
    other half of each DP column and both complete TP lists.
    """
    from .service_expert_ownership import natural
    ep,tp,dp,world=(tuple(group[k]) for k in ('ep','tp','dp','world'))
    rank,engine=group['rank'],group['engine']
    require(all(map(natural,ep+tp+dp+world+(rank,engine,group['worker_rank'])))
            and engine<len(dp)==2 and dp[engine]==rank and rank in tp
            and len(set(tp))==len(tp) and len(set(dp))==len(dp)
            and set(tp)&set(dp)=={rank} and set(tp+dp)<=set(ep)
            and len(world)==len(ep)==len(set(ep))==len(tp)*len(dp)
            and set(world)==set(ep),'EP_SERVICE_GROUP')
    require(all(natural(getattr(cfg,k,None)) for k in ('ep_size','ep_rank','dp_size','dp_rank',
            'tp_size','tp_rank')) and cfg.ep_size==len(ep) and cfg.ep_rank==ep.index(rank)
            and cfg.dp_size==len(dp) and cfg.dp_rank==engine
            and cfg.tp_size==1 and cfg.tp_rank==0,'EP_LAYER_GROUP')
    sp=getattr(cfg,'is_sequence_parallel',None)
    width=getattr(cfg,'sp_size',None)
    require(width is None or natural(width) and width>0,'EP_SP_WIDTH')
    return dict(service_tp=list(tp),source_dp=list(dp),expert_tp=cfg.tp_size,
                expert_tp_rank=cfg.tp_rank,ep_rank=cfg.ep_rank,ep_size=cfg.ep_size,
                sp=sp if type(sp) is bool else None,sp_size=width)


def validate(runner,identity,*,columns=False):
    """A column reader is independent of the two-Worker trial protocol."""
    c=deployment(runner)
    g=identity['replica']
    rank=identity['rank']
    require(type(columns) is bool and identity['profile']==g['profile']=='q4' and identify(runner) is Q4
            and c==identity['runtime'] and c['tp_size']==(2 if columns else 1)
            and c['pp']==c['dcp']==c['pcp']==1
            and c['dp']==2 and c['ep_enabled'] and c['runner']=='v2' and c['eager']
            and not any(c[key] for key in ('dbo','external_kv','lora','speculative'))
            and callable(runner.execute_model)
            and g['tp']==identity['tp'] and g['ep']==identity['ep']
            and g['rank']==rank and g['engine'] in (0,1) and len(g['dp'])==2
            and g['dp'][g['engine']]==rank and g['run'],'GROUP_EP_PROFILE')
    if columns:
        from .service_expert_ownership import natural
        tp,dp,ep,world=(tuple(g[k]) for k in ('tp','dp','ep','world'))
        require(all(map(natural,tp+dp+ep+world+(rank,g['engine'],g['worker_rank'])))
                and len(tp)==len(set(tp))==len(set(dp))==2 and set(tp)&set(dp)=={rank}
                and len(world)==len(ep)==len(set(ep))==4 and set(world)==set(ep)
                and set(tp+dp)<=set(ep) and c['prefix'] is identity['prefix'] is True
                and c['eager'] is identity['eager'] is True and c['ep_enabled'] is True
                and type(c['asynchronous']) is bool and c['asynchronous'] is identity['async_scheduling']
                and natural(identity['capacity']) and c['capacity']==identity['capacity']>0,
                'GROUP_EP_COLUMNS')
    else:
        require(g['tp']==[rank] and set(g['world'])==set(g['ep'])==set(g['dp'])
                and g['world']==[0,1] and len(g['ep'])==2,'GROUP_EP_PROFILE')
    return g


def describe(runner,identity,module,experts,*,columns=False):
    group=validate(runner,identity,columns=columns)
    rank=identity['rank']
    ep=group['ep']
    mine=ep.index(rank)
    cfg=module.moe_config
    topology=whole_expert(group,cfg)
    if columns:
        require(topology['sp'] is False and cfg.num_experts==experts
                and tuple(cfg.dp_group.ranks)==tuple(group['dp'])
                and not getattr(module,'dynamic_eplb',False)
                and getattr(module.router,'eplb_state',None) is None,'GROUP_EP_COLUMN_MAP')
    require(cfg.tp_rank==0 and cfg.tp_size==cfg.sp_size==cfg.pcp_size==1
            and cfg.dp_size==2 and cfg.ep_size==len(ep) and cfg.ep_rank==mine
            and cfg.dp_rank==group['engine'] and not cfg.is_sequence_parallel
            and not module.global_redundant_expert_num and not module.apply_router_weight_on_input
            and not getattr(module,'mix_placement',False)
            and getattr(module,'log2phy',None) is None,'GROUP_EP_TOPOLOGY')
    epoch=fingerprint(dict(run=group['run'],ep=ep,policy='dense-static',count=experts))
    table=Placement.contiguous(epoch=epoch,members=ep,experts=experts)
    mapping=module.ascend_expert_map
    slots=cfg.num_local_experts
    require(mapping is not None and tuple(mapping.shape)==(experts,)
            and slots==len(table.slots[mine]),'GROUP_EP_MAP')
    observed=mapping.detach().cpu().tolist()
    require(local_experts(observed,experts,slots)==table.slots[mine],'GROUP_EP_OBJECT')
    plan=dict(epoch=epoch,service=group['run'],ep=ep,slots=list(map(list,table.slots)),
              physical_to_logical=list(table.physical_to_logical),logical_count=experts)
    record=dict(layout='whole_expert',split_intermediate=False,epoch=epoch,ep=ep,
                placement=table.identity,mapping=observed,slots=slots,rank=rank,
                boot=identity['boot'])
    return table,plan,record


def verify(records,owners):
    from .service_expert_binding import ADAPTER,W13_FILTER,W13_METHOD,W13_MODULE,PERSISTENT
    from .service_expert_storage import OFFSETS
    from .service_expert_w13 import KIND,FIELD,ownership
    from .service_catalogue import CONTRACTS
    from .service_reader_bindings import grouped_readers
    table=owners.expert_placement(records)
    info=records[0]['dispatch']
    require(ownership(info,owners.members) is not None and info['adapter']==ADAPTER
            and info['required']=='AllGather/count' and info['domain']==WHOLE
            and info['field']==FIELD and info['reader_kind']==KIND and info['mode']=='weight_scale'
            and info['filter']==W13_FILTER and info['partial_scope'] is True
            and info['recovery']=='snapshot_with_readback' and info['unit']=='persistent_scale'
            and info['variant']==CONTRACTS[PERSISTENT[0]].version
            and len(info['paths'])==len(info['fused'])==1 and info['paths'][0].endswith(W13_MODULE[1:])
            and info['readers']==grouped_readers(info['fused']) and info['protected_offsets']==list(OFFSETS)
            and not info['opaque_activation_layers'] and info['map_element_bytes'] in (4,8)
            and all(x['method']==W13_METHOD and x['dispatch']==info and x['site']==records[0]['site']
                    for x in records)
            and all(len({r[k] for r in records})==len(records) for k in ('ticket','witness')),
            'GROUP_EP_SELECTION')
    return table


def verify_inputs(records,owners,name,*,layered=False):
    from .service_expert_binding import ADAPTER,EP_FILTER,EP_INPUTS,EP_SHARED,W13_MODULE,ACT_METHOD,METHOD,W13_LAYER,FILTER
    from .service_expert_storage import OFFSETS
    from .service_catalogue import CONTRACTS
    from .service_projection_plan import UNITS
    from .service_reader_bindings import grouped_readers
    table=owners.expert_placement(records)
    from .service_expert_binding import ROUTE_NAMES, ROUTE_METHOD, ROUTE_AXIS, routing_reader
    routing=name in ROUTE_NAMES
    require(name in EP_INPUTS+EP_SHARED or routing,'EP_INPUT_NAME')
    spec=CONTRACTS[name]
    info=records[0]['dispatch']
    if routing:
        require(info.get('routing_reader')==routing_reader(spec) and
                all(s['role']==spec.role.key for s in records),'EP_ROUTE_ROLE')
        unit='route_score' if spec.mode=='router_round' else 'merge_probability'
        method=ROUTE_METHOD
    else:
        require('routing_reader' not in info,'EP_ROUTE_ROLE')
        unit=UNITS[spec.mode]
        method=METHOD if unit=='consumer_scale' else ACT_METHOD
    site=records[0]['site']
    layers=[W13_LAYER]
    if layered:
        layers=info['layers']
        require(len(layers)>1 and layers==list(range(len(layers)))
                and all(type(i) is int for i in layers)
                and info.get('layer_axis')==(ROUTE_AXIS if routing else 'ep_stack.1')
                and site.endswith('.'+FILTER['module_glob'])
                and info['paths']==[site.replace('*.',str(i)+'.') for i in layers],
                'EP_STACK_TARGETS')
    else:
        require('layer_axis' not in info and len(info['paths'])==1 and site.endswith('.'+W13_MODULE)
                and site.replace('*.', '')==info['paths'][0], 'EP_LOCAL_TARGET')
    require(info['adapter']==ADAPTER and info['required']=='AllGather/count'
            and info['domain']=='allgather_source_to_local_slot.1'
            and info['filter']==(FILTER if layered else EP_FILTER) and info['partial_scope'] is True
            and info['recovery']==('temporary_route' if routing else 'temporary_packet') and not spec.persistent
            and info.get('scale_domain')==('source_engine_valid_batch.1' if name in EP_SHARED else None)
            and info['unit']==unit and info['mode']==spec.mode and info['variant']==spec.version
            and info['fused']==[True]*len(layers) and info['map_element_bytes'] in (4,8)
            and info['readers']==grouped_readers(info['fused']) and info['protected_offsets']==list(OFFSETS)
            and info['opaque_activation_layers']==(layers if unit=='producer' else [])
            and all(x['method']==method and x['dispatch']==info and x['site']==site for x in records)
            and all(len({r[k] for r in records})==len(records) for k in ('ticket','witness')),
            'GROUP_EP_INPUT_SELECTION')
    return table