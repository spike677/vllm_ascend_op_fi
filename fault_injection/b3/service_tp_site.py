"""Row 38. Match the proven ordinary TP SUM and its local output projection."""
from functools import lru_cache
import hashlib
import inspect
from pathlib import Path

from .service_tp_trace import check as require
from .service_admission import identify, location_identity, runner_api
from .service_profiles import Q4, V41, replica_shape

# Reviewed on qtp61 and vtp61. The source of a bound callable matters: a
# communicator subclass can inherit the base method, or delegate to it.
SOURCES = {
    'q4': dict(
        projection='41dcfe193e562b4b2f93b2f93ea14e6d396322a93ee71281c7b0f583d9f4179f',
        reader='ab26d8f3c0a3bdc68358ff683c7a84f090320118698324e259f8bf0322487c24',
        group='1d963c4d94126e4e1ecb42585af20f320650b8692a0c491a426e683f3e2f192e',
        linear='6cc82934522e4d3ebb62fcf2ce8281e0e9d1a0c0c1a1a9a628b599a325f6c58b',
        base='396ed5e6bedf9ded2b5737923708ff6bee84e9a5fa5aa625e2ef279b3085a7d8',
        transport='3601589d5568683831d2539db1113b7d4a7ca517af509f0ea752d48134528547'),
    'v41': dict(
        projection='ec7fc82f7ea36e4c1b5cad8ddc4d0d47d52646bf755f50126c4055558fb351d0',
        reader='3575e46a01ab20d839aa7ac1272307dde89802a7e722b7dd55b35e8d2dad03b1',
        group='0e47cff9a89717183bdce6403f0454961848247f51306a0f1dfbe3d6e1b93336',
        linear='28a0e5ec9ac35a82fa3d9a95e0e45fc6f7e0bbaf32e968d5cc5a007a7beb5b44',
        base='e50d348c1818cd3ef4fc6451ccbcd23ee269226b6ef71dac705c48c7dac85715',
        transport='90aaa39c4d53caecb5493ba00a45d953e89992cff5d2d5996388781aa302d5a8'),
}
DIST = '31155344233ae77360a630bbeacf1b43cfa18f1923cf2103cd5b3142db39ec5c'


@lru_cache(maxsize=32)
def _digest(path, dev, inode, size, modified, changed):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source(fn):
    path = Path(inspect.unwrap(fn).__code__.co_filename).resolve(strict=True)
    s = path.stat()
    return _digest(path,s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)


def projection_objects(layer, impl, q4):
    attention = layer.self_attn
    if q4:
        require(attention.impl is impl and attention is not impl, 'TP_QSA_OWNER')
        return attention, attention.o_proj
    require(attention.v41_impl is impl, 'TP_DSA_OWNER')
    projector = attention.dsa_attn.dsa_attn.impl
    require(projector.wo_b is attention.wo_b, 'TP_WOB')
    return projector, attention.wo_b


def local_objects(runner, q4, target=None):
    from .service_destination_site import owners
    path, layer, impl, reader = (owners(runner,q4,target.rsplit('.',1)[0]) if target
                                  else owners(runner,q4))
    projection, linear = projection_objects(layer, impl, q4)
    site = path + ('.self_attn.o_proj' if q4 else '.self_attn.wo_b')
    require((not target or target==site) and runner.model.get_submodule(site) is linear, 'TP_PROJECTION_PATH')
    return site, layer, projection, linear, reader


def ordered_projection(identity, model):
    """Admit a discovery topology only. Never infer TP from world/EP labels."""
    tp = identity['tp']
    width = len(tp)
    cfg = identity['runtime']
    rank = identity['rank']
    require(type(tp) is list and type(rank) is int and rank in tp and len(set(tp)) == width
            and all(type(r) is int and r >= 0 for r in tp)
            and type(cfg['tp_size']) is int and cfg['tp_size'] == width, 'TP_MEMBERS')
    require(width > 1, 'TP1_NO_BUSINESS_SUM')
    if 'replica' not in identity:
        require(type(cfg['dp']) is int and cfg['dp'] >= 1, 'TP_DEDICATED_ONLY')
        return width
    r = identity['replica']
    eng = r['engine']
    n = cfg['dp']
    require(type(n) is int and n > 0 and replica_shape(model, width)
            and identity['profile'] == r['profile'] == model and type(eng) is int and 0 <= eng < n
            and r['rank'] == rank and r['tp'] == tp and r['ep'] == identity['ep']
            and len(set(r['world'])) == len(r['world']) == n * width
            and (set(r['ep']) == set(r['world']) and len(r['ep']) == n*width
                 if cfg['ep_enabled'] else r['ep'] is None)
            and set(tp) <= set(r['world']) and len(set(r['dp'])) == len(r['dp']) == n
            and r['dp'][eng] == rank and set(tp).intersection(r['dp']) == {rank}
            and set(r['dp']) <= set(r['world']), 'TP_REPLICA_MEMBERS')
    return width


def transport(group):
    """Resolve a quantized transport only when installed on this TP group."""
    from .bindings.a5_comm import route
    selected = route(group)
    require(selected is not None or getattr(group.device_communicator,'quantized_ar',None) is None,
            'TP_QUANTIZED_DISPATCH_UNPROVEN')
    return selected


def ordinary_projection(layer, module, comm, q4, width, ordinal, group):
    """A row-parallel producer and reader shared by plain and A5 transports."""
    sp = getattr(layer, 'use_hc_sequence_parallel' if q4 else 'use_sequence_parallel', None)
    require(sp is False, 'TP_SEQUENCE_PARALLEL_OR_UNKNOWN')
    require(comm is group.device_communicator, 'TP_ORDERED_GROUP')
    require(type(module.tp_size) is type(module.tp_rank) is int and module.tp_size == width
            and module.tp_rank == ordinal and module.input_is_parallel
            and module.reduce_results and module.bias is None and module.custom_op is None,
            'TP_NOT_ORDINARY')
    return transport(group)


def expected_sources(model, projection=None):
    result = dict(SOURCES[model])
    if model == 'q4' and projection is not None:
        # Both reviewed QSA files have the same o_proj -> HC path. This
        # does not certify their different index projection dispatches.
        from .service_qsa_input import PATHS
        if projection in PATHS:
            result['projection'] = projection
    # The 0.32 V4.1 communicator inherits the reviewed implementation.
    # A subclass override (including patched 0.34) needs its own source review.
    if model == 'v41':
        result['transport'] = result['base']
    return result


def interface(model):
    return dict(projection='forward' if model=='q4' else '_forward_o_proj',
                reader='prev_block_output' if model=='q4' else 'x',linear='forward',
                group='all_reduce',transport='all_reduce',dist='synchronous_sum')


def _contract(methods,model,evidence):
    from .service_text import _call
    for kind in ('group','transport','linear'):
        _call(methods[kind],'input_')
    _call(methods['base'],'self','input_')
    if model=='q4':
        _call(methods['projection'],'positions','hidden_states')
    for method in ('reader','projection','dist'):
        require(not inspect.iscoroutinefunction(methods[method]),'TP_SYNC_METHOD')
    reader=interface(model)['reader']
    require(reader in inspect.signature(methods['reader']).parameters,'TP_READER_INTERFACE')
    target=inspect.unwrap(methods['dist'])
    require(hasattr(target,'__code__') and {'tensor','group','op','async_op'}<=
            set(inspect.signature(target).parameters),'TP_TRACE_INTERFACE')
    refs=dict(expected_sources(model),dist=DIST)
    for name,fn in methods.items():
        key='tp.'+name
        if key not in evidence['measured']:
            try:
                value=source(fn)
            except (OSError,TypeError,AttributeError,ValueError):
                value=None
            evidence['measured'][key]=value
            if name=='projection' and model=='q4':
                from .service_qsa_input import PATHS
                if value in PATHS:
                    continue
            if value!=refs[name]:
                evidence['unverified'].append(key)


def candidate(runner, identity, spec):
    evidence=dict(measured={},unverified=[])
    # Native manifests carry both the measured replica and the declared role.
    # The all-layer inventory below is discovery-only and has no live adapter.
    if 'roles' in identity or 'replica' not in identity or identity['profile']!='q4':
        paths=identity.get('roles',{}).get(spec.role.key,{}).get('paths')
        point,target,adapter=_point(runner,identity,spec,paths[0] if paths else None,evidence)
        return dict(point,upstream=evidence),target,adapter
    from . import service_layer_roles as roles
    ordered_projection(identity,'q4')
    cfg=runner.vllm_config.model_config.hf_text_config
    _,kinds=roles.text_axis(runner,'q4')
    review=roles.axis_review('q4',cfg.model_type,kinds)
    paths=roles.paths('q4',spec.role,kinds)
    targets=[]
    rows=[]
    used=set()
    for path in paths:
        point,obj,_=_point(runner,identity,spec,path,evidence)
        _,_,proj,linear,reader=local_objects(runner,True,path)
        for item in (proj,linear,reader):
            require(id(item) not in used,'TP_PROJECTION_ALIAS')
            used.add(id(item))
        targets.append(obj)
        rows.append(point)
    aliases={id(m):[] for m in targets}
    for path,obj in runner.model.named_modules(remove_duplicate=False):
        if id(obj) in aliases:
            aliases[id(obj)].append(path)
    require(all(aliases[id(m)]==[p] for p,m in zip(paths,targets,strict=True)),'TP_PROJECTION_ALIAS')
    record=roles.pack_points(rows,kinds,review)
    record.update(upstream=evidence,witness=location_identity(
        identity,record['site'],record['method'],record['ownership'],
        dict(operands=record['operands'],role=spec.role.version,dispatch=record['dispatch'])))
    return record,tuple(targets),None


def _point(runner, identity, spec, target, evidence):
    import torch.distributed as dist
    from vllm.distributed.parallel_state import get_tp_group
    from vllm.distributed.device_communicators.base_device_communicator import DeviceCommunicatorBase
    from .service_tp_sum import Q4Sum, V41Sum
    profile = identify(runner)
    q4 = profile is Q4
    model = 'q4' if q4 else 'v41'
    adapter = Q4Sum if q4 else V41Sum
    require((q4 or profile is V41) and runner_api(runner) in (('v2',) if q4 else ('v1','v2'))
            and not identity['plugin']
            and not identity['measure'] and identity['eager'], 'TP_DEDICATED_ONLY')
    size = ordered_projection(identity, model)
    group = get_tp_group()
    comm = group.device_communicator
    members = list(group.ranks)
    i = group.rank_in_group
    require(len(members)==group.world_size==size and members==identity['tp']
            and type(i) is int and 0<=i<size
            and identity['rank']==members[i]==dist.get_rank()
            and dist.get_process_group_ranks(group.device_group)==members
            and dist.get_process_group_ranks(group.cpu_group)==members
            and str(dist.get_backend(group.cpu_group))=='gloo'
            and str(dist.get_backend(group.device_group))=='hccl'
            and comm.device_group is group.device_group and group.use_custom_op_call,
            'TP_ORDERED_GROUP')
    site,layer,projector,module,reader = local_objects(runner,q4,target)
    selected=ordinary_projection(layer,module,comm,q4,size,i,group)
    methods = dict(projection=projector.forward if q4 else projector._forward_o_proj,
                   reader=reader.combine_and_mix if q4 else reader.hc_post,
                   group=group.all_reduce, linear=module.forward,
                   base=DeviceCommunicatorBase.all_reduce, transport=comm.all_reduce)
    _contract(dict(methods,dist=dist.all_reduce),model,evidence)
    require(type(comm).__name__=='NPUCommunicator'
            and comm.all_reduce.__func__ is type(comm).all_reduce
            and group.all_reduce.__func__ is type(group).all_reduce
            and module.forward.__func__ is type(module).forward, 'TP_BINDING_DRIFT')
    state = adapter.operands(module)
    part = module.input_size_per_partition
    width = runner.vllm_config.model_config.hf_text_config.hidden_size
    require(type(part) is type(width) is type(module.input_size) is int and part > 0
            and width == module.output_size and module.input_size == size*part, 'TP_SHARD')
    if 'replica' in identity:
        state['global_input_width'] = module.input_size
    ownership = dict(rank=members[i], input_columns=[i*part,(i+1)*part], output_width=width)
    plan = dict(model=model, group=members, group_name=group.unique_name,
                interface='tp.sum.1',methods=interface(model), step='local_absmax', dtype='bf16',
                op='SUM', bits=spec.gain, unsharded_tokens=True, consumer=spec.role.reader(model))
    if selected:
        plan.update(step='before_send',branch=selected[1])
    proof = location_identity(identity,site,adapter.__name__,ownership,
                              dict(operands=state,role=spec.role.version,dispatch=plan))
    return (dict(site=site,method=adapter.__name__,role=spec.role.key,dispatch=plan,
                 ownership=ownership,operands=state,replica=None,witness=proof),module,
            None if 'replica' in identity and 'roles' not in identity else adapter)


def validate_group(sites,members,spec, *, discovery_model=None):
    size = len(members)
    allowed = size > 1 if discovery_model is None else size > 1 and replica_shape(discovery_model,size)
    require(allowed and len(sites)==size and len(set(members))==size
            and all(type(r) is int and r>=0 for r in members), 'TP_GROUP_SIZE')
    plan=sites[0]['dispatch']
    model=plan['model']
    require(model in SOURCES and plan['group']==list(members) and plan['group_name']
            and plan['op']=='SUM' and plan['dtype']=='bf16' and plan['bits']==spec.gain==8
            and ((plan['step']=='local_absmax' and 'branch' not in plan) or
                 (plan['step']=='before_send' and plan.get('branch') in ('a5_mxfp8_reduce','a5_int8_reduce')
                  and plan.get('interface')=='tp.sum.1')) and plan['unsharded_tokens'] is True
            and plan['consumer']==spec.role.reader(model), 'TP_DECISION')
    if 'interface' in plan:
        require(plan['interface']=='tp.sum.1' and plan['methods']==interface(model),'TP_GROUP_INTERFACE')
    else:
        # Older evidence has no runtime contract. Never grant a new adapter from it.
        expect=dict(expected_sources(model,plan['sources'].get('projection')),dist=DIST)
        require(plan['sources']==expect,'TP_GROUP_SOURCE')
    part=sites[0]['operands']['input_width']
    width=sites[0]['operands']['output_width']
    require(type(part) is int and part>0 and type(width) is int and width>0,'TP_WIDTH')
    if discovery_model is not None:
        operands=sites[0]['operands']
        require(model==discovery_model and operands['global_input_width']==size*part
                and operands['parallel'] is operands['reduce'] is True and operands['gather'] is False,
                'TP_DISCOVERY_SHARD')
    for i,item in enumerate(sites):
        require(item['role']==spec.role.key and item['dispatch']==plan and item['site']==sites[0]['site']
                and item['site'].endswith('.self_attn.o_proj' if model=='q4' else '.self_attn.wo_b')
                and item['method']==('Q4Sum' if model=='q4' else 'V41Sum')
                and item['operands']==sites[0]['operands']
                and item['ownership']==dict(rank=members[i],input_columns=[i*part,(i+1)*part],
                                              output_width=width), 'TP_PARTITION')


def check_replica_sites(points,teams,ids,spec,model,*,live=False):
    """Each group owns a full ordered layer axis and independent TP collectives."""
    from .service_layer_roles import unpack_points
    first=points[teams[0][0]]
    reference=None
    for team in teams:
        members=[]
        for rank in team:
            rec=points[rank]
            plan=rec['dispatch']
            if model=='q4' and 'paths' in plan:
                layers=unpack_points(rec,spec.role,ids[rank]['runtime']['text_type'])
                require(all(s['dispatch'].get('interface')=='tp.sum.1'
                        and s['dispatch']['group_name']==plan['group_name'] for s in layers),
                        'TP_LAYER_BINDING')
            else:
                require(not live and (model!='q4' or 'interface' not in plan),'TP_AXIS_REQUIRED')
                layers=[rec]
            roles=[(s['site'],s['operands'],dict(s['dispatch'],group=None,group_name=None)) for s in layers]
            if reference is None:
                reference=roles
            require(roles==reference and rec['site']==first['site'],'TP_REPLICA_DRIFT')
            members.append(layers)
        for layer in zip(*members,strict=True):
            validate_group(layer,team,spec,discovery_model=model)
