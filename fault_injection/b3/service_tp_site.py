"""Row 38. Match the proven ordinary TP SUM and its local output projection."""
from functools import lru_cache
import hashlib
import inspect
from pathlib import Path

from .service_tp_trace import check as require
from .service_admission import identify, location_identity, runner_api
from .service_profiles import Q4, V41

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


def local_objects(runner, q4):
    from .service_destination_site import owners
    path, layer, impl, reader = owners(runner, q4)
    projection, linear = projection_objects(layer, impl, q4)
    site = path + ('.self_attn.o_proj' if q4 else '.self_attn.wo_b')
    require(runner.model.get_submodule(site) is linear, 'TP_PROJECTION_PATH')
    return site, layer, projection, linear, reader


def candidate(runner, identity, spec):
    import torch.distributed as dist
    from vllm.distributed.parallel_state import get_tp_group
    from vllm.distributed.device_communicators.base_device_communicator import DeviceCommunicatorBase
    from .service_tp_sum import Q4Sum, V41Sum
    profile = identify(runner)
    q4 = profile is Q4
    model = 'q4' if q4 else 'v41'
    adapter = Q4Sum if q4 else V41Sum
    require((q4 or profile is V41) and runner_api(runner) == ('v2' if q4 else 'v1')
            and identity['runtime']['dp']==1 and not identity['plugin']
            and not identity['measure'] and identity['eager'], 'TP_DEDICATED_ONLY')
    group = get_tp_group()
    comm = group.device_communicator
    members = list(group.ranks)
    i = group.rank_in_group
    require(len(members)==group.world_size==2 and members==identity['tp']
            and identity['rank']==members[i]==dist.get_rank()
            and dist.get_process_group_ranks(group.device_group)==members
            and dist.get_process_group_ranks(group.cpu_group)==members
            and str(dist.get_backend(group.cpu_group))=='gloo'
            and str(dist.get_backend(group.device_group))=='hccl'
            and comm.device_group is group.device_group and group.use_custom_op_call,
            'TP_ORDERED_GROUP')
    site,layer,projector,module,reader = local_objects(runner,q4)
    require(not getattr(layer, 'use_hc_sequence_parallel' if q4 else 'use_sequence_parallel')
            and module.tp_size==2 and module.tp_rank==i and module.input_is_parallel
            and module.reduce_results and module.bias is None and module.custom_op is None
            and getattr(comm,'quantized_ar',None) is None, 'TP_NOT_ORDINARY')
    methods = dict(projection=projector.forward if q4 else projector._forward_o_proj,
                   reader=reader.combine_and_mix if q4 else reader.hc_post,
                   group=group.all_reduce, linear=module.forward,
                   base=DeviceCommunicatorBase.all_reduce, transport=comm.all_reduce)
    expected = dict(SOURCES[model])
    if not q4:
        expected['transport']=expected['base']
    checked = {name:source(fn) for name,fn in methods.items()}
    require(checked==expected and source(dist.all_reduce)==DIST, 'TP_SOURCE_DRIFT')
    require(type(comm).__name__=='NPUCommunicator'
            and comm.all_reduce.__func__ is type(comm).all_reduce
            and group.all_reduce.__func__ is type(group).all_reduce
            and module.forward.__func__ is type(module).forward, 'TP_BINDING_DRIFT')
    state = adapter.operands(module)
    part = module.input_size_per_partition
    width = runner.vllm_config.model_config.hf_text_config.hidden_size
    require(part > 0 and width == module.output_size and module.input_size == 2*part, 'TP_SHARD')
    ownership = dict(rank=members[i], input_columns=[i*part,(i+1)*part], output_width=width)
    plan = dict(model=model, group=members, group_name=group.unique_name,
                sources=dict(checked, dist=DIST), step='local_absmax', dtype='bf16',
                op='SUM', bits=spec.gain, unsharded_tokens=True, consumer=spec.role.reader(model))
    proof = location_identity(identity,site,adapter.__name__,ownership,
                              dict(operands=state,role=spec.role.version,dispatch=plan))
    return (dict(site=site,method=adapter.__name__,role=spec.role.key,dispatch=plan,
                 ownership=ownership,operands=state,replica=None,witness=proof),module,adapter)


def validate_group(sites,members,spec):
    require(len(sites)==len(members)==2 and len(set(members))==2, 'TP_GROUP_SIZE')
    plan=sites[0]['dispatch']
    model=plan['model']
    require(model in SOURCES and plan['group']==list(members) and plan['group_name']
            and plan['op']=='SUM' and plan['dtype']=='bf16' and plan['bits']==spec.gain==8
            and plan['step']=='local_absmax' and plan['unsharded_tokens'] is True
            and plan['consumer']==spec.role.reader(model), 'TP_DECISION')
    expect=dict(SOURCES[model],dist=DIST)
    if model=='v41':
        expect['transport']=expect['base']
    require(plan['sources']==expect,'TP_GROUP_SOURCE')
    part=sites[0]['operands']['input_width']
    width=sites[0]['operands']['output_width']
    require(type(part) is int and part>0 and type(width) is int and width>0,'TP_WIDTH')
    for i,item in enumerate(sites):
        require(item['role']==spec.role.key and item['dispatch']==plan and item['site']==sites[0]['site']
                and item['site'].endswith('.self_attn.o_proj' if model=='q4' else '.self_attn.wo_b')
                and item['method']==('Q4Sum' if model=='q4' else 'V41Sum')
                and item['operands']==sites[0]['operands']
                and item['ownership']==dict(rank=members[i],input_columns=[i*part,(i+1)*part],
                                              output_width=width), 'TP_PARTITION')
