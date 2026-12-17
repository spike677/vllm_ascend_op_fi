"""Select the V4.1 row-parallel output projection and validate its TP domain."""
import sys

import torch

from .quant_squeeze_v2 import require
from .service_admission import identify, location_identity, runner_api
from .service_catalogue import CONTRACTS, RANGE_NAME, RANGE
from .service_matmul_call import reference
from .service_matmul_layout import backing
from .service_profiles import V41
from .service_qsa_input import _digest
from .service_v41_text import first_decoder, decoder_heads, MODEL, DSA, SOURCES as TEXT

LINEAR = 'vllm_ascend.ops.linear'
CORE = 'vllm_ascend.attention.dsa_v1'
SOURCES = {
    MODEL: TEXT[MODEL], DSA: TEXT[DSA],
    CORE: 'ec7fc82f7ea36e4c1b5cad8ddc4d0d47d52646bf755f50126c4055558fb351d0',
    LINEAR: '28a0e5ec9ac35a82fa3d9a95e0e45fc6f7e0bbaf32e968d5cc5a007a7beb5b44',
    'vllm_ascend.ops.linear_op': '8d06e326fcdf1cdc9a8d707e7c334c69a8f3b892c54be98433367de1a564ba5e',
    'vllm.model_executor.layers.linear': '7a9b90937865fa35d955ffc2017f23d3997bc4fba954e2667870b1b4854a38e0',
    'vllm.distributed.parallel_state': '0e47cff9a89717183bdce6403f0454961848247f51306a0f1dfbe3d6e1b93336',
    'vllm.distributed.communication_op': '3c3f8ac60db38ece891d39dc1e2f6f1947ad438685893d2e5777d072320bd1b8',
}
REDUCE = 'vllm.all_reduce.default'
LINEAR_OP = 'vllm.unquantized_gemm.default'
POST = '_C_ascend.npu_hc_post.default'


def validate_group(sites, members, spec):
    require(spec.role == RANGE and len(sites) == len(members) > 0
            and len(set(members)) == len(members), 'RANGE_GROUP')
    first = sites[0]
    if first['method'] == 'Q4Range':
        from .service_reduction_site import validate_group as head
        return head(sites,members,spec)
    d = first['dispatch']
    size = len(members)
    k, h = d['local_k'], d['hidden']
    plan = reference(k,spec.gain)
    require(size > 1 and d['sources'] == SOURCES and d['group'] == list(members)
            and d['consumer'] == spec.role.reader('v41') and d['operator'] == LINEAR_OP
            and d['reduction'] == REDUCE and d['post'] == POST and d['storage_format'] == 2
            and d['pattern'] == plan.pattern and d['exponent'] == plan.exponent
            and d['global_k'] == size*k == d['groups']*d['o_rank']
            and d['groups'] % size == 0 and d['heads'] % size == 0
            and d['weight_backing'] == 2*h*k <= 512<<20 and min(h,k,d['heads'])>0
            and first['site'].endswith('layers.0.self_attn.wo_b'), 'RANGE_ROW_TP')
    for i,s in enumerate(sites):
        require(s['dispatch'] == d and s['site'] == first['site'] and s['replica'] is None
                and s['method'] == 'V41Range' and s['role'] == RANGE.key
                and s['ownership'] == ownership(members,i,k,d['heads']), 'RANGE_ROW_MEMBER')
        w = s['operands']['weight']
        require(w['shape'] == [h,k] and w['stride'] == [k,1]
                and w['dtype'] == 'torch.bfloat16', 'RANGE_ROW_WEIGHT')


def ownership(members, i, k, heads):
    each = heads//len(members)
    return dict(member=i, rank=members[i], layout='row_parallel', columns=[i*k,(i+1)*k],
                reader_heads=[i*each,(i+1)*each])


def candidate(runner, identity):
    from vllm.distributed.parallel_state import get_tp_group
    from torch_npu import get_npu_format
    from .service_matmul_v41 import V41Range
    from .service_matmul_call import v41_linear_op

    require(identify(runner) is V41 and runner_api(runner) == 'v1', 'RANGE_RUNNER')
    for name,sha in SOURCES.items():
        require(_digest(sys.modules.get(name)) == sha, 'RANGE_SOURCE:'+name)
    model, dsa, core, linear = (sys.modules[n] for n in (MODEL,DSA,CORE,LINEAR))
    path, layer = first_decoder(runner)
    attn = layer.self_attn
    impl = attn.dsa_attn.dsa_attn.impl
    site = path+'.self_attn.wo_b'
    module = attn.wo_b
    cfg = runner.vllm_config.model_config.hf_text_config
    ctx = runner.vllm_config.compilation_config.static_forward_context
    require(type(layer) is model.DeepseekV41DecoderLayer and type(attn) is model.DeepseekV41Attention
            and type(attn.v41_impl) is dsa.AscendDSAV41Impl and type(impl) is core.AscendDSAImpl
            and ctx.get(attn.v41_layer_name) is attn and runner.model.get_submodule(site) is module
            and impl.wo_b is module and impl.wo_a is attn.wo_a, 'RANGE_ROW_BINDING')
    require(layer.use_sequence_parallel is False and not core.oproj_tp_enable()
            and type(module) is linear.AscendRowParallelLinear and module.custom_op is None
            and module.reduce_results and module.input_is_parallel and not module.return_bias
            and module.bias is None and v41_linear_op(module) is not None, 'RANGE_ROW_DISPATCH')
    for obj, method in ((impl,'_forward_o_proj'),(attn.v41_impl,'_project_output'),
                        (module,'forward'),(layer,'hc_post'),(layer,'forward'),(attn,'forward')):
        fn = getattr(obj,method)
        require(getattr(fn,'__func__',None) is getattr(type(obj),method)
                and getattr(fn,'__self__',None) is obj, 'RANGE_ROW_METHOD:'+method)
    group = get_tp_group()
    members = list(group.ranks)
    i, size = group.rank_in_group, group.world_size
    require(members == identity['tp'] and len(members)==size==module.tp_size and size>1
            and group.use_custom_op_call and group.unique_name and i==module.tp_rank
            and members[i]==identity['rank'], 'RANGE_ROW_RANK')
    heads = decoder_heads(runner, layer, identity)
    total = cfg.o_groups*cfg.o_lora_rank
    h,k = cfg.hidden_size, module.input_size_per_partition
    owner = ownership(members,i,k,cfg.num_attention_heads)
    require(heads['reader_heads']==owner['reader_heads'] and cfg.o_groups==attn.n_groups
            and attn.n_local_groups*size==cfg.o_groups and total==k*size, 'RANGE_ROW_SLICE')
    w = module.weight
    require(w.shape==(h,k) and get_npu_format(w)==2 and w.storage_offset()==0
            and backing(w)==w.numel()*2, 'RANGE_ROW_LAYOUT')
    plan = reference(k,CONTRACTS[RANGE_NAME].gain)
    dispatch = dict(group=members, sources=SOURCES, operator=LINEAR_OP, reduction=REDUCE, post=POST,
                    consumer=RANGE.reader('v41'), storage_format=2, weight_backing=backing(w),
                    hidden=h, local_k=k, global_k=total, groups=cfg.o_groups, o_rank=cfg.o_lora_rank,
                    heads=cfg.num_attention_heads, exponent=plan.exponent, pattern=plan.pattern)
    proof = V41Range.operands(module)
    witness = location_identity(identity,site,V41Range.__name__,owner,
                                dict(operands=proof,role=RANGE.version,dispatch=dispatch))
    return dict(site=site, method=V41Range.__name__, role=RANGE.key, dispatch=dispatch,
                ownership=owner, operands=proof, witness=witness, replica=None), module, V41Range
