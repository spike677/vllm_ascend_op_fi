"""Select a real query and paged attention reader, independent of the HC layout."""
import sys
import torch

from .quant_squeeze_v2 import require
from .service_admission import identify, location_identity, runner_api
from .service_destination_site import check_methods, sources
from .service_profiles import Q4, V41
from .service_qsa_cache import DISPATCH, GBSA, INPUTS, NATIVE, SOURCES as PACKED
from .service_qsa_input import QSA, OWNER
from .service_text import q4_heads, dispatch
from .service_v41_text import DSA, MODEL, SOURCES as VSTACK, first_decoder, decoder_heads

UNION='vllm_ascend.models.qwen4_exp.gbsa_union'
DEVICE='vllm_ascend.device.device_op'
QB={k:PACKED[k] for k in (DISPATCH,GBSA,INPUTS,NATIVE)}
QB[UNION]='01b561d26b6ecc5d931f6588c887613e4060f2361f324b88c1caf2c7c439bfda'
VB={k:VSTACK[k] for k in (DSA,MODEL)}
VB[DEVICE]='2a2512595a08b1fd58f69772cf3cc830c0b62f702365f80160c7fa6df3981a5d'


def candidate(runner,identity,spec,*,site=None,evidence=None,aliases=None):
    from .service_replay import Q4Replay,V41Replay
    from vllm.distributed.parallel_state import get_tp_group
    group=get_tp_group()
    members=list(group.ranks)
    require(members==identity['tp'] and len(members)==group.world_size and
            members[group.rank_in_group]==identity['rank'],'MASS_TP_ORDER')
    profile=identify(runner)
    cfg=runner.vllm_config.model_config.hf_text_config
    if profile is Q4:
        require(runner_api(runner)=='v2','MASS_QSA_RUNNER')
        from .service_qsa_input import declared_path
        site=site or declared_path(spec.role,OWNER)
        module=runner.model.get_submodule(site)
        impl=module.impl
        route=dispatch(module,spec.role,cache_evidence=evidence)
        sources(QB,evidence)
        qsa,gbsa,native,plan,union=(sys.modules[m] for m in (QSA,GBSA,NATIVE,DISPATCH,UNION))
        layer=runner.model.get_submodule(site.rsplit('.',1)[0])
        require(type(impl) is qsa.AscendQSAImpl and not module.indexer.skip_topk and
                module.indexer.compress_ratio>0 and not layer.use_hc_sequence_parallel
                and module.attn_output_gate and qsa.dispatch_qsa_attention is plan.dispatch_qsa_attention
                and qsa.qsa_gbsa_attention is plan.qsa_gbsa_attention is gbsa.qsa_gbsa_attention
                and plan.qsa_union_gbsa_attention is union.qsa_union_gbsa_attention
                and plan.qsa_union_gbsa_attention_batch is union.qsa_union_gbsa_attention_batch
                and gbsa.generic_block_sparse_attention is native.generic_block_sparse_attention
                and gbsa.prepare_qsa_gbsa_inputs is sys.modules[INPUTS].prepare_qsa_gbsa_inputs,
                'MASS_GBSA_ADAPTER')
        check_methods(impl,'forward','_dispatch_qsa')
        check_methods(module.o_proj,'forward')
        ownership=q4_heads(runner,module,identity)
        route.update(sources=sorted(evidence['measured']) if evidence is not None else
                     sorted(set(route['sources']) | set(QB)),kv_heads=cfg.num_key_value_heads)
        adapter=Q4Replay
    else:
        require(profile is V41 and runner_api(runner) in ('v1','v2'),'MASS_MLA_RUNNER')
        path,layer=first_decoder(runner)
        site=path+'.self_attn'
        module=layer.self_attn
        impl=module.v41_impl
        sources(VB)
        from .bindings.a5_cache import backend,plane
        packed=backend(module)
        if packed is not None:
            from .service_v41_rotary import memory
            plane(memory(module))
        require(type(impl) is sys.modules[DSA].AscendDSAV41Impl and not impl.role.has_long_context
                and not layer.use_sequence_parallel
                and runner.vllm_config.compilation_config.static_forward_context.get(module.v41_layer_name) is module
                and sys.modules[DSA].DeviceOperator is sys.modules[DEVICE].DeviceOperator,
                'MASS_MLA_ADAPTER')
        check_methods(module,'forward')
        check_methods(impl,'forward','_forward_attention','_project_output')
        ownership=decoder_heads(runner,layer,identity)
        route=dict(sources=VB,window=module.window_size)
        if packed is not None:
            route.update(packed='mxfp8_bf16')
        adapter=V41Replay
    require((aliases[id(module)] if aliases is not None else
             [k for k,x in runner.model.named_modules(remove_duplicate=False) if x is module])==[site],
            'MASS_ALIAS')
    model=adapter.model
    route.update(model=model,group=members,heads=cfg.num_attention_heads,dim=module.head_dim,
                 group_size=spec.gain,consumer=spec.role.reader(model),sinks=model=='v41',
                 first_eligible_row=True,unsharded_tokens=True)
    if spec.mode=='query_shape_tiling':
        require(model=='v41' and packed is None and spec.gain==91 and
                callable(torch.ops._C_ascend.npu_sparse_flash_mla_metadata),
                'TILING_SWA_REQUIRED')
        route.update(first_eligible_row=False,query_tile=spec.gain)
    state=adapter.operands(module)
    witness=location_identity(identity,site,adapter.__name__,ownership,
                              dict(operands=state,role=spec.role.version,dispatch=route))
    return (dict(site=site,method=adapter.__name__,role=spec.role.key,dispatch=route,ownership=ownership,
                 operands=state,replica=None,witness=witness),module,adapter)


def validate_group(sites,members,spec):
    require(len(sites)==len(members)>0 and len(set(members))==len(members)
            and type(spec.gain) is int and spec.gain>0 and spec.mode in ('first_key_mass','query_shape_tiling'),'MASS_MEMBERS')
    d=sites[0]['dispatch']
    n=len(members)
    m=d['model']
    partition=spec.mode=='query_shape_tiling'
    if partition:
        require(m=='v41' and d.get('query_tile')==spec.gain==91 and 'packed' not in d,'TILING_BRANCH')
    require(m in ('q4','v41') and d['group']==list(members) and d['heads']>0 and d['heads']%n==0
            and d['dim']>0 and d['group_size']==spec.gain and d['consumer']==spec.role.reader(m)
            and d['sinks'] is (m=='v41') and d['first_eligible_row'] is (not partition)
            and d['unsharded_tokens'] is True and d['sources'],'MASS_PARTITION')
    per=d['heads']//n
    for i,site in enumerate(sites):
        o=site['ownership']
        require(site['dispatch']==d and site['role']==spec.role.key and site['site']==sites[0]['site']
                and site['site'].endswith('.self_attn')
                and site['method']==('Q4Replay' if m=='q4' else 'V41Replay')
                and site['operands']['heads']==per and site['operands']['head_dim']==d['dim']
                and o['q' if m=='q4' else 'reader_heads']==[i*per,(i+1)*per],'MASS_LOCAL_HEADS')
        if m=='q4':
            kv=d['kv_heads']
            start=i*kv//n
            require(kv>0 and (kv%n==0 or n%kv==0)
                    and o['kv']==[start,start+max(1,kv//n)],'MASS_LOCAL_KV')
