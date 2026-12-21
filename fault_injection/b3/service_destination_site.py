"""Match the real attention producer and the same layer's first HC reader."""
import sys

from .quant_squeeze_v2 import require
from .service_admission import identify, location_identity, runner_api
from .service_destination_group import partition
from .service_mlp import AMD, HC, Q4_SOURCES, hc_channels
from .service_profiles import Q4, V41
from .service_qsa_input import OWNER, QSA, _digest
from .service_text import dispatch, q4_heads, _method
from .service_v41_text import first_decoder, decoder_heads, MODEL, DSA, SOURCES

HC_IMPL='vllm_ascend.ops.triton.qwen4_exp.hc'
COMBINE=('combine_final','_hc_combine_final_norm','_hc_combine_final_norm_segmented')
Q_RESIDUAL={AMD:Q4_SOURCES[AMD],HC:Q4_SOURCES[HC],
            HC_IMPL:'19c96a9a07b86128a19b17b892de7867d2cb09628fbae91d8dee0b3aa263c3f1'}


def owners(runner,q4,site=OWNER):
    if q4:
        path=site.rsplit('.',1)[0]
        layer=runner.model.get_submodule(path)
        return path,layer,layer.self_attn.impl,layer.mlp_hyper_connection
    path,layer=first_decoder(runner)
    return path,layer,layer.self_attn.v41_impl,layer


def check_methods(obj,*keys):
    for key in keys:
        _method(obj,key,getattr(type(obj),key))


def sources(table,evidence=None):
    if evidence is not None:
        from .service_qsa_input import observe_source
        for name,digest in table.items():
            require(name in sys.modules,'ATTENTION_MODULE:'+name)
            if name not in evidence.get('measured',{}):
                observe_source(sys.modules[name],name,(digest,),evidence)
        return
    for name,digest in table.items():
        require(_digest(sys.modules.get(name))==digest,'DESTINATION_SOURCE:'+name)


def candidate(runner,identity,spec,*,site=OWNER,evidence=None,aliases=None):
    from vllm.distributed.parallel_state import get_tp_group
    from .service_destination import Q4Destination, V41Destination
    from .service_qsa_cache import GBSA, DISPATCH, SOURCES as CACHE
    profile=identify(runner)
    q4=profile is Q4
    require((q4 and runner_api(runner)=='v2') or (profile is V41 and runner_api(runner)=='v1'),
            'DESTINATION_RUNNER')
    adapter=Q4Destination if q4 else V41Destination
    group=get_tp_group()
    members=list(group.ranks)
    require(members==identity['tp'] and len(members)==group.world_size
            and members[group.rank_in_group]==identity['rank'],'DESTINATION_TP_ORDER')
    path,layer,impl,reader=owners(runner,q4,site)
    site=path+'.self_attn'
    module=layer.self_attn
    require((aliases[id(module)] if aliases is not None else
             [p for p,m in runner.model.named_modules(remove_duplicate=False) if m is module])==[site],
            'DESTINATION_ALIAS')
    cfg=runner.vllm_config.model_config.hf_text_config
    ch=hc_channels(reader,q4,cfg.hidden_size)
    if q4:
        plan=dispatch(module,spec.role,cache_evidence=evidence)
        table={**Q_RESIDUAL,GBSA:CACHE[GBSA],DISPATCH:CACHE[DISPATCH]}
        sources(table,evidence)
        module_hc=sys.modules[HC]
        qsa=sys.modules[QSA]
        require(type(layer) is sys.modules[AMD].Qwen4ExpDecoderLayer and
                type(impl) is qsa.AscendQSAImpl and
                type(reader) is type(layer.attn_hyper_connection) is module_hc.AscendTextGatedResidual
                and getattr(reader,'_textgr_enabled',True) is True
                and not layer.use_hc_sequence_parallel and module.attn_output_gate
                and all(getattr(module_hc,k) is getattr(sys.modules[HC_IMPL],k) for k in COMBINE)
                and qsa.qsa_gbsa_attention is sys.modules[GBSA].qsa_gbsa_attention
                and qsa.dispatch_qsa_attention is sys.modules[DISPATCH].dispatch_qsa_attention,
                'DESTINATION_QSA_OWNER')
        check_methods(impl,'forward','_dispatch_qsa')
        check_methods(layer.attn_hyper_connection,'combine_and_mix')
        check_methods(reader,'combine_and_mix','combine')
        extent=q4_heads(runner,module,identity)['q']
        plan['sources']=sorted(evidence['measured']) if evidence is not None else {**plan['sources'],**table}
    else:
        table={name:SOURCES[name] for name in (MODEL,DSA)}
        sources(table)
        ctx=runner.vllm_config.compilation_config.static_forward_context
        require(type(layer) is sys.modules[MODEL].DeepseekV41DecoderLayer and
                type(module) is sys.modules[MODEL].DeepseekV41Attention and
                type(impl) is sys.modules[DSA].AscendDSAV41Impl and
                ctx.get(module.v41_layer_name) is module and not layer.use_sequence_parallel
                and getattr(module,'packed_cache_ops',None) is None
                and not impl.role.has_long_context,'DESTINATION_MLA_OWNER')
        check_methods(module,'forward')
        check_methods(layer,'hc_pre','hc_post')
        check_methods(impl,'forward','_forward_attention')
        extent=decoder_heads(runner,layer,identity)['reader_heads']
        plan=dict(sources=table)
    check_methods(layer,'forward')
    owner=partition(members,identity['rank'],cfg.num_attention_heads,module.head_dim,cfg.hidden_size)
    require(owner['local_heads']==extent,'DESTINATION_LOCAL_HEADS')
    plan.update(model=adapter.model,group=members,unsharded_tokens=True,channels=ch,
                width=cfg.hidden_size,heads=cfg.num_attention_heads,head_dim=module.head_dim,
                channel=spec.gain-1,stage='before_gate' if q4 else 'before_inverse_rope',
                consumer=spec.role.reader(adapter.model))
    state=adapter.operands(module)
    proof=location_identity(identity,site,adapter.__name__,owner,
                            dict(operands=state,role=spec.role.version,dispatch=plan))
    return (dict(site=site,method=adapter.__name__,role=spec.role.key,dispatch=plan,
                 ownership=owner,operands=state,replica=None,witness=proof),module,adapter)
