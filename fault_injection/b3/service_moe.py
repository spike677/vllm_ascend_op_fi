"""Eager text MoE binding. Resolve the actual runner, selector and AllGather objects."""
import sys

import torch

from .quant_squeeze_v1 import SqueezeV1
from .quant_squeeze_v2 import SqueezeV2, _hash, require
from .service_admission import identify, location_identity, runner_api
from .service_catalogue import ROUTING, OVERFLOW
from .service_mlp import AMD, Q4_SOURCES, unsharded
from .service_moe_sources import SOURCES
from .service_profiles import Q4, V41
from .service_qsa_input import _digest
from .service_text import UPSTREAM, _method
from .service_v41_text import MODEL, SOURCES as V41_SOURCES

PREFIX = 'vllm_ascend.ops.fused_moe.'
BASE = 'vllm.model_executor.layers.fused_moe.router.base_router'
DEVICE = 'vllm_ascend.device.device_op'


def expert_domain(runner):
    """Return the complete, uncompressed prefix of this V4.1 forward.

    The replay tail gathers a new set of rows under a fresh forward context.
    Neither full-axis membership nor the original MoE object is implied there.
    """
    n=runner.vllm_config.model_config.hf_text_config.num_hidden_layers
    body=runner.model.get_submodule('language_model.model')
    start=getattr(body,'decoder_replay_start',None)
    require(type(n) is int and type(start) is int and 0<start<=n
            and getattr(body,'end_layer',None)==n and getattr(body,'start_layer',None)==0
            and hasattr(body,'decoder_replay_layers'),'MOE_REPLAY_GEOMETRY')
    replay=body.decoder_replay_layers
    if replay is None:
        require(start==n,'MOE_REPLAY_INACTIVE')
    else:
        require(start<n and getattr(replay.run_layers,'__self__',None) is body
                and replay.run_layers==body._run_replay_layers
                and getattr(runner,'decoder_replay',None) is replay,
                'MOE_REPLAY_OWNER')
    return start,body,replay


def target_layer(runner, q4):
    """First Qwen4 MoE or last non-hash V4.1 MoE before decoder compaction."""
    for i in ([0] if q4 else reversed(range(expert_domain(runner)[0]))):
        path=f'language_model.model.layers.{i}'
        decoder=runner.model.get_submodule(path)
        require(decoder.layer_idx==i,'MOE_LAYER')
        mlp=decoder.mlp
        if not q4 and (mlp.hash or mlp.gate.tid2eid is not None):
            continue
        require(unsharded(decoder,q4),'MOE_SEQUENCE_PARALLEL')
        return path+'.mlp',mlp
    raise ValueError('MOE_NO_ROUTED_LAYER')


def gather_for(expert):
    comm=sys.modules[PREFIX+'moe_comm_method']
    return comm.get_moe_comm_method(comm.MoECommType.ALLGATHER,expert.moe_config)


def shape(target):
    routed=target.experts.routed_experts
    shared=(routed.n_shared_experts or 0) if getattr(routed,'mix_placement',False) else 0
    experts,width=target.gate.weight.shape
    return experts,shared,width


def owning_range(target,dispatcher,ep_size,ep_index):
    experts,shared,_=shape(target)
    local=dispatcher.num_experts_local
    n=experts+shared
    require(type(local) is int and local*ep_size==n and 0<=ep_index<ep_size,
            'MOE_LOCAL_EXPERTS')
    start=ep_index*local
    mapped=target.experts.routed_experts.ascend_expert_map
    if mapped is None:
        require(local==n,'MOE_MASK_MISSING')
    else:
        require(mapped.ndim==1 and mapped.numel()==n and mapped.dtype in (torch.int32,torch.int64)
                and mapped.tolist()==[i-start if start<=i<start+local else -1 for i in range(n)],
                'MOE_MASK_LAYOUT')
    return start,start+local


def sources(target,model):
    q4=model=='q4'
    owner={AMD:Q4_SOURCES[AMD],UPSTREAM:Q4_SOURCES[UPSTREAM]} if q4 else {MODEL:V41_SOURCES[MODEL]}
    expert=target.experts.routed_experts
    quant=expert.quant_method
    inner=quant.quant_method
    selected={type(o).__module__ for o in (expert.router,quant,inner)}
    required={k:v for k,v in SOURCES[model].items()
              if k in selected or not ('.methods.' in k or k.endswith('fused_topk_router'))}
    require(selected<=required.keys(), 'MOE_UNREVIEWED_CLASS')
    required.update(owner)
    for name,digest in required.items():
        require(_digest(sys.modules.get(name))==digest,'MOE_SOURCE:'+name)
    return required


def inspect_path(mlp,model):
    loaded=sys.modules
    run=mlp.experts
    expert=run.routed_experts
    router=expert.router
    comm=gather_for(expert)
    require(type(comm) is loaded[PREFIX+'moe_comm_method'].AllGatherCommImpl and
            type(comm.token_dispatcher) is loaded[PREFIX+'token_dispatcher'].TokenDispatcherWithAllGather,
            'MOE_ALLGATHER_NOT_CONFIGURED')
    require(type(expert) is loaded[PREFIX+'routed_experts'].AscendRoutedExperts and
            type(run) is loaded[PREFIX+'fused_moe'].AscendMoERunner, 'MOE_RUNNER')
    require(getattr(router,'tid2eid',None) is None and router.eplb_state is None
            and not getattr(expert,'dynamic_eplb',False)
            and not getattr(expert,'global_redundant_expert_num',0),
            'MOE_ROUTER_MAPPING')
    require(run.is_internal_router or model=='v41','MOE_PRODUCER')
    if run.is_internal_router:
        require(run.gate is mlp.gate,'MOE_GATE_OWNER')
    if model=='q4':
        require(type(mlp) is loaded[AMD].Qwen4ExpSparseMoeBlock,'MOE_Q4_CLASS')
        _method(mlp,'forward',loaded[UPSTREAM].Qwen3NextSparseMoeBlock.forward)
    else:
        require(type(mlp) is loaded[MODEL].DeepseekV41MoE and not mlp.hash,'MOE_V41_CLASS')
        _method(mlp,'forward',loaded[MODEL].DeepseekV41MoE.forward)
    _method(router,'_select_experts',loaded[BASE].BaseRouter._select_experts)
    for obj,methods in ((run,('_apply_router_linear','_compute_router_logits')),
                        (expert,('_select_experts','forward_impl')),
                        (router,('_compute_routing',)),
                        (comm.token_dispatcher,('token_dispatch','token_combine')),
                        (expert.quant_method,('apply',)),(comm,('finalize',))):
        for name in methods:
            _method(obj,name,getattr(type(obj),name))
    return comm

def moe_candidate(runner,identity,role):
    q4=identify(runner) is Q4
    require(role in (ROUTING,OVERFLOW) and ((q4 and runner_api(runner)=='v2') or
            (identify(runner) is V41 and runner_api(runner)=='v1')), 'MOE_PROFILE')
    adapter=Q4MoE if q4 else V41MoE
    site,target=target_layer(runner,q4)
    require([name for name,item in runner.model.named_modules(remove_duplicate=False)
             if item is target]==[site],'MOE_ALIAS')
    model=adapter.model
    files=sources(target,model)
    comm=inspect_path(target,model)
    dispatcher=comm.token_dispatcher
    expert=target.experts.routed_experts
    cfg=runner.vllm_config.model_config.hf_text_config
    n,shared,width=shape(target)
    k=cfg.num_experts_per_tok
    require(0<k<=n and cfg.hidden_size==width and
            n==(cfg.num_experts if q4 else cfg.n_routed_experts)
            and dispatcher.top_k==k+shared, 'MOE_GEOMETRY')
    ep=identity['ep'] or [identity['rank']]
    require(identity['rank'] in ep and len(set(ep))==len(ep) and
            (len(ep)==1 or set(ep)==set(identity['tp'])),'MOE_GROUP')
    local=owning_range(target,dispatcher,len(ep),ep.index(identity['rank']))
    plan=dict(sources=files,experts=n,routed=k,shared=shared,width=width,ep_size=len(ep),
              internal=target.experts.is_internal_router,selector=type(expert.router).__name__,
              quantization=type(expert.quant_method.quant_method).__name__,
              consumer=role.reader(model),required_dispatch=type(dispatcher).__name__)
    if not q4:
        end,_,replay=expert_domain(runner)
        plan['selection']=dict(axis='uncompressed',stop=end,replay=replay is not None)
    replica=adapter.operands(target)
    scope=dict(layout='expert_range',start=local[0],end=local[1])
    witness=location_identity(identity,site,adapter.__name__,scope,
                              dict(operands=replica,role=role.version,dispatch=plan))
    return dict(site=site,method=adapter.__name__,role=role.key,dispatch=plan,
                ownership=scope,witness=witness,replica=replica),target,adapter


class MoEBinding:
    def __init__(self,runner,module,ops,spec,*,measure=False):
        from .service_moe_call import Forward
        self._init_schedule(runner,module,ops,spec,measure)
        self.site,selected=target_layer(runner,self.model=='q4')
        require(selected is module,'MOE_REBOUND')
        self.gate=module.gate.weight
        self.run=module.experts
        self.expert=self.run.routed_experts
        self.router=self.expert.router
        self.comm=inspect_path(module,self.model)
        self.dispatcher=self.comm.token_dispatcher
        self.mapped=self.expert.ascend_expert_map
        self.log2phy=getattr(self.expert,'log2phy',None)
        self.experts,self.shared,self.width=shape(module)
        self.path=Forward(self)
        self.paths={}
        self.domain=expert_domain(runner) if self.model=='v41' else None

    @staticmethod
    def operands(module):
        gate=module.gate
        payload={}
        for name in ('weight','weight_fp32','e_score_correction_bias'):
            x=getattr(gate,name,None)
            if x is not None:
                payload[name]=dict(shape=list(x.shape),dtype=str(x.dtype),sha256=_hash(x))
        return payload

    def bound(self):
        if self.domain is not None:
            stop,body,replay=expert_domain(self.runner)
            if (stop!=self.domain[0] or body is not self.domain[1] or
                    replay is not self.domain[2] or self.expert.router is not self.router):
                return False
        return (self.runner.model.get_submodule(self.site) is self.module and
                self.module.gate.weight is self.gate and self.module.experts is self.run and
                self.run.routed_experts is self.expert and self.expert.router is self.router and
                self.expert.ascend_expert_map is self.mapped and
                getattr(self.expert,'log2phy',None) is self.log2phy and
                gather_for(self.expert) is self.comm and self.comm.token_dispatcher is self.dispatcher)

    def attach(self):
        require(not self.pins and not self.steps,'D032_ALREADY_ATTACHED')
        try:
            self._bind(self.runner,'execute_model',self.execute)
            self._bind(self.runner,'prepare_inputs' if self.model=='q4' else '_prepare_inputs',self.prepare)
            self.path.install()
        except Exception:
            self.detach()
            raise

    def report(self):
        return dict(super().report(),role=self.spec.role.key,
                    reader=self.spec.role.reader(self.model),paths=dict(self.paths),
                    routing=self.path.proof.snapshot())


class Q4MoE(MoEBinding,SqueezeV2):
    model='q4'


class V41MoE(MoEBinding,SqueezeV1):
    model='v41'
