"""Eager text MoE binding. Resolve the actual runner, selector and AllGather objects."""
import inspect
import sys

import torch

from .quant_squeeze_v1 import SqueezeV1
from .quant_squeeze_v2 import SqueezeV2, _hash, require
from .service_admission import identify, location_identity, runner_api
from .service_catalogue import ROUTING, OVERFLOW, ORDER
from .service_mlp import AMD, Q4_SOURCES, unsharded
from .service_moe_sources import SOURCES
from .service_profiles import Q4, V41, replica_shape
from .service_qsa_input import _digest, observe_source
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
                and (getattr(runner,'decoder_replay',None) is replay or
                     runner_api(runner)=='v2' and runner.model.get_submodule('language_model.model') is body),
                'MOE_REPLAY_OWNER')
    return start,body,replay


def _selected_decoder(runner, q4):
    """First Qwen4 MoE or last non-hash V4.1 MoE before decoder compaction."""
    for i in ([0] if q4 else reversed(range(expert_domain(runner)[0]))):
        path=f'language_model.model.layers.{i}'
        decoder=runner.model.get_submodule(path)
        require(decoder.layer_idx==i,'MOE_LAYER')
        mlp=decoder.mlp
        if not q4 and (mlp.hash or mlp.gate.tid2eid is not None):
            continue
        return path+'.mlp',decoder
    raise ValueError('MOE_NO_ROUTED_LAYER')


def target_layer(runner, q4):
    site, decoder = _selected_decoder(runner, q4)
    require(unsharded(decoder,q4),'MOE_SEQUENCE_PARALLEL')
    return site, decoder.mlp


def _declared_tensor(obj):
    """Only metadata. In particular, never materialize a device expert map."""
    if isinstance(obj, torch.Tensor):
        return dict(shape=list(obj.shape), dtype=str(obj.dtype), device=obj.device.type)
    if isinstance(obj, (tuple, list)):
        return dict(items=len(obj), first=_declared_tensor(obj[0]) if obj and
                    isinstance(obj[0], torch.Tensor) else None)
    return None


def _moe_layout(config):
    """Describe an MoE object, not the service topology or an observed dispatch."""
    if config is None:
        return None
    fields = {}
    for key in ('tp_size', 'dp_size', 'ep_size', 'pcp_size', 'sp_size',
                'tp_rank', 'dp_rank', 'ep_rank', 'pcp_rank'):
        value = getattr(config, key, None)
        fields[key] = value if type(value) is int else None
    sp = getattr(config, 'is_sequence_parallel', None)
    fields['is_sequence_parallel'] = sp if type(sp) is bool else None
    pc = getattr(config, 'moe_parallel_config', None)
    backend = getattr(pc, 'all2all_backend', None)
    fields['all2all_backend'] = backend if type(backend) is str else None
    return fields


def _registered(model, config):
    # All four reviewed stacks key the registry by expert counts. Do not
    # initialize any communicator, or treat a registered object as active.
    key = PREFIX + 'moe_comm_method'
    mod = sys.modules.get(key)
    result = dict(source=None, source_matches_registration=False, registered=None)
    if not mod:
        return result
    try:
        result['source'] = _digest(mod)
    except (OSError, TypeError, ValueError):
        pass
    result['source_matches_registration'] = result['source'] == SOURCES[model][key]
    counts = (getattr(config, 'num_experts', None), getattr(config, 'num_local_experts', None))
    table = vars(mod).get('_MoECommMethods')
    if type(table) is not dict or any(type(n) is not int or n <= 0 for n in counts):
        return result
    records = {}
    for entry, value in tuple(table.items()):
        if (type(entry) is tuple and len(entry) == 2 and type(entry[1]) is tuple
                and all(type(i) is int for i in entry[1]) and entry[1] == counts):
            kind = getattr(entry[0], 'name', None)
            if kind in ('ALLGATHER', 'ALLTOALL', 'MC2', 'FUSED_MC2') and value is not None:
                dispatcher = getattr(value, 'token_dispatcher', None)
                # The registry key is a pair of expert counts. Neither a
                # matching key nor an MLP flag identifies the config used by
                # prepare/finalize. Retain all three views independently.
                prepare = getattr(value, 'prepare_finalize', None)
                local = getattr(value, 'moe_config', None)
                cfg = getattr(prepare, 'moe_config', None)
                records[kind] = dict(
                    method=type(value).__name__,
                    dispatcher=type(dispatcher).__name__ if dispatcher is not None else None,
                    communication_layout=_moe_layout(local),
                    prepare_layout=_moe_layout(cfg),
                    prepare=_implementation(prepare, model),
                    same_expert_config=(cfg is config) if cfg is not None else None,
                    same_comm_config=(cfg is local) if cfg is not None and local is not None else None)

    result['registered'] = records
    return result


def _implementation(module, model):
    if module is None:
        return None
    kind = type(module)
    key = kind.__module__
    source = None
    expected = SOURCES[model].get(key)
    implementation = sys.modules.get(key)
    if expected and implementation is not None:
        try:
            source = _digest(implementation)
        except (OSError, TypeError, ValueError):
            pass
    return dict(module=key, name=kind.__name__, sha256=source,
                source_matches_registration=bool(expected and source == expected))


def replica_inventory(runner, identity):
    """Describe the local object even when the current adapter cannot bind it.

    This is intentionally outside moe_candidate and never issues a witness.
    No route, effective mapping, execution or activation is certified.
    """
    profile = identify(runner)
    q4 = profile is Q4
    model = 'q4' if q4 else 'v41'
    replica = identity['replica']
    require((q4 or profile is V41) and identity['profile'] == replica['profile'] == model
            and identity['rank'] == replica['rank'] and identity['tp'] == replica['tp']
            and identity['ep'] == replica['ep'] and len(replica['dp']) >= 2
            and replica_shape(model, len(identity['tp']))
            and len(identity['ep']) == len(replica['dp'])*len(identity['tp'])
            and all(len(set(replica[g])) == len(replica[g]) and identity['rank'] in replica[g]
                    for g in ('tp', 'dp', 'ep'))
            and set(replica['tp']) < set(replica['ep'])
            and set(replica['dp']) & set(replica['tp']) == {identity['rank']}
            and set(replica['dp']) <= set(replica['ep']), 'MOE_REPLICA_SCOPE')
    site, decoder = _selected_decoder(runner, q4)
    target = decoder.mlp
    require([name for name, item in runner.model.named_modules(remove_duplicate=False)
             if item is target] == [site], 'MOE_ALIAS')
    expert = target.experts.routed_experts
    config = expert.moe_config
    quant = expert.quant_method
    inner = getattr(quant, 'quant_method', None)
    from .service_expert_storage import FIELDS as slots
    fields = {k:_declared_tensor(getattr(expert,k,None)) for k in slots}
    mapping = getattr(expert, 'ascend_expert_map', None)
    cpu_map = None
    local = getattr(config, 'num_local_experts', None)
    if (type(mapping) is torch.Tensor and mapping.device.type == 'cpu'
            and mapping.ndim == 1 and 0 < mapping.numel()
            and mapping.dtype in (torch.int32, torch.int64)):
        cpu_map = mapping.tolist()
    flags = {}
    for key, obj, attr in (('decoder_sp', decoder, 'use_sequence_parallel'),
                           ('mlp_sp', target, 'is_sequence_parallel'),
                           ('hc_sp', decoder, 'use_hc_sequence_parallel'),
                           ('dynamic_eplb', expert, 'dynamic_eplb'),
                           ('mix_placement', expert, 'mix_placement')):
        val = getattr(obj, attr, None)
        flags[key] = val if type(val) is bool else None
    return dict(site=site, runner=runner_api(runner), gate=_declared_tensor(target.gate.weight),
                local=local if type(local) is int else None, expert_map=_declared_tensor(mapping),
                cpu_map=cpu_map, log2phy=_declared_tensor(getattr(expert, 'log2phy', None)),
                wrapper=_implementation(quant, model), quantizer=_implementation(inner, model),
                expert_layout=_moe_layout(config),
                tensors=fields, flags=flags, registry=_registered(model, config),
                actual_dispatch=None, consumption_proven=False, ownership_proven=False)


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
    expert = target.experts.routed_experts
    n=experts+shared
    if getattr(getattr(expert, 'router', None), 'eplb_state', None) is not None:
        n = expert.moe_config.num_experts
        require(not shared and n >= experts, 'MOE_ROUTER_MAPPING')
    local = getattr(dispatcher, 'num_experts_local', getattr(dispatcher, 'num_local_experts', None))
    if local is None and type(dispatcher).__name__ == 'TokenDispatcherWithMC2':
        require(ep_size > 1 and target.experts.routed_experts.ascend_expert_map is not None,
                'MC2_COMBINE_MAPPING_UNPROVEN')
        local = n // ep_size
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


def expert_methods(expert):
    """Route and combine read selection tensors, independently of the expert GEMM ABI."""
    outer = expert.quant_method
    inner = getattr(outer, 'quant_method', None)
    if inner is not None:
        return (outer, inner)
    owner = sys.modules.get(PREFIX+'routed_experts')
    require(type(outer) is getattr(owner, 'AscendUnquantizedFusedMoEMethod', None),
            'MOE_METHOD_UNSUPPORTED')
    return (outer,)


def sources(target,model,*,evidence=None,extra=None):
    """Observe the selected implementation once. No source bytes authorize a reader."""
    q4=model=='q4'
    owner={AMD:Q4_SOURCES[AMD],UPSTREAM:Q4_SOURCES[UPSTREAM]} if q4 else {MODEL:V41_SOURCES[MODEL]}
    if model=='dense':
        owner={type(target).__module__:None}
    expert=target.experts.routed_experts
    selected={type(o).__module__ for o in (expert.router,*expert_methods(expert))}
    required={k:v for k,v in SOURCES.get(model,{}).items()
              if k in selected or not ('.methods.' in k or k.endswith('fused_topk_router'))}
    required.update(owner)
    required.update(extra or {})
    for name in sorted(selected):
        required.setdefault(name, None)
    evidence = {} if evidence is None else evidence
    return {name:observe_source(sys.modules.get(name), name, (digest,) if digest else (), evidence)
            for name,digest in required.items()}


def check_call(fn, positional=(), keywords=()):
    """Validate the concrete inputs our hooks interpret, without running the op."""
    why = 'MOE_CALL:' + getattr(fn,'__name__','missing')
    require(callable(fn) and not inspect.iscoroutinefunction(fn),why)
    values = {k:object() for k in (*positional,*keywords)}
    try:
        bound = inspect.signature(fn).bind(*(values[k] for k in positional),
                                           **{k:values[k] for k in keywords})
    except (TypeError,ValueError) as exc:
        raise ValueError(why) from exc
    # *args or **kwargs alone do not prove that this version consumes a field.
    require(all(bound.arguments.get(k) is v for k,v in values.items()),why)


def inspect_path(mlp,model,branches=None):
    loaded=sys.modules
    run=mlp.experts
    expert=run.routed_experts
    router=expert.router
    chain = expert_methods(expert)
    for obj in (router, *chain):
        cls = type(obj)
        module = loaded.get(cls.__module__)
        require(module is not None and vars(module).get(cls.__name__) is cls,'MOE_CLASS_OWNER')
    if branches is None or 'all_gather' in branches:
        comm=gather_for(expert)
        require(type(comm) is loaded[PREFIX+'moe_comm_method'].AllGatherCommImpl and
                type(comm.token_dispatcher) is loaded[PREFIX+'token_dispatcher'].TokenDispatcherWithAllGather,
                'MOE_ALLGATHER_NOT_CONFIGURED')
    else:
        comm = next(iter(branches.values()))[0]
    require(type(expert) is loaded[PREFIX+'routed_experts'].AscendRoutedExperts and
            type(run) is loaded[PREFIX+'fused_moe'].AscendMoERunner, 'MOE_RUNNER')
    fused_mapping = (branches and 'fused_mc2' in branches and
                     (getattr(expert, 'log2phy', None) is not None or
                      getattr(router.eplb_state, 'expert_replica_routing_table', None) is not None))
    require(getattr(router,'tid2eid',None) is None and
            (fused_mapping or (router.eplb_state is None and not getattr(expert,'dynamic_eplb',False)
                               and not getattr(expert,'global_redundant_expert_num',0))),
            'MOE_ROUTER_MAPPING')
    require(type(run.is_internal_router) is bool and hasattr(mlp.gate, 'weight'), 'MOE_PRODUCER')
    if run.is_internal_router:
        require(run.gate is mlp.gate,'MOE_GATE_OWNER')
    if model=='dense':
        from .bindings.linear import calls,method
        edges=calls(method(mlp,'forward',('hidden_states',)))
        require('self.experts' in edges and (run.is_internal_router or
                any(k in edges for k in ('self.gate','F.linear','torch.nn.functional.linear'))),
                'MOE_DECLARED_READER')
    elif model=='q4':
        require(type(mlp) is loaded[AMD].Qwen4ExpSparseMoeBlock,'MOE_Q4_CLASS')
        _method(mlp,'forward',loaded[UPSTREAM].Qwen3NextSparseMoeBlock.forward)
    else:
        require(type(mlp) is loaded[MODEL].DeepseekV41MoE and not mlp.hash,'MOE_V41_CLASS')
        _method(mlp,'forward',loaded[MODEL].DeepseekV41MoE.forward)
    _method(router,'_select_experts',loaded[BASE].BaseRouter._select_experts)
    for obj,methods in ((run,('_apply_router_linear','_compute_router_logits') if run.is_internal_router else ()),
                        (expert,('_select_experts','forward_impl')),
                        (router,('_compute_routing',)),
                        (comm.token_dispatcher,('token_dispatch','token_combine')),
                        *((link,('apply',)) for link in chain),
                        (comm,('finalize',))):
        for name in methods:
            _method(obj,name,getattr(type(obj),name,None))
    if run.is_internal_router:
        check_call(run._apply_router_linear, ('router_input',))
        check_call(run._compute_router_logits, ('hidden_states','router_logits'))
    check_call(expert.forward_impl, keywords=('hidden_states','router_logits','input_ids'))
    check_call(router._select_experts, keywords=('hidden_states','router_logits','input_ids'))
    check_call(router._compute_routing, ('hidden_states','router_logits','indices_type'), ('input_ids',))
    check_call(expert._select_experts, keywords=('hidden_states','router_logits','enable_force_load_balance','input_ids'))
    for method in chain:
        check_call(method.apply, keywords=('layer','x','topk_weights','topk_ids',
                                           'shared_experts','shared_experts_input'))
    check_call(comm.token_dispatcher.token_dispatch, keywords=('token_dispatch_input',))
    check_call(comm.token_dispatcher.token_combine, keywords=('hidden_states','combine_metadata'))
    check_call(comm.finalize, keywords=('hidden_states','reduce_results','padded_hidden_states_shape'))
    require(callable(getattr(loaded.get('torch_npu'),'npu_moe_token_unpermute',None)),
            'MOE_OPERATOR:npu_moe_token_unpermute')
    return comm

def branch_methods(expert, role):
    from .bindings.combine import methods
    from .bindings.config import settings
    from .service_model_manifest import service
    if not settings():
        comm = gather_for(expert)
        return {'all_gather': (comm, comm.token_dispatcher)}
    if role is ORDER:
        role = ROUTING
    return methods(sys.modules[PREFIX+'moe_comm_method'], sys.modules[PREFIX+'token_dispatcher'],
                   expert.moe_config, service().roles['roles'][role.key]['adapters'])


def moe_candidate(runner,identity,role):
    from .bindings.adapters import LINEAR
    linear=identify(runner) is LINEAR
    q4=identify(runner) is Q4
    require(role in (ROUTING,OVERFLOW,ORDER) and (((linear or q4) and runner_api(runner)=='v2') or
            (identify(runner) is V41 and runner_api(runner) in ('v1','v2'))), 'MOE_PROFILE')
    adapter=DeclaredMoE if linear else Q4MoE if q4 else V41MoE
    from .bindings.router import linear_site
    site,target=linear_site(runner) if linear else target_layer(runner,q4)
    require([name for name,item in runner.model.named_modules(remove_duplicate=False)
             if item is target]==[site],'MOE_ALIAS')
    model=adapter.model
    evidence={}
    sources(target,model,evidence=evidence)
    expert=target.experts.routed_experts
    branches = branch_methods(expert, role)
    comm=inspect_path(target, model, branches)
    dispatcher=comm.token_dispatcher
    cfg=runner.vllm_config.model_config.hf_text_config
    n,shared,width=shape(target)
    if role is ORDER:
        require(width%32==0 and getattr(target.gate,'bias',None) is None and
                target.gate.weight.dtype in (torch.bfloat16,torch.float32), 'ROUTER_PRODUCT_LAYOUT')
    k=cfg.num_experts_per_tok
    require(0<k<=n and cfg.hidden_size==width and
            n==(cfg.num_experts if (linear or q4) else cfg.n_routed_experts)
            and all(token.top_k in (0, k+shared) for _,token in branches.values()) and
            ('all_gather' not in branches or dispatcher.top_k==k+shared), 'MOE_GEOMETRY')
    ep=identity['ep'] or [identity['rank']]
    if 'replica' in identity and len(identity['replica']['dp']) > 1:
        from .bindings.gathered import verify_layout
        if 'all_gather' in branches:
            verify_layout(identity,role,comm)
        adapter=GatheredDeclaredMoE if linear else GatheredQ4MoE if q4 else GatheredMoE
    else:
        require(identity['rank'] in ep and len(set(ep))==len(ep) and
                (len(ep)==1 or set(ep)==set(identity['tp'])),'MOE_GROUP')
    local=owning_range(target,dispatcher,len(ep),ep.index(identity['rank']))
    plan=dict(experts=n,routed=k,shared=shared,width=width,ep_size=len(ep),
              internal=target.experts.is_internal_router,selector=type(expert.router).__name__,
              quantization=type(expert_methods(expert)[-1]).__name__,
              consumer=role.reader(model),required_dispatch=type(dispatcher).__name__)
    if 'roles' in identity:
        plan['candidates'] = sorted(branches)
    if not (q4 or linear):
        end,_,replay=expert_domain(runner)
        plan['selection']=dict(axis='uncompressed',stop=end,replay=replay is not None)
    replica=adapter.operands(target)
    scope=dict(layout='expert_range',start=local[0],end=local[1])
    witness=location_identity(identity,site,adapter.__name__,scope,
                              dict(operands=replica,role=role.version,dispatch=plan))
    return dict(site=site,method=adapter.__name__,role=role.key,dispatch=plan,
                ownership=scope,witness=witness,replica=replica,upstream=evidence),target,adapter


class MoEBinding:
    def __init__(self,runner,module,ops,spec,*,measure=False):
        from .service_moe_call import Forward
        self._init_schedule(runner,module,ops,spec,measure)
        from .bindings.router import linear_site
        self.site,selected=(linear_site(runner) if self.model=='dense' else
                            target_layer(runner,self.model=='q4'))
        require(selected is module,'MOE_REBOUND')
        self.gate=module.gate.weight
        self.run=module.experts
        self.expert=self.run.routed_experts
        self.router=self.expert.router
        self.methods = expert_methods(self.expert)
        self.branches = branch_methods(self.expert, spec.role)
        self.comm=inspect_path(module, self.model, self.branches)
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
                tuple(map(id,expert_methods(self.expert))) == tuple(map(id,self.methods)) and
                self.expert.ascend_expert_map is self.mapped and
                getattr(self.expert,'log2phy',None) is self.log2phy and
                ('all_gather' not in self.branches or gather_for(self.expert) is self.comm)
                and self.comm.token_dispatcher is self.dispatcher
                and all(c.token_dispatcher is d for c, d in self.branches.values()))

    def attach(self):
        require(not self.pins and not self.steps,'D032_ALREADY_ATTACHED')
        try:
            self._bind(self.runner,'execute_model',self.execute)
            self._bind(self.runner,'prepare_inputs' if self.model!='v41' else '_prepare_inputs',self.prepare)
            self.path.install()
        except Exception:
            self.detach()
            raise

    def report(self):
        return dict(super().report(),role=self.spec.role.key,
                    reader=self.spec.role.reader(self.model),paths=dict(self.paths),
                    routing=self.path.proof.snapshot(),
                    consumed={k: p.snapshot() for k, p in self.path.consumed.items()})


class DeclaredMoE(MoEBinding,SqueezeV2):
    model='dense'


class Q4MoE(MoEBinding,SqueezeV2):
    model='q4'


class V41MoE(MoEBinding,SqueezeV1):
    model='v41'


class JoinedSchedule:
    """An independent schedule per engine with a single ordered EP group."""
    joins_dummy = True
    def __init__(self,*args,**kwargs):
        from .bindings.gathered import GatheredForward
        super().__init__(*args,**kwargs)
        self.path=GatheredForward(self)

    def report(self):
        return dict(super().report(),gathered=self.path.summary())


class GatheredDeclaredMoE(JoinedSchedule, DeclaredMoE):
    pass


class GatheredMoE(JoinedSchedule, V41MoE):
    pass


class GatheredQ4MoE(JoinedSchedule, Q4MoE):
    pass
