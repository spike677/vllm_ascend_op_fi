"""Shared expert gate precision. Only the selected staged activation is wrapped."""
import sys

import torch

from .quant_squeeze_v1 import SqueezeV1
from .quant_squeeze_v2 import SqueezeV2, _hash, require
from .service_admission import identify, location_identity, runner_api
from .service_catalogue import GATE
from .service_gate_call import GateCall
from .service_mlp import AMD, Q4_SOURCES, UPSTREAM, unsharded
from .service_moe import expert_domain, PREFIX
from .service_moe_sources import SOURCES
from .service_profiles import Q4, V41
from .service_qsa_input import _digest
from .service_text import _method, observe_source
from .service_v41_text import MODEL, SOURCES as DS_SOURCES


SHARED = PREFIX+'shared_experts'
MOE = PREFIX+'fused_moe'
ACTIVATION = 'vllm_ascend.ops.activation'
ACTIVATION_HASH = 'ade25ace4722c1ae01c684fc914135c2ef6bbd901958afa5e83614d86e30271d'
LAYOUTS = ('TENSOR_PARALLEL', 'SHARED_EXPERT_DATA_PARALLEL_ONLY')
A8 = 'A8_INT_FUSED'
LINEAR = 'LINEAR_WRAPPER'
SHARED_HASH = dict(q4='d8c966c74375c09a3524e2199a7b37b63197445e6b9dfef8fb2a550ea9f55c60',
                   v41='2892f5523cdbb3aba209654f2c9e0a8f5090406881dd94202a06b87ccc5f358a')


def select_gate(runner, q4, *, index=None):
    # Retain the reviewed Q4 shared expert. Avoid any V4.1 decoder replay remapping.
    stop = None if q4 else expert_domain(runner)[0]
    root,relative='language_model.model.layers',('mlp.shared_expert' if q4 else 'mlp.shared_experts')
    if index is not None:
        from .service_layer_roles import rules
        cfg=rules()[1]['q4']
        root,relative=cfg['root'],cfg['roles'][GATE.key]['path']
    for i in ([3 if index is None else index] if q4 else reversed(range(stop))):
        base = f'{root}.{i}'
        layer = runner.model.get_submodule(base)
        mlp = layer.mlp
        shared = getattr(mlp, relative.rsplit('.',1)[-1], None)
        if shared is None:
            continue
        run = mlp.experts
        controller = getattr(run,'ascend_shared_experts',None)
        if controller is None:
            continue
        require(layer.layer_idx==i and unsharded(layer,q4), 'GATE_SEQUENCE_MAPPING')
        require(controller.layer is shared and controller.moe_config is run.moe_config,
                'GATE_OWNER')
        name = base+'.'+relative
        require(runner.model.get_submodule(name) is shared,'GATE_SITE')
        return name,i,shared,controller,run,stop
    raise ValueError('GATE_STAGED_SHARED_EXPERT_MISSING')

def gate_candidate(runner, identity, *, index=None, evidence=None):
    model=identify(runner)
    q4=model is Q4
    require((q4 and runner_api(runner)=='v2') or (model is V41 and runner_api(runner)=='v1'),
            'GATE_RUNNER')
    adapter=Q4Gate if q4 else V41Gate
    require(index is None or (q4 and evidence is not None),'GATE_SCOPE')
    name,layer,shared,ctl,run,limit=select_gate(runner,q4,index=index)
    kind=adapter.model
    sources={SHARED:SHARED_HASH[kind], MOE:SOURCES[kind][MOE]}
    if q4:
        sources.update({AMD:Q4_SOURCES[AMD],UPSTREAM:Q4_SOURCES[UPSTREAM],
                        ACTIVATION:ACTIVATION_HASH})
    else:
        sources[MODEL]=DS_SOURCES[MODEL]
    for module, expected in sources.items():
        if evidence is None:
            require(_digest(sys.modules.get(module))==expected,'GATE_SOURCE:'+module)
        else:
            require(sys.modules.get(module) is not None,'GATE_MODULE:'+module)
            if module not in evidence['measured']:
                observe_source(sys.modules[module],module,(expected,),evidence)
    cls=sys.modules[SHARED].AscendSharedExperts
    require(type(run) is sys.modules[MOE].AscendMoERunner and type(ctl) is cls and
            ctl.situ_activation is None, 'GATE_IMPLEMENTATION')
    for method in ('_finish_shared_mlp','forward','parallel_mode','_prepare_local_dp_input',
                   '_select_mlp_path','enqueue_gate_up_after_router',
                   '_finish_linear_wrapped_mlp' if q4 else '_run_a8_int_mlp'):
        _method(ctl,method,getattr(cls,method))
    path=ctl._select_mlp_path().name
    layout=ctl.parallel_mode().name
    group=ctl.moe_config.tp_group
    tp=identity['tp']
    require(layout in LAYOUTS and list(group.ranks)==tp and len(tp)==group.world_size
            and tp.index(identity['rank'])==group.rank_in_group,'GATE_TP_LAYOUT')
    if q4:
        owner=sys.modules[ACTIVATION].AscendSiluAndMul
        require(path==LINEAR and type(shared.act_fn) is owner,'GATE_EXPECTED_BF16')
        _method(shared.act_fn,'forward_oot',owner.forward_oot)
    else:
        require(path==A8 and shared.gate_up_proj.weight.dtype == shared.down_proj.weight.dtype==torch.int8
                and shared.gate_up_proj.weight_scale_fp32.dtype==torch.float32 and
                callable(torch.ops._C_ascend.npu_dequant_swiglu_quant),'GATE_EXPECTED_A8')
    size=geometry(shared)
    tp_index=group.rank_in_group
    facts=dict(layer=layer,path=path,layout=layout,consumer=GATE.reader(kind),sources=sources,
               replay_start=limit,gate_up_width=size,owner=type(ctl).__name__)
    if evidence is not None:
        facts.pop('sources')
    scope=dict(layout=layout,member=tp_index,members=tp,paired_width=size)
    proof=adapter.operands(shared)
    # Resolve compares the replica field across the entire service. A column/row
    # shard has its own digest, committed by location_identity and the rank grant.
    replica = gate_replica(layout, proof)
    witness=location_identity(identity,name,adapter.__name__,scope,
                              dict(operands=proof,role=GATE.version,dispatch=facts))
    return dict(site=name,method=adapter.__name__,role=GATE.key,dispatch=facts,
                ownership=scope,witness=witness,operands=proof,replica=replica),shared,adapter


def gate_replica(layout, operands):
    require(layout in LAYOUTS, 'GATE_UNSUPPORTED_SHARD')
    if layout == 'SHARED_EXPERT_DATA_PARALLEL_ONLY':
        return operands
    # Retain the group schema equality check without comparing shard bytes.
    return {key:dict(shape=entry['shape'], dtype=entry['dtype'])
            for key,entry in operands.items()}


def geometry(shared):
    halves=shared.gate_up_proj.output_partition_sizes
    n=shared.down_proj.input_size_per_partition
    require(type(n) is int and n>0 and list(halves)==[n,n], 'GATE_SPLIT')
    return 2*n


def witnesses(module):
    tensors={}
    for side in ('gate_up_proj','down_proj'):
        layer=getattr(module,side)
        for key in ('weight','weight_scale','weight_scale_fp32'):
            value=getattr(layer,key,None)
            if value is not None:
                require(isinstance(value,torch.Tensor),'GATE_PARAMETER')
                tensors[side+'.'+key]=value
    require({'gate_up_proj.weight','down_proj.weight'}<=set(tensors),'GATE_WEIGHTS')
    return tensors


class GateBinding:
    def __init__(self,runner,module,ops,spec,*,measure=False,index=None):
        self._init_schedule(runner,module,ops,spec,measure)
        self.index=index
        self.site,_,shared,self.controller,self.experts,_=select_gate(runner,self.model=='q4',index=index)
        self.layout=self.controller.parallel_mode().name
        self.dispatch=self.controller._select_mlp_path().name
        self.fused=self.dispatch==A8
        self.width=geometry(module)
        self.hidden=runner.vllm_config.model_config.hf_text_config.hidden_size
        group=self.controller.moe_config.tp_group
        self.tp,self.member=group.world_size,group.rank_in_group
        self.group=group
        self.members=tuple(group.ranks) if index is not None else None
        self.coverage=dict(expected=[0]*self.tp,valid=0,changed=0,parts=0,empty=0)
        self.refs=witnesses(module)
        self.path=GateCall(self)
        require(shared is module and self.dispatch==(LINEAR if self.model=='q4' else A8)
                and self.bound(),'GATE_REBOUND')

    @staticmethod
    def operands(module):
        return {k:dict(shape=list(t.shape),dtype=str(t.dtype),sha256=_hash(t))
                for k,t in witnesses(module).items()}

    def bound(self):
        ctl=self.controller
        current=witnesses(self.module)
        return (self.runner.model.get_submodule(self.site) is self.module and
                self.experts.ascend_shared_experts is ctl and ctl.layer is self.module and
                self.refs.keys()==current.keys() and all(self.refs[k] is v for k,v in current.items())
                and ctl.moe_config.tp_group is self.group and self.layout in LAYOUTS
                and (self.index is None or (not ctl.moe_config.is_sequence_parallel
                    and tuple(self.group.ranks)==self.members))
                and (self.group.world_size,self.group.rank_in_group)==(self.tp,self.member)
                and ctl.parallel_mode().name==self.layout and ctl._select_mlp_path().name==self.dispatch
                and self.width==geometry(self.module))

    def attach(self):
        require(not self.pins and not self.steps,'D032_ALREADY_ATTACHED')
        try:
            self._bind(self.runner,'execute_model',self.execute)
            self._bind(self.runner,'prepare_inputs' if self.model=='q4' else '_prepare_inputs',self.prepare)
            self._bind(self.controller,'_finish_shared_mlp',self.path.finish_shared)
            if self.fused:
                self._bind(torch.ops._C_ascend,'npu_dequant_swiglu_quant',self.path.activation)
                self._bind(self.ops,'npu_quant_matmul',self.path.down_qmm)
            else:
                self._bind(self.ops,'npu_swiglu',self.path.activation)
        except Exception:
            self.detach()
            raise

    def report(self):
        return dict(super().report(),role=GATE.key,reader=GATE.reader(self.model),
                    layout=self.layout,path=self.dispatch,tp=self.tp,member=self.member,
                    gate=dict(self.coverage,expected=list(self.coverage['expected'])))


class Q4Gate(GateBinding,SqueezeV2):
    model='q4'


class V41Gate(GateBinding,SqueezeV1):
    model='v41'
