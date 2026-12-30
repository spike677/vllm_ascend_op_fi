"""V4.1 terminal shared projection. Verify the exact reader before substitution."""
import ast
import inspect
import sys
import textwrap

import torch

from .quant_squeeze_v1 import SqueezeV1
from .quant_squeeze_v2 import _hash, require
from .service_admission import identify, location_identity, runner_api
from .service_catalogue import NONFINITE, NONFINITE_NAME, CONTRACTS
from .service_gate import (A8, LAYOUTS, SHARED, SHARED_HASH, MOE, SOURCES,
                           MODEL, DS_SOURCES, gate_replica, geometry)
from .service_mlp import unsharded
from .service_moe import expert_domain
from .service_profiles import V41
from .service_qsa_input import observe_modules
from .service_text import _method

REPLAY = 'vllm_ascend.models.deepseek_v41.decoder_replay_layers'
REPLAY_SHA = '8c03e8d66d39609b8987c4065825c76b163db79ed9b824d4b8ecd5890d3fc944'


def terminal(runner, *, replay_source=False):
    start, body, replay = expert_domain(runner)
    depth = body.end_layer
    # The nested decoder context can restart the MoE cursor at zero.
    # Only observe this extra source inside the last logical runner.
    index = depth-1-start if replay_source else depth-1
    require(0 <= index < depth, 'NONFINITE_LAYER')
    root = f'language_model.model.layers.{index}'
    layer = runner.model.get_submodule(root)
    shared = layer.mlp.shared_experts
    experts = layer.mlp.experts
    controller = experts.ascend_shared_experts
    require(layer.layer_idx == index and unsharded(layer, False)
            and shared is not None and getattr(shared,'expert_gate',None) is None
            and controller.layer is shared and controller.moe_config is experts.moe_config
            and controller.situ_activation is None, 'NONFINITE_TERMINAL_SHARED')
    path = root+'.mlp.shared_experts.down_proj'
    require(runner.model.get_submodule(path) is shared.down_proj, 'NONFINITE_DOWN_IDENTITY')
    return path, shared, experts, controller, start, replay, depth


def alternate(runner, domain):
    if domain[5] is None:
        return None
    alt = terminal(runner, replay_source=True)
    ctl, other = domain[3], alt[3]
    require(other is not ctl and alt[2] is not domain[2]
            and type(other) is type(ctl) and type(alt[2]) is type(domain[2])
            and other.moe_config.tp_group is ctl.moe_config.tp_group
            and other.parallel_mode() == ctl.parallel_mode()
            and other._select_mlp_path() == ctl._select_mlp_path()
            and geometry(alt[1]) == geometry(domain[1]), 'NONFINITE_REPLAY_DOMAIN')
    return alt


def params(projection):
    return {k:getattr(projection,k) for k in ('weight','weight_scale','weight_scale_fp32')
            if getattr(projection,k,None) is not None}


def shared_add_edge(method):
    """Verify the two returned additions without pinning unrelated statements."""
    node=ast.parse(textwrap.dedent(inspect.getsource(method))).body[0]
    def plain(value):
        return (isinstance(value,ast.BinOp) and isinstance(value.op,ast.Add) and
                {ast.unparse(value.left),ast.unparse(value.right)}=={'shared_output','fused_output'})
    def foreach(value):
        return (isinstance(value,ast.Subscript) and isinstance(value.slice,ast.Constant)
                and value.slice.value==0 and isinstance(value.value,ast.Call)
                and ast.unparse(value.value.func)=='torch._foreach_add'
                and not value.value.keywords
                and [ast.unparse(arg) for arg in value.value.args]==['[shared_output]','[fused_output]'])
    gates=[n for n in node.body if isinstance(n,ast.If)
           and ast.unparse(n.test)=='self._plain_tail_add']
    require(len(gates)==1,'NONFINITE_SHARED_ADD')
    gate=gates[0]
    yes=[n for n in gate.body if isinstance(n,ast.Return)]
    no=[n for n in (gate.orelse or node.body[node.body.index(gate)+1:]) if isinstance(n,ast.Return)]
    require(len(yes)==len(no)==1 and plain(yes[0].value) and foreach(no[0].value)
            and {n for n in ast.walk(node) if isinstance(n,ast.Return)}=={yes[0],no[0]}
            and not any(isinstance(n,ast.Name) and n.id in ('shared_output','fused_output')
                        and not isinstance(n.ctx,ast.Load) for n in ast.walk(node)), 'NONFINITE_SHARED_ADD')


def tail_reader(run):
    """Locate the actual last shared operand, including eager tensor add."""
    from .bindings.interfaces import edge, review
    fused = '_maybe_fused_muls_add'
    combine = '_combine_shared_and_routed_output'
    if not hasattr(run, fused):
        return None, 'torch._foreach_add'
    cls = type(run)
    _method(run, fused, getattr(cls, fused))
    fields = 'self shared_output fused_output'
    review(run.forward, edge('self hidden_states router_logits', 'self._maybe_fused_muls_add'))
    review(getattr(run, fused), edge(fields,
           'torch.ops.vllm.muls_add(fused_output, shared_output, self.routed_scaling_factor)',
           'self._combine_shared_and_routed_output(shared_output, fused_output)',
           keywords='defer_add_input'))
    require(not run._megamoe_shared_expert_fused, 'FUSED_SOURCE_UNEXPOSED')
    if run._explicit_muls_add:
        return fused, 'torch.ops.vllm.muls_add'
    _method(run, combine, getattr(cls, combine))
    review(getattr(run, combine), edge(fields, 'torch._foreach_add([shared_output], [fused_output])'))
    shared_add_edge(getattr(cls,combine))
    return combine, 'Tensor.__add__' if run._plain_tail_add else 'torch._foreach_add'


def candidate(runner, identity):
    require(identify(runner) is V41 and runner_api(runner) in ('v1','v2'), 'NONFINITE_MODEL')
    site, shared, run, ctl, start, replay, depth = terminal(runner)
    sources = {MODEL:DS_SOURCES[MODEL], SHARED:SHARED_HASH['v41'], MOE:SOURCES['v41'][MOE]}
    if replay is not None:
        sources[REPLAY] = REPLAY_SHA
    evidence = observe_modules(sources)
    if replay is not None:
        require(type(replay) is sys.modules[REPLAY].AscendDecoderReplayLayers
                and replay.sequence_parallel is False, 'NONFINITE_REPLAY_IMPLEMENTATION')
    cls = sys.modules[SHARED].AscendSharedExperts
    runner_cls = sys.modules[MOE].AscendMoERunner
    require(type(run) is runner_cls and type(ctl) is cls, 'NONFINITE_EXPERT_IMPLEMENTATION')
    for method in ('_finish_shared_mlp','forward','_run_a8_int_mlp','parallel_mode',
                   '_prepare_local_dp_input','_finalize_local_dp_output','_select_mlp_path'):
        _method(ctl,method,getattr(cls,method))
    for method in ('forward','_maybe_reduce_shared_expert_output'):
        _method(run,method,getattr(runner_cls,method))
    path, layout = ctl._select_mlp_path().name, ctl.parallel_mode().name
    group = ctl.moe_config.tp_group
    ranks = identity['tp']
    require(path == A8 and layout in LAYOUTS and list(group.ranks)==ranks
            and group.world_size == len(ranks) and ranks[group.rank_in_group]==identity['rank'],
            'NONFINITE_TP_LAYOUT')
    down = shared.down_proj
    width = geometry(shared)//2
    hidden = runner.vllm_config.model_config.hf_text_config.hidden_size
    require(down.weight.shape == (width,hidden) and down.weight.dtype == torch.int8
            and down.weight_scale.numel()==hidden and torch.isfinite(down.weight_scale).all().item(),
            'NONFINITE_DOWN_LAYOUT')
    proof = V41Nonfinite.operands(down)
    dispatch = dict(layer=depth-1,depth=depth,path=path,layout=layout,consumer=NONFINITE.reader('v41'),
                    reader=tail_reader(run)[1],sources=sorted(sources),replay_start=start,intermediate=width,hidden=hidden,
                    columns=CONTRACTS[NONFINITE_NAME].gain)
    alt = alternate(runner, terminal(runner))
    if alt:
        _method(alt[3], 'forward', cls.forward)
        other = V41Nonfinite.operands(alt[1].down_proj)
        require(other.keys()==proof.keys() and all(other[k]['shape']==proof[k]['shape']
                and other[k]['dtype']==proof[k]['dtype'] for k in proof), 'NONFINITE_REPLAY_SHARD')
        dispatch['replay_source'] = alt[0]
        dispatch['replay_replica'] = gate_replica(layout, other)
    owner = dict(layout=layout,member=group.rank_in_group,members=ranks)
    method = V41Nonfinite.__name__
    witness = location_identity(identity,site,method,owner,
                                dict(operands=proof,replay_operands=other if alt else None,role=NONFINITE.version,dispatch=dispatch))
    return dict(site=site,method=method,role=NONFINITE.key,dispatch=dispatch,ownership=owner,
                witness=witness,operands=proof,upstream=evidence,replica=gate_replica(layout,proof)),down,V41Nonfinite


class V41Nonfinite(SqueezeV1):
    model = 'v41'

    @staticmethod
    def operands(module):
        return {k:dict(shape=list(t.shape),dtype=str(t.dtype),sha256=_hash(t))
                for k,t in params(module).items()}

    def __init__(self, runner, module, ops, spec, *, measure=False):
        from .service_nonfinite_call import SharedRead
        self._init_schedule(runner,module,ops,spec,measure)
        self.domain = terminal(runner)
        self.site,self.shared,self.experts,self.ctl,_,self.replay,_ = self.domain
        self.group = self.ctl.moe_config.tp_group
        self.members = tuple(self.group.ranks)
        self.member = self.group.rank_in_group
        self.layout = self.ctl.parallel_mode().name
        self.alt = alternate(runner,self.domain)
        self.alt_refs = params(self.alt[1].down_proj) if self.alt else {}
        self.alt_before = self.operands(self.alt[1].down_proj) if self.alt else None
        self.origins = {}
        self.refs = params(module)
        self.tail, self.reader = tail_reader(self.experts)
        self.hooks = SharedRead(self)
        self.joins = self.changed = 0
        require(self.bound(), 'NONFINITE_DOWN_BINDING')

    def bound(self):
        refs = params(self.module)
        if self.alt:
            current = alternate(self.runner, self.domain)
            if current != self.alt:
                return False
            other = params(current[1].down_proj)
            if other.keys()!=self.alt_refs.keys() or any(other[k] is not x for k,x in self.alt_refs.items()):
                return False
        return (terminal(self.runner)==self.domain and self.shared.down_proj is self.module
                and refs.keys()==self.refs.keys() and all(t is refs[k] for k,t in self.refs.items())
                and self.ctl._select_mlp_path().name==A8 and self.ctl.parallel_mode().name==self.layout
                and self.layout in LAYOUTS and self.group is self.ctl.moe_config.tp_group
                and self.group.rank_in_group==self.member and tuple(self.group.ranks)==self.members)

    def attach(self):
        require(not self.pins and not self.steps and self.bound(), 'NONFINITE_ATTACH')
        try:
            self._bind(self.runner,'execute_model',self.execute)
            self._bind(self.runner,'_prepare_inputs',self.prepare)
            self._bind(self.experts,'forward',self.hooks.experts)
            self._bind(self.ctl,'forward',self.hooks.shared)
            if self.alt:
                self._bind(self.alt[3],'forward',self.hooks.shared)
            self._bind(self.ops,'npu_quant_matmul',self.hooks.qmm)
            self._bind(self.experts,'_maybe_reduce_shared_expert_output',self.hooks.reduce)
            if self.tail is None:
                self._bind(torch,'_foreach_add',self.hooks.add)
            else:
                self._bind(self.experts,self.tail,self.hooks.tail)
        except Exception:
            self.detach()
            raise

    def detach(self):
        super().detach()
        if self.alt:
            require(self.operands(self.alt[1].down_proj)==self.alt_before,'NONFINITE_REPLAY_BYTES')

    def report(self):
        return dict(super().report(),role=NONFINITE.key,reader=NONFINITE.reader(self.model),
                    nonfinite=dict(arithmetic=getattr(self,'arithmetic',None),reader=self.reader,member=self.member,members=list(self.members),layout=self.layout,
                                   origins=self.origins,joined=self.joins,changed=self.changed,stage='projection_output',
                                   received_rows=self.completed))
