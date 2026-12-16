"""V4.1 terminal shared projection. Verify the exact reader before substitution."""
import sys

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
from .service_qsa_input import _digest
from .service_text import _method

REPLAY = 'vllm_ascend.models.deepseek_v41.decoder_replay_layers'
REPLAY_SHA = '8c03e8d66d39609b8987c4065825c76b163db79ed9b824d4b8ecd5890d3fc944'


def terminal(runner):
    start, body, replay = expert_domain(runner)
    depth = body.end_layer
    root = f'language_model.model.layers.{depth-1}'
    layer = runner.model.get_submodule(root)
    shared = layer.mlp.shared_experts
    experts = layer.mlp.experts
    controller = experts.ascend_shared_experts
    require(layer.layer_idx == depth-1 and unsharded(layer, False)
            and shared is not None and getattr(shared,'expert_gate',None) is None
            and controller.layer is shared and controller.moe_config is experts.moe_config
            and controller.situ_activation is None, 'NONFINITE_TERMINAL_SHARED')
    path = root+'.mlp.shared_experts.down_proj'
    require(runner.model.get_submodule(path) is shared.down_proj, 'NONFINITE_DOWN_IDENTITY')
    return path, shared, experts, controller, start, replay, depth


def params(projection):
    return {k:getattr(projection,k) for k in ('weight','weight_scale','weight_scale_fp32')
            if getattr(projection,k,None) is not None}


def candidate(runner, identity):
    require(identify(runner) is V41 and runner_api(runner)=='v1', 'NONFINITE_MODEL')
    site, shared, run, ctl, start, replay, depth = terminal(runner)
    sources = {MODEL:DS_SOURCES[MODEL], SHARED:SHARED_HASH['v41'], MOE:SOURCES['v41'][MOE]}
    if replay is not None:
        sources[REPLAY] = REPLAY_SHA
    for name, expected in sources.items():
        require(_digest(sys.modules.get(name)) == expected, 'NONFINITE_SOURCE:'+name)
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
                    sources=sources,replay_start=start,intermediate=width,hidden=hidden,
                    columns=CONTRACTS[NONFINITE_NAME].gain)
    owner = dict(layout=layout,member=group.rank_in_group,members=ranks)
    method = V41Nonfinite.__name__
    witness = location_identity(identity,site,method,owner,
                                dict(operands=proof,role=NONFINITE.version,dispatch=dispatch))
    return dict(site=site,method=method,role=NONFINITE.key,dispatch=dispatch,ownership=owner,
                witness=witness,operands=proof,replica=gate_replica(layout,proof)),down,V41Nonfinite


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
        self.refs = params(module)
        self.hooks = SharedRead(self)
        self.joins = self.changed = 0
        require(self.bound(), 'NONFINITE_DOWN_BINDING')

    def bound(self):
        refs = params(self.module)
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
            self._bind(self.ops,'npu_quant_matmul',self.hooks.qmm)
            self._bind(self.experts,'_maybe_reduce_shared_expert_output',self.hooks.reduce)
            self._bind(torch,'_foreach_add',self.hooks.add)
        except Exception:
            self.detach()
            raise

    def report(self):
        return dict(super().report(),role=NONFINITE.key,reader=NONFINITE.reader(self.model),
                    nonfinite=dict(member=self.member,members=list(self.members),layout=self.layout,
                                   joined=self.joins,changed=self.changed,stage='projection_output',
                                   received_rows=self.completed))
