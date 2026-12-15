"""Select the live reader independently for each reviewed text role."""
import sys

import torch

from .quant_squeeze_v2 import SqueezeV2, _hash, require
from .service_admission import identify, location_identity, runner_api
from .service_catalogue import NORM, ROTARY
from .service_prepared_text import PreparedText, select
from .service_profiles import Q4, V41
from .service_qsa_input import OWNER, PATHS, QSA, SOURCES, _digest, capability_state

PREPARED = 'vllm_ascend.models.qwen4_exp.input_adapter'
UPSTREAM = 'vllm.model_executor.models.qwen3_next'
CAPS = 'vllm_ascend.models.qwen4_exp.capabilities'
DEVICE = 'vllm_ascend.device.hardware_profile'
LAYER = 'vllm_ascend.ops.layernorm'
CUSTOM = 'vllm.model_executor.custom_op'
DEVICE_OP = 'vllm_ascend.device.device_op'
COMMON = {
    PREPARED: 'bdda88340c7918236214e1d63fed58f90ad5e32cbe32fa671f9394b10c19bc10',
    UPSTREAM: '283ab0fae113d8521801ad8920138b6f91bc512d2f7ababfd84362136c139a7b',
    CAPS: SOURCES[CAPS],
    DEVICE: SOURCES[DEVICE],
    'vllm.models.qwen4_exp.amd.qsa': SOURCES['vllm.models.qwen4_exp.amd.qsa'],
}
NORM_DEPS = {
    LAYER: 'b2f3aba8afed740303af5668067d6a58ce5581e6918ff57b6fc3783cba4b6d86',
    CUSTOM: '6a73aaf4cc3252120024ac267e098465ad0a5c7d8c2475d0c0bf5f5cd86c180c',
    DEVICE_OP: '3cf0a262953fe54beee3f86ab4bec8c7868fcc58731ef4a5d6dac92b0a2086a8',
}


def _method(obj, name, expected):
    bound = getattr(obj, name, None)
    require(getattr(bound, '__self__', None) is obj and
            getattr(bound, '__func__', None) is expected, 'TEXT_METHOD_DRIFT:'+name)


def dispatch(owner, role):
    registered = sys.modules
    qsa = registered.get(QSA)
    sha = _digest(qsa)
    require(sha in PATHS, 'QSA_SOURCE_UNREVIEWED')
    deps = {**COMMON, **(NORM_DEPS if role == NORM else {})}
    for module, expected in deps.items():
        require(_digest(registered.get(module)) == expected, 'TEXT_SOURCE_DRIFT:'+module)
    host = qsa.AscendQwen4ExpQSAAttention
    prepared = registered[PREPARED]._Qwen4ExpPreparedRotaryEmbedding
    require(type(owner) is host and type(owner.rotary_emb) is prepared, 'TEXT_OWNER_DRIFT')
    _method(owner, 'forward', host.forward)
    _method(owner, '_project_qkv_gate', host._project_qkv_gate)
    _method(owner, '_main_fused_norm_rope_eligible', host._main_fused_norm_rope_eligible)
    require(super(host, owner)._project_qkv_gate.__func__ is
            registered[UPSTREAM].Qwen3NextAttention._project_qkv_gate, 'TEXT_PARENT_METHOD')
    _method(owner.rotary_emb, 'forward', prepared.forward)
    _method(owner.rotary_emb, '_forward_prepared', prepared._forward_prepared)
    if role == NORM:
        norm = owner.q_norm
        layer = registered[LAYER]
        require(type(norm) is layer.AscendGemmaRMSNorm and
                layer.DeviceOperator is registered[DEVICE_OP].DeviceOperator, 'TEXT_NORM_IMPL')
        _method(norm, 'forward', registered[CUSTOM].CustomOp.forward)
        _method(norm, '_forward_method', layer.AscendGemmaRMSNorm.forward_oot)
    _, hot = capability_state(qsa, registered[CAPS], registered[DEVICE])
    require(type(owner.use_fused_qk_norm_rope_gate) is bool, 'TEXT_PARENT_UNKNOWN')
    return dict(qsa=sha, hot=hot, parent_fused=owner.use_fused_qk_norm_rope_gate,
                sources=deps, consumer=role.reader('q4'))


def q4_heads(runner, owner, identity):
    tp, rank = identity['tp'], identity['rank']
    cfg = runner.vllm_config.model_config.hf_text_config
    heads, kv, world = cfg.num_attention_heads, cfg.num_key_value_heads, len(tp)
    require(world == runner.vllm_config.parallel_config.tensor_parallel_size and
            rank in tp and len(set(tp)) == world and heads > 0 and kv > 0 and
            heads % world == 0 and (kv % world == 0 or world % kv == 0) and
            owner.head_dim == cfg.head_dim == 256 and
            owner.num_heads == heads//world and owner.num_kv_heads == max(1, kv//world),
            'TEXT_HEAD_LAYOUT')
    index = tp.index(rank)
    start = index*kv//world
    return dict(layout='q_k_heads', q=[index*owner.num_heads,(index+1)*owner.num_heads],
                kv=[start,start+owner.num_kv_heads], dim=owner.head_dim)


class Q4Text(SqueezeV2):
    """Share the scheduler, binding and audit, without touching QMM operands."""
    def __init__(self, runner, module, ops, spec, *, measure=False):
        self._init_schedule(runner, module, ops, spec, measure)
        self.owner = runner.model.get_submodule(OWNER)
        self.path = PreparedText(self, self.owner)
        self.tensor = self._operand(module)
        self.fused_steps = 0
        require(self.bound(), 'TEXT_REBOUND')

    @staticmethod
    def _operand(module):
        if type(module).__name__ == 'AscendGemmaRMSNorm':
            return module.weight
        return module.cos_sin_cache

    @classmethod
    def operands(cls, module):
        value = cls._operand(module)
        return dict(shape=list(value.shape), dtype=str(value.dtype), sha256=_hash(value),
                    epsilon=getattr(module, 'variance_epsilon', None))

    def bound(self):
        return (self.runner.model.get_submodule(OWNER) is self.owner
                and self.owner.rotary_emb is self.path.rot
                and (self.spec.role == ROTARY and self.module is self.path.rot
                     or self.spec.role == NORM and self.owner.q_norm is self.path.norm is self.module)
                and self._operand(self.module) is self.tensor)

    def attach(self):
        require(not self.pins and not self.steps, 'D032_ALREADY_ATTACHED')
        try:
            self._bind(self.runner, 'execute_model', self.execute)
            self._bind(self.runner, 'prepare_inputs', self.prepare)
            self._bind(self.owner, '_main_fused_norm_rope_eligible', self.observe_branch)
            self.path.attach()
        except Exception:
            self.detach()
            raise

    def observe_branch(self, base, *args, **kwargs):
        # Keep the exact framework result. The fused call bypasses both hooks.
        result = base(*args, **kwargs)
        if self.path.in_step() and result:
            self.fused_steps += 1
            self.path.failure(ValueError('TEXT_FUSED_REQUIRES_SEPARATE_CONSUMER'))
        return result

    def execute(self, base, scheduler_output, *args, **kwargs):
        self.path.refused = False

        def forward(*a, **kw):
            result = base(*a, **kw)
            if self.pending is not None:
                self.path.failure(ValueError('TEXT_NORM_NOT_CONSUMED'))
            return result

        return super().execute(forward, scheduler_output, *args, **kwargs)

    def report(self):
        return dict(super().report(), role=self.spec.role.key, fused_steps=self.fused_steps,
                    reader=self.spec.role.reader('q4'))


def text_candidate(runner, identity, role):
    require(role in (NORM, ROTARY), 'SERVICE_ROLE_UNKNOWN')
    model,api = identify(runner),runner_api(runner)
    if model is V41 and api=='v1' and role==ROTARY:
        from .service_v41_rotary import rotary_candidate
        return rotary_candidate(runner,identity)
    if model is V41 and api=='v1' and role==NORM:
        from .service_v41_text import norm_candidate
        return norm_candidate(runner,identity)
    require(model is Q4 and api=='v2', 'TEXT_ADAPTER_UNAVAILABLE')
    owner = select(runner, OWNER, 'norm_output' if role==NORM else 'previous_position')
    plan = dispatch(owner, role)
    require(plan['parent_fused'] is False, 'TEXT_PARENT_FUSED')
    ownership = q4_heads(runner, owner, identity)
    child = 'q_norm' if role == NORM else 'rotary_emb'
    site = OWNER+'.'+child
    target = runner.model.get_submodule(site)
    require(target is getattr(owner,child), 'TEXT_CHILD_DRIFT')
    adapter = Q4Text
    operands = adapter.operands(target)
    proof = location_identity(identity, site, adapter.__name__, ownership,
                              dict(operands=operands, role=role.version, dispatch=plan))
    return (dict(site=site, method=adapter.__name__, role=role.key, dispatch=plan,
                 ownership=ownership, witness=proof, replica=operands), target, adapter)
