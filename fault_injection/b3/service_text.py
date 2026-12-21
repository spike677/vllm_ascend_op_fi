"""Select the live reader independently for each reviewed text role."""
import inspect
import sys

import torch

from .quant_squeeze_v2 import SqueezeV2, _hash, require
from .service_admission import identify, location_identity, runner_api
from .service_catalogue import NORM, ROTARY
from .service_prepared_text import PreparedText, select
from .service_profiles import Q4, V41
from .service_qsa_input import OWNER, PATHS, QSA, SOURCES, _digest, capability_state, observe_source

PREPARED = 'vllm_ascend.models.qwen4_exp.input_adapter'
UPSTREAM = 'vllm.model_executor.models.qwen3_next'
CAPS = 'vllm_ascend.models.qwen4_exp.capabilities'
DEVICE = 'vllm_ascend.device.hardware_profile'
LAYER = 'vllm_ascend.ops.layernorm'
CUSTOM = 'vllm.model_executor.custom_op'
DEVICE_OP = 'vllm_ascend.device.device_op'
QSA_BASE = 'vllm.models.qwen4_exp.amd.qsa'
JOINT = '_project_qkv_indexer_gate'
TEXT_INTERFACE = 'q4.prepared.qk.1'
COMMON = {
    PREPARED: 'bdda88340c7918236214e1d63fed58f90ad5e32cbe32fa671f9394b10c19bc10',
    UPSTREAM: '283ab0fae113d8521801ad8920138b6f91bc512d2f7ababfd84362136c139a7b',
    CAPS: SOURCES[CAPS],
    DEVICE: SOURCES[DEVICE],
    QSA_BASE: SOURCES[QSA_BASE],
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


def _companion_sources(qsa):
    # The cache and attention adapters have their own producer checks and
    # shared dispatch format. Text evidence cannot authorize a cache write.
    sha = _digest(qsa)
    require(sha in PATHS, 'QSA_SOURCE_UNREVIEWED')
    for module, expected in COMMON.items():
        require(_digest(sys.modules.get(module)) == expected, 'TEXT_SOURCE_DRIFT:'+module)
    return dict(qsa=sha, sources=COMMON.copy())


def _call(fn, *parameters):
    # Probe the positional contract without executing any model operation.
    try:
        call = inspect.signature(fn).bind(*(None for _ in parameters))
    except (ValueError, TypeError):
        raise ValueError('TEXT_CALL:'+parameters[0]) from None
    require(not inspect.iscoroutinefunction(fn) and tuple(call.arguments) == parameters,
            'TEXT_CALL:'+parameters[0])


def projection_mode(owner):
    flags = dict(fused_weights=owner.fuse_indexer_projection,
                 shared_prepare=owner.use_fused_qsa_prepare,
                 joint=callable(getattr(owner, JOINT, None)))
    require(all(type(value) is bool for value in flags.values())
            and (flags['joint'] or not flags['fused_weights']), 'TEXT_PROJECTION_MODE')
    return flags


def _text_interface(owner, role, qsa, parent):
    require(qsa.upstream_qsa is sys.modules[QSA_BASE] and
            isinstance(owner, qsa.upstream_qsa.Qwen4ExpQSAAttention), 'TEXT_QSA_BASE')
    _call(owner.forward, 'positions', 'hidden_states')
    _call(owner._project_qkv_gate, 'qkv', 'positions')
    _call(parent, 'qkv', 'positions')
    _call(owner._main_fused_norm_rope_eligible, 'qkv', 'positions')
    _call(owner.rotary_emb.forward, 'positions', 'query', 'key')
    _call(owner.rotary_emb._forward_prepared, 'positions', 'query', 'key')
    mode = projection_mode(owner)
    if mode['joint']:
        _method(owner, JOINT, getattr(type(owner), JOINT))
        _call(getattr(owner, JOINT), 'projection', 'positions', 'gate_out')
    if role == NORM:
        require(owner.q_norm is not owner.k_norm, 'TEXT_NORM_ALIAS')
        _call(owner.q_norm._forward_method, 'x')
        op = getattr(sys.modules[DEVICE_OP].DeviceOperator, 'npu_gemma_rms_norm', None)
        _call(op, 'x', 'weight', 'variance_epsilon')
    return dict(interface=TEXT_INTERFACE, projection=mode)


def dispatch(owner, role, *, cache_evidence=None):
    registered = sys.modules
    qsa = registered.get(QSA)
    if role in (NORM, ROTARY):
        deps = {**COMMON, **(NORM_DEPS if role == NORM else {})}
        require(qsa is not None and all(registered.get(k) is not None for k in deps),
                'TEXT_DEPENDENCY_MISSING')
        evidence = {}
        observe_source(qsa, QSA, PATHS, evidence)
        for module, expected in deps.items():
            observe_source(registered[module], module, (expected,), evidence)
        fields = dict(upstream=evidence)
    elif cache_evidence is not None:
        from .service_catalogue import MAIN_CACHE, DESTINATION, KEY_MASS
        require(role in (MAIN_CACHE, DESTINATION, KEY_MASS) and qsa is not None
                and all(registered.get(k) is not None for k in COMMON),
                'CACHE_DEPENDENCY_MISSING')
        if QSA not in cache_evidence.get('measured',{}):
            observe_source(qsa, QSA, PATHS, cache_evidence)
            for module, expected in COMMON.items():
                observe_source(registered[module], module, (expected,), cache_evidence)
        fields = {}
    else:
        fields = _companion_sources(qsa)
    host = qsa.AscendQwen4ExpQSAAttention
    prepared = registered[PREPARED]._Qwen4ExpPreparedRotaryEmbedding
    require(type(owner) is host and type(owner.rotary_emb) is prepared, 'TEXT_OWNER_DRIFT')
    _method(owner, 'forward', host.forward)
    _method(owner, '_project_qkv_gate', host._project_qkv_gate)
    _method(owner, '_main_fused_norm_rope_eligible', host._main_fused_norm_rope_eligible)
    parent = super(host, owner)._project_qkv_gate
    require(parent.__func__ is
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
    if role in (NORM, ROTARY):
        fields.update(_text_interface(owner, role, qsa, parent))
    return dict(**fields, hot=hot, parent_fused=owner.use_fused_qk_norm_rope_gate,
                consumer=role.reader('q4'))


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


def _joint_rows(owner, result, projection, positions, gate_out, index_projection=None):
    """The joint QKV/index preparation returns an already rotated Q and packed KV.

    Check the actual call, including separate projection inputs. Neither shared
    quantization nor the presence of a fourth weight slice proves this path.
    """
    error = 'TEXT_JOINT_REQUIRES_SEPARATE_CONSUMER'
    h, d = owner.indexer.index_n_heads, owner.indexer.index_head_dim
    q, kv = owner.num_heads * owner.head_dim, owner.num_kv_heads * owner.head_dim
    main, index = 2 * (q + kv), (h + 1) * d
    require(owner.attn_output_gate is True and h > 0 and d > 0 and d % 2 == 0
            and isinstance(projection, torch.Tensor) and projection.ndim == 2, error)
    n = projection.shape[0]

    def check(t, shape, dtype=torch.bfloat16):
        require(isinstance(t, torch.Tensor) and t.shape == shape and t.device == projection.device
                and t.dtype == dtype and t.is_contiguous(), error)

    if owner.fuse_indexer_projection:
        require(index_projection is None and getattr(owner.indexer, 'index_qk_proj', None) is None
                and (owner.main_qkv_size, owner.index_qk_size) == (main, index), error)
        check(projection, (n, main + index))
    else:
        require(owner.use_fused_qsa_prepare and owner.indexer.index_qk_proj is not None, error)
        check(projection, (n, main))
        check(index_projection, (n, index))
    check(gate_out, (n, owner.num_heads, owner.head_dim))
    require(isinstance(positions, torch.Tensor) and positions.shape in ((n,), (3, n))
            and positions.device == projection.device and positions.dtype in (torch.int32, torch.int64)
            and isinstance(result, tuple) and len(result) == 5, error)
    for t, shape in zip(result[:4], ((n, q), (n, 2, kv), (n, h, d), (n, 1, d))):
        check(t, shape)
    check(result[4], (n, d // 2 + 3), torch.int32)
    return n


class Q4Text(SqueezeV2):
    """Share the scheduler, binding and audit, without touching QMM operands."""
    joint_excluded = 0

    def __init__(self, runner, module, ops, spec, *, measure=False):
        self._init_schedule(runner, module, ops, spec, measure)
        self.owner = runner.model.get_submodule(OWNER)
        self.path = PreparedText(self, self.owner)
        self.tensor = self._operand(module)
        self.inside = self.fused = False
        self.fused_steps = self.joint_steps = 0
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
            if callable(getattr(self.owner, JOINT, None)):
                self._bind(self.owner, JOINT, self.observe_joint)
            if hasattr(self.owner, '_project_qkv_gate'):
                self._bind(self.owner, '_project_qkv_gate', self.project)
        except Exception:
            self.detach()
            raise

    def project(self, base, *args, **kwargs):
        if not PreparedText.in_step(self.path):
            return base(*args, **kwargs)
        require(not self.inside, 'TEXT_NESTED_PROJECTION')
        self.inside = True
        try:
            return base(*args, **kwargs)
        finally:
            self.inside = False

    def _fused(self, error):
        if not self.fused:
            self.fused = True
            self.fused_steps += 1
            self.path.failure(ValueError(error))

    def observe_joint(self, base, *args, **kwargs):
        if not PreparedText.in_step(self.path):
            return base(*args, **kwargs)
        self.joint_steps += 1
        index = getattr(self, 'active_index', None)
        error = 'TEXT_JOINT_REQUIRES_SEPARATE_CONSUMER'
        if self.spec.role != NORM or index is None or self.inside or self.pending is not None:
            self._fused(error)
            return base(*args, **kwargs)
        self.joint_active = True
        try:
            result = base(*args, **kwargs)
        finally:
            self.joint_active = False
        if self.first_failure:
            return result
        try:
            plan = self.dispatches[index]
            require(self.bound() and plan['hot'] and plan['projection'] == projection_mode(self.owner)
                    and base.__self__ is self.owner and base.__func__ is getattr(type(self.owner), JOINT)
                    and self.pending is None, error)
            n = _joint_rows(self.owner, result, *args, **kwargs)
            self.path.frame(n)
        except (AttributeError, TypeError, ValueError, RuntimeError):
            self._fused(error)
            return result
        # Use the same point ordinal as edges, never a guessed layer number.
        point = self.totals[index]
        point['joint_excluded'] = point.get('joint_excluded', 0) + 1
        self.joint_excluded += 1
        self.axis.setdefault('joint_excluded', []).append(index)
        self.axis.setdefault('physical', n)
        self.axis.setdefault('changed', 0)
        self.axis.setdefault('changed_rows', 0)
        self.closed = True
        return result

    def observe_branch(self, base, *args, **kwargs):
        # A separate projection may probe this predicate before choosing the
        # joint entry. An eligibility check by itself is not a dispatch.
        result = base(*args, **kwargs)
        if (self.inside or not hasattr(self.owner, '_project_qkv_gate')) and result and self.path.in_step():
            self._fused('TEXT_FUSED_REQUIRES_SEPARATE_CONSUMER')
        return result

    def execute(self, base, scheduler_output, *args, **kwargs):
        self.path.refused = False
        self.fused = False

        def forward(*a, **kw):
            result = base(*a, **kw)
            if self.pending is not None:
                self.path.failure(ValueError('TEXT_NORM_NOT_CONSUMED'))
            return result

        return super().execute(forward, scheduler_output, *args, **kwargs)

    def report(self):
        return dict(super().report(), role=self.spec.role.key, fused_steps=self.fused_steps,
                    joint_steps=self.joint_steps, joint_excluded=self.joint_excluded,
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
    evidence = plan.pop('upstream', {})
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
                 upstream=evidence, ownership=ownership, witness=proof, replica=operands), target, adapter)
