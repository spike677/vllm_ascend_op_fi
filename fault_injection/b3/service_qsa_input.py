"""The Qwen4 projection-input swap has a second, potentially aliased reader."""
from collections import Counter
from dataclasses import dataclass
import hashlib
import inspect
from pathlib import Path
import sys
import threading

import torch

from .quant import same
from .quant_squeeze_join import local_spans
from .quant_squeeze_v2 import SqueezeV2, require
from .service_profiles import Q4

OWNER = Q4.path.format(layer=Q4.layer).rsplit('.', 1)[0]
def declared_path(role, fallback):
    """Use the selected role's first declared path, including custom layer axes."""
    from .bindings.config import settings
    if not settings():
        return fallback
    from .service_model_manifest import service
    from .bindings.adapters import points
    paths=points(service().release.native_document,role)
    require(paths,'NO_LAYER')
    return paths[0]


def attention_owner():
    from .service_catalogue import MAIN_CACHE
    return declared_path(MAIN_CACHE,OWNER)


QSA = 'vllm_ascend.models.qwen4_exp.qsa'
PATHS = {
    '41dcfe193e562b4b2f93b2f93ea14e6d396322a93ee71281c7b0f583d9f4179f': 'direct_apply',
    '7a442219c595c78d552626403cfa562022c88043d96d4d883a49116d0719476e': 'module_call',
}
SOURCES = {
    'vllm_ascend.models.qwen4_exp.capabilities': '6f1130d47747a4db8909a955fdbcf1d4ac586e7b0f5709c426a7b5b35ece434d',
    'vllm_ascend.models.qwen4_exp.qsa_projection_quant': 'e80d2bc244c301249a833d18444afa7ac215dbef72340b8a5378a49137eb4622',
    'vllm_ascend.device.hardware_profile': '9be7cc39920838a438ffc06535462a047ca9fcad2c01fc7de928069210721125',
    'vllm_ascend.quantization.methods.w8a8.w8a8_dynamic': 'a3dcd027ac0fd2b1919681b59333477a7b3cb808c58db026808316be27532b01',
    'vllm_ascend.quantization.method_adapters': 'ef51d0f5a15b59017ab802a0b3c2a77b79cc70490a4ff21ce341960947e74c42',
    'vllm.models.qwen4_exp.amd.qsa': 'e370279369fdcda929ccd92b0b5bc88d463e1790f52c17b3e2b0437221939389',
}


def _digest(module):
    path = getattr(module, '__file__', None)
    require(path and Path(path).is_file(), 'QSA_SOURCE_MISSING')
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def observe_source(module, name, references, evidence, *, reader=None):
    """Optional upstream evidence, recorded once when binding a generation."""
    try:
        digest = (reader or _digest)(module)
    except (AttributeError, OSError, TypeError, ValueError):
        digest = None
    evidence.setdefault('measured', {})[name] = digest
    if digest not in references:
        evidence.setdefault('unverified', []).append(name)
    return digest


def observe_modules(references, evidence=None, *, reader=None, observer=observe_source):
    """Require the modules, record byte differences separately from the binding witness."""
    if evidence is None:
        evidence = {}
    for name, expected in references.items():
        module = sys.modules.get(name)
        require(module is not None, 'DEPENDENCY_MISSING:' + name)
        if name not in evidence.get('measured', {}):
            observer(module, name, (expected,), evidence, reader=reader)
    return evidence


def _storage(x):
    return x.device, x.untyped_storage().data_ptr()


def _separate(layer, target):
    require(getattr(layer, 'fuse_indexer_projection', None) is not None and
            type(layer.fuse_indexer_projection) is bool, 'QSA_FUSION_UNKNOWN')
    require(not layer.fuse_indexer_projection, 'QSA_FUSED_INDEX_SLICE_UNPROVEN')
    side = getattr(getattr(layer, 'indexer', None), 'index_qk_proj', None)
    require(layer.qkv_proj is target and side is not None and side is not target
            and target.quant_method is not side.quant_method, 'QSA_READER_UNKNOWN')
    require(_storage(target.weight) != _storage(side.weight), 'QSA_READER_ALIAS')
    return side


@dataclass(frozen=True)
class Readers:
    owner: object
    main: object
    index: object
    qsa: object
    capability: object
    hot: bool
    reusable: bool
    source: str | None
    binding: tuple = ()
    upstream: dict | None = None
    single_site: bool = False
    owner_path: str = OWNER

    def describe(self):
        if self.binding and not self.single_site:
            # The paired adapter reports actual production events separately.
            # Neither a source digest nor the hotpath capability is an entry trace.
            return dict(hot=self.hot,shared_eligible=self.reusable,fused=False,
                        entry_observed=False)
        if self.single_site:
            # This becomes part of the shared dispatch and its authorization
            # witness. Source measurements belong in the member report only.
            return dict(adapter='qsa-input.1', entry_observed=False, hot=self.hot,
                        shared_eligible=self.reusable, fused=False, index=self.owner_path+'.indexer.index_qk_proj')
        # Frozen single-site replay records retain their original source hint.
        return dict(adapter='qsa-input.1', qsa=self.source, branch=PATHS[self.source], hot=self.hot,
                    shared_eligible=self.reusable, fused=False, index=self.owner_path+'.indexer.index_qk_proj')

    def current(self):
        if self.binding:
            current=_binding(self.owner,self.qsa,wrapped=self.single_site)
            require(all(a is b for a,b in zip(current,self.binding,strict=True)),
                    'QSA_ENTRY_CHANGED')
        require(_separate(self.owner, self.main) is self.index and
                self.qsa.use_qsa_hotpath is self.capability and self.capability() is self.hot
                and self.qsa.can_reuse_qsa_dynamic_quant(self.main, self.index) is self.reusable,
                'QSA_DISPATCH_CHANGED')


def capability_state(qsa, cap, hw):
    fn = getattr(qsa, 'use_qsa_hotpath', None)
    require(callable(fn) and fn is cap.use_qsa_hotpath and
            cap.get_current_hardware_profile is hw.get_current_hardware_profile, 'QSA_HARDWARE_UNKNOWN')
    hot = fn()
    require(type(hot) is bool and
            hw.get_current_hardware_profile().supports(hw.HardwareCapability.QWEN4EXP_QSA_HOTPATH) is hot,
            'QSA_HARDWARE_UNKNOWN')
    return fn, hot


def review_sources(evidence=None):
    qsa = sys.modules.get(QSA)
    if evidence is not None:
        require(qsa is not None and all(sys.modules.get(k) is not None for k in SOURCES),
                'QSA_DEPENDENCY_MISSING')
        source = observe_source(qsa, QSA, PATHS, evidence)
        for name, expected in SOURCES.items():
            observe_source(sys.modules[name], name, (expected,), evidence)
        return qsa,source,tuple(sys.modules[k] for k in SOURCES)
    # Frozen R0 comparator only. Runtime adapters pass an evidence record.
    source = _digest(qsa)
    require(source in PATHS, 'QSA_SOURCE_UNREVIEWED')
    for name, expected in SOURCES.items():
        require(_digest(sys.modules.get(name)) == expected, 'QSA_DEPENDENCY_CHANGED:'+name)
    return qsa,source,tuple(sys.modules[k] for k in SOURCES)


def inspect_readers(runner, target):
    """Inspect actual loaded owners at resolve and both admission fences. No device writes."""
    # This legacy adapter owns the forward wrapper and verifies its own pins.
    evidence={}
    from .bindings.config import settings
    path = OWNER
    if settings():
        from .bindings.adapters import points
        from .service_catalogue import PROJECTION
        from .service_model_manifest import service
        site = points(service().release.native_document, PROJECTION)[0]
        require(runner.model.get_submodule(site) is target, 'QSA_DECLARED_READER')
        path = site.rsplit('.', 1)[0]
    return readers_at(runner,target,path,review_sources(evidence),pin_forward=False,upstream_evidence=evidence)


def _binding(owner, qsa, *, wrapped=False):
    # The same function rebound to another layer would pass a function-only
    # check, yet run with a different projection pair and reader prefix.
    main = getattr(owner,'forward',None)
    if wrapped and getattr(main,'_d032_v2',False):
        # QsaInputSwap additionally checks this wrapper's exact pin per call.
        main=getattr(main,'__wrapped__',None)
    index = getattr(owner.indexer,'forward',None)
    require(callable(main) and getattr(main,'__self__',None) is owner and
            callable(index) and getattr(index,'__self__',None) is owner.indexer,'QSA_ENTRY_CHANGED')
    helpers=(qsa.can_reuse_qsa_dynamic_quant,qsa.prepare_qsa_dynamic_quant,qsa.can_share_qsa_quant_input)
    require(all(map(callable,helpers)),'QSA_BINDING')
    return (main.__func__, owner.indexer, index.__func__, *helpers)


def check_call(method,name):
    layer,x=object(),object()
    try:
        bound=inspect.signature(method).bind(layer,x)
    except (TypeError,ValueError) as exc:
        raise ValueError('QSA_CALL_'+name) from exc
    require(not inspect.iscoroutinefunction(method) and bound.arguments.get('layer') is layer
            and bound.arguments.get('x') is x,'QSA_CALL_'+name)


def readers_at(runner,target,path,reviewed,*,pin_forward=True,upstream_evidence=None):
    owner = runner.model.get_submodule(path)
    side = _separate(owner, target)
    qsa,source,dependencies=reviewed
    cap, prep, hw, quant, methods, upstream = dependencies
    require(type(owner) is qsa.AscendQwen4ExpQSAAttention and
            owner.forward.__func__ is qsa.AscendQwen4ExpQSAAttention.forward and
            owner.forward.__self__ is owner and
            owner.forward.__func__.__globals__ is vars(qsa) and
            type(owner.indexer) is qsa.AscendQSAIndexer and qsa.upstream_qsa is upstream
            and qsa.can_reuse_qsa_dynamic_quant is prep.can_reuse_qsa_dynamic_quant
            and qsa.prepare_qsa_dynamic_quant is prep.prepare_qsa_dynamic_quant
            and qsa.can_share_qsa_quant_input is prep.can_share_qsa_quant_input, 'QSA_BINDING')
    binding=_binding(owner,qsa)
    require(binding[2] is qsa.AscendQSAIndexer.forward,'QSA_INDEX_ENTRY')
    for obj in (target, side):
        method = obj.quant_method
        scheme = method.quant_method
        require(type(method) is methods.AscendLinearMethod and
                method.apply.__self__ is method and method.apply.__func__ is methods.AscendLinearMethod.apply and
                type(scheme) is quant.AscendW8A8DynamicLinearMethod and
                scheme.apply.__self__ is scheme and
                scheme.apply.__func__ is quant.AscendW8A8DynamicLinearMethod.apply and
                scheme.act_quant_type == torch.int8, 'QSA_METHOD')
        if not pin_forward:
            check_call(method.apply,'apply')
        else:
            check_call(scheme.apply,'apply')
            check_call(getattr(scheme,'prepare_input_for_overlap',None),'prepare_input_for_overlap')
    if not pin_forward:
        require(isinstance(getattr(qsa,'PreparedLinearInput',None),type),'QSA_PACKET_TYPE')
    fn, hot = capability_state(qsa, cap, hw)
    eligible = prep.can_reuse_qsa_dynamic_quant(target, side)
    require(type(eligible) is bool, 'QSA_SHARE_UNKNOWN')
    return Readers(owner=owner, main=target, index=side, qsa=qsa, capability=fn,
                   hot=hot, reusable=eligible, source=source, binding=binding,
                   upstream=upstream_evidence, single_site=not pin_forward, owner_path=path)


def _stream():
    return torch.npu.current_stream().npu_stream


def checked_prefix(view, whole):
    return (isinstance(view, torch.Tensor) and view.ndim > 0 and 0 < len(view) <= len(whole)
            and same(view, whole[:len(view)]))

class QsaInputSwap(SqueezeV2):
    """The main QMM may borrow the original rows only on the verified caller stream."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.plan = inspect_readers(self.runner, self.module)
        self.events = Counter()
        self.transaction = None
        self.scope = None
        self.storage_uncertain = False

    def attach(self):
        super().attach()
        try:
            self._bind(self.plan.owner, 'forward', self.layer)
            self._bind(self.plan.main.quant_method, 'apply', self.projection)
            self._bind(self.plan.index.quant_method, 'apply', self.projection)
        except Exception:
            self.detach()
            raise

    def _reject(self, exc):
        self.first_failure = self.first_failure or (str(exc)[:144] if str(exc).startswith('QSA_')
                                                    else type(exc).__name__)
        self.rejected += 1

    def layer(self, base, *args, **kw):
        if self.thread != threading.get_ident() or self.frame is None:
            return base(*args, **kw)
        if self.transaction is not None or self.first_failure:
            if self.transaction is not None:
                self._reject(ValueError('QSA_NESTED'))
            return base(*args, **kw)
        try:
            self.plan.current()
            require(all(getattr(o,k) is h for o,k,h,_,_ in self.pins), 'QSA_PIN_CHANGED')
            self.transaction = dict(stream=_stream(), reads=0, main_done=False)
        except Exception as exc:
            self._reject(exc)
            return base(*args, **kw)
        try:
            result = base(*args, **kw)
            t = self.transaction
            if not self.first_failure and t.get('shared') and t['main_done'] and t['reads'] != 1:
                self._reject(ValueError('QSA_SHARED_READER_MISSING'))
            return result
        finally:
            self.transaction = self.pending = self.scope = None

    def projection(self, base, *args, **kw):
        if self.thread != threading.get_ident() or self.transaction is None or self.first_failure:
            return base(*args, **kw)
        t = self.transaction
        target = args[0] if args else kw.get('layer')
        value = args[1] if len(args)>1 else kw.get('x')
        try:
            require(self.scope is None and t['stream']==_stream(),
                    'QSA_PROJECTION_ORDER')
            require(target is self.plan.main or target is self.plan.index, 'QSA_FOREIGN_PROJECTION')
            self.scope = (target, value)
        except Exception as exc:
            self._reject(exc)
            return base(*args, **kw)
        try:
            return base(*args, **kw)
        finally:
            self.scope = None

    def dq(self, base, x, *args, **kw):
        out = super().dq(base, x, *args, **kw)
        if (self.thread == threading.get_ident() and self.transaction is not None
                and self.pending and not self.first_failure):
            try:
                self.transaction['producer'] = _stream()
            except Exception as exc:
                self._reject(exc)
        return out

    def _paired(self, base, args, kwargs):
        try:
            return self._guarded_pair(base, args, kwargs)
        except Exception as exc:
            # The parent has the no-replay boundary. Preserve the concrete refusal.
            if str(exc).startswith('QSA_'):
                self.first_failure = self.first_failure or str(exc)[:144]
            raise

    def _guarded_pair(self, base, args, kwargs):
        t = self.transaction
        require(t is not None and self.scope and self.scope[0] is self.module and not self.first_failure
                and not t['main_done'] and self.pending is not None, 'QSA_MAIN_UNBOUND')
        require(t.get('producer') == t['stream'] == _stream(), 'QSA_STREAM_CHANGED')
        source, (codes, scales) = self.pending
        value = self.scope[1]
        shared = isinstance(value, self.plan.qsa.PreparedLinearInput)
        if shared:
            require(self.plan.reusable and same(value.quantized, codes) and same(value.scale, scales),
                    'QSA_PACKET_ALIAS')
        else:
            require(same(value, source), 'QSA_UNKNOWN_INPUT')
        require(len({_storage(x) for x in (source, codes, scales, self.weight, self.plan.index.weight)})==5
                and codes.is_contiguous() and codes.storage_offset()==0, 'QSA_SHARED_STORAGE')
        spans = local_spans(*self.frame, source.shape[0])
        saved = [(r.stop-1, codes[r.stop-1].clone()) for r in spans if r.stop-r.start >= 2]
        before_hits = self.stats.counts['hits']
        t.update(shared=shared,codes=codes,scales=scales,saved=saved)
        try:
            result = super()._paired(base, args, kwargs)
        finally:
            try:
                require(t['stream']==_stream() and all(torch.equal(codes[i], v) for i,v in saved),
                        'QSA_ORIGINAL_ROW_NOT_RESTORED')
            except Exception:
                self.storage_uncertain = True
                raise
        t['main_done'] = True
        self.events['shared' if shared else 'independent'] += 1
        self.events['restore_checks'] += len(saved)
        if self.stats.counts['hits'] > before_hits:
            self.events['restored_rows'] += len(saved)
        return result

    def qmm(self, base, *args, **kwargs):
        # A failed precondition has already rejected this operation. Downstream
        # wrappers on the original forward must not register the same event again.
        if self.first_failure:
            return base(*args, **kwargs)
        t = self.transaction
        w = args[1] if len(args)>1 else kwargs.get('x2')
        if t is not None and t['main_done'] and self.thread == threading.get_ident():
            x = args[0] if args else kwargs.get('x1')
            try:
                if same(w,self.plan.index.weight):
                    require(self.scope and self.scope[0] is self.plan.index and t['stream']==_stream()
                            and not t['reads'], 'QSA_INDEX_ORDER')
                    if t['shared']:
                        scale = kwargs.get('pertoken_scale')
                        require(checked_prefix(x, t['codes']) and checked_prefix(scale,t['scales'])
                                and len(scale)==len(x) and all(torch.equal(x[i],v)
                                for i,v in t['saved'] if i<len(x)), 'QSA_INDEX_SAW_CHANGED_PACKET')
                    else:
                        require(_storage(x)!=_storage(t['codes']), 'QSA_UNEXPECTED_REUSE')
                elif isinstance(x,torch.Tensor) and _storage(x)==_storage(t['codes']):
                    raise ValueError('QSA_UNEXPECTED_READER')
            except Exception as exc:
                self._reject(exc)
                return base(*args,**kwargs)
            if not same(w,self.plan.index.weight):
                return super().qmm(base,*args,**kwargs)
            # The real call must never be retried, including on an operator error.
            try:
                result = base(*args,**kwargs)
            except Exception as exc:
                self._reject(exc)
                raise
            t['reads'] += 1
            self.events['index_after_restore' if t['shared'] else 'index_independent'] += 1
            return result
        return super().qmm(base,*args,**kwargs)

    def detach(self):
        require(self.transaction is None and not self.storage_uncertain, 'QSA_RECOVERY_REQUIRED')
        super().detach()

    def report(self):
        result=dict(super().report(), dispatch=self.plan.describe(), readers_verified=dict(self.events),
                    recovery_required=self.storage_uncertain)
        if self.plan.upstream is not None:
            result['upstream']=self.plan.upstream
        return result


_JOINT_OP = 'triton_split_qkv_indexer_qk_rmsnorm_mrope_with_gate_out'


def _joint_entry(obj, key, *, wrapped=False):
    fn = getattr(obj, key)
    if wrapped and getattr(fn, '_d032_v2', False):
        # The active session separately checks ownership of the wrapper.
        fn = fn.__wrapped__
    require(callable(fn) and not getattr(fn, '_d032_v2', False), 'QSA_JOINT_BUSY')
    return fn


def _joint_pins(owner, main, reviewed, *, wrapped=False):
    qsa, _, (cap, prep, hw, quant, methods, upstream) = reviewed
    hotpath, hot = capability_state(qsa, cap, hw)
    indexer, method = owner.indexer, main.quant_method
    scheme = method.quant_method
    require(hot and owner.fuse_indexer_projection is True and owner.attn_output_gate is True
            and owner.qkv_proj is main and getattr(indexer, 'index_qk_proj', None) is None
            and main.custom_op is None and main.gather_output is False and main.return_bias is True
            and scheme.act_quant_type == torch.int8
            and qsa.upstream_qsa is upstream and qsa.torch is torch
            and qsa.can_share_qsa_quant_input is prep.can_share_qsa_quant_input,
            'QSA_JOINT_DISPATCH')
    entries = []
    for obj, cls, key in (
            (owner, qsa.AscendQwen4ExpQSAAttention, 'forward'),
            (owner, qsa.AscendQwen4ExpQSAAttention, '_run_qsa'),
            (owner, qsa.AscendQwen4ExpQSAAttention, '_project_qkv_indexer_gate'),
            (indexer, qsa.AscendQSAIndexer, 'forward'),
            (main, qsa.AscendQwen4ExpQSAQKVIndexerLinear, 'forward'),
            (method, methods.AscendLinearMethod, 'apply')):
        fn = _joint_entry(obj, key, wrapped=wrapped and key == '_project_qkv_indexer_gate')
        require(type(obj) is cls and fn.__self__ is obj and fn.__func__ is getattr(cls, key),
                'QSA_JOINT_ENTRY')
        entries.append(fn.__func__)
    require(type(scheme) is quant.AscendW8A8DynamicLinearMethod
            and entries[2].__globals__ is vars(qsa), 'QSA_JOINT_METHOD')
    # scheme.apply is pinned and wrapped by the producer, not the joint reader.
    ops = torch.ops.vllm
    return (*entries, owner.q_norm.weight, owner.k_norm.weight, indexer.q_layernorm.weight,
            indexer, method, scheme, hotpath, qsa.can_share_qsa_quant_input,
            qsa._qsa_shared_dynamic_quant_with_output, ops, _joint_entry(ops, _JOINT_OP, wrapped=wrapped))


def _joint_partition(owner, main):
    return (main.tp_rank, main.tp_size, getattr(main, 'total_num_kv_heads', None),
            main.num_kv_head_replicas, tuple(main.output_partition_sizes),
            owner.main_qkv_size, owner.index_qk_size, owner.num_heads, owner.num_kv_heads,
            owner.head_dim, owner.indexer.index_n_heads, owner.indexer.index_head_dim)


@dataclass(frozen=True)
class FusedReaders:
    """One W8 QMM, followed by the joint main and index preparation."""
    owner: object
    main: object
    joint: object
    ops: object
    operator: object
    reviewed: tuple
    pins: tuple
    partition: tuple
    hot = True
    reusable = False

    @property
    def index(self):
        return self.main

    def current(self):
        try:
            live = _joint_pins(self.owner, self.main, self.reviewed, wrapped=True)
            require(_joint_partition(self.owner, self.main) == self.partition, 'QSA_JOINT_PARTITION')
        except AttributeError as exc:
            raise ValueError('QSA_JOINT_ENTRY') from exc
        require(all(a is b for a, b in zip(self.pins, live, strict=True)), 'QSA_JOINT_CHANGED')


def _joint_call(fn, positional, keywords=''):
    args, keys = positional.split(), keywords.split()
    bound = inspect.signature(fn).bind(*([None] * len(args)), **dict.fromkeys(keys))
    require(not inspect.iscoroutinefunction(fn) and list(bound.arguments)[:len(args)] == args
            and set(keys) <= bound.arguments.keys(), 'QSA_JOINT_CALL')


def fused_at(runner, main, path, reviewed, widths, tp, rank):
    """Check the widened reader ABI without running a projection or granting a write."""
    owner = runner.model.get_submodule(path)
    try:
        pins = _joint_pins(owner, main, reviewed)
        partition = _joint_partition(owner, main)
        ops, operator = pins[-2:]
        joint = owner._project_qkv_indexer_gate
        _joint_call(owner.forward, 'positions hidden_states')
        _joint_call(owner._run_qsa, 'hidden_states positions query key value output', 'gate fused_projection')
        _joint_call(joint, 'projection positions gate_out index_projection')
        _joint_call(owner.indexer.forward, 'hidden_states positions out',
                    'attn prepared_input main_key main_value main_key_cache main_value_cache '
                    'main_slot_mapping main_source_row_map projected_index_query projected_index_key '
                    'indexer_pcp_payload')
        _joint_call(main.forward, 'input_')
        _joint_call(main.quant_method.apply, 'layer x', 'bias')
        scheme = main.quant_method.quant_method
        require(scheme.apply.__self__ is scheme and scheme.apply.__func__ is type(scheme).apply,
                'QSA_JOINT_METHOD')
        _joint_call(scheme.apply, 'layer x bias tp_rank')
        _joint_call(reviewed[0]._qsa_shared_dynamic_quant_with_output,
                    'hidden_states positions output gate layer_name')
        _joint_call(reviewed[0].can_share_qsa_quant_input, 'hidden_states')
        # OpOverloadPacket.__call__ is variadic. Check the actual registration.
        from .bindings.operators import resolve_operator
        overload = resolve_operator(operator, 'vllm::' + _JOINT_OP)
        schema = overload._schema
        operands = 'projection q_weight k_weight index_q_weight cos_sin positions gate_output'.split()
        keys = set(operands + ('num_q_heads num_kv_heads head_size index_num_q_heads index_head_size '
                               'eps index_eps mrope_section rope_dim index_projection').split())
        types = {a.name: str(a.type) for a in schema.arguments}
        require(schema.name == 'vllm::' + _JOINT_OP and overload.has_kernel_for_dispatch_key('PrivateUse1')
                and {a.name for a in schema.arguments if not a.has_default_value()} <= keys
                and keys <= types.keys() and all(types[key] == 'Tensor' for key in operands)
                and types['index_projection'] == 'Optional[Tensor]'
                and {a.name for a in schema.arguments if a.alias_info and a.alias_info.is_write}
                == {'gate_output'} and [str(r.type) for r in schema.returns] == ['Tensor'] * 5,
                'QSA_JOINT_OPERATOR')
    except (AttributeError, ValueError, TypeError):
        return None
    world = len(tp)
    kv_heads = getattr(main, 'total_num_kv_heads', None)
    expected_replicas = 1
    if kv_heads is not None:
        require(world and type(kv_heads) is int and kv_heads > 0
                and (kv_heads % world == 0 or world % kv_heads == 0), 'QSA_JOINT_PARTITION')
        expected_replicas = max(1, world // kv_heads)
    require((owner.main_qkv_size, owner.index_qk_size) == widths and
            main.tp_size == world and main.tp_rank == tp.index(rank)
            and main.num_kv_head_replicas == expected_replicas, 'QSA_JOINT_PARTITION')
    return FusedReaders(owner, main, joint, ops, operator, reviewed, pins, partition)
