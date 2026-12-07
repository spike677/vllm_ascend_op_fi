"""B.3 Worker candidate with device arithmetic and fixed control boundaries.

The launcher binds a private API, serializes traffic and disables prefix cache.
Persistent controls additionally drain and pause the scheduler. This deliberately
bounded pilot does not implement general concurrent page lifecycle management.
Existing Native transports retain their explicit synchronous host checks.
"""
import hashlib
import inspect
import json
import types
import time
import contextlib
import uuid
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes
from . import primitives, generic
from .group import Group, actual_group
from .recipes import recipe, SemanticTargets, RECIPES
from .storage import Snapshot, SlotLedger
from .stack import StackAdapter
from .acceptance_trace import supported as acceptance_supported


def require(ok, code):
    if not ok:
        raise ValueError(code)


def tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from tensors(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from tensors(item)


def pointer(t):
    return t.untyped_storage().data_ptr()


def kv_read_operator(name):
    # Workspace sizing and graph preparation are not numeric consumers.
    return name.split('::')[-1] in (
        'npu_fused_infer_attention_score', 'npu_fused_infer_attention_score_v2',
        '_npu_paged_attention', '_npu_paged_attention_splitfuse')


def reads_numeric_values(name):
    # Allocations use shape/dtype/device, never the input's numeric content.
    return name not in {
        'aten::empty_like','aten::zeros_like','aten::ones_like','aten::full_like',
        'aten::rand_like','aten::randn_like','aten::new_empty','aten::new_zeros',
        'aten::new_ones','aten::new_full','aten::new_empty_strided',
        'aten::resize_','aten::resize_as_','aten::is_pinned',
    }


class Consumption(TorchDispatchMode):
    def __init__(self, runtime):
        super().__init__()
        self.r = runtime

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        r = self.r
        kwargs = kwargs or {}
        used = {pointer(t) for t in tensors((args, kwargs))}
        pending = [(p, r.pending[p][0]) for p in used if p in r.pending]
        touched=list(pending)
        copies = pending if func._schema.name in ('aten::clone', 'aten::_to_copy', 'aten::copy_', 'aten::contiguous', 'aten::to') else []
        if copies or any(ret.alias_info is not None for ret in func._schema.returns) or not reads_numeric_values(func._schema.name):
            pending = []
        result = func(*args, **kwargs)
        with _disable_current_modes():
            if touched and getattr(r,'measurement',False):
                r.consumer_operations.append(dict(operator=func._schema.name,sites=[r.targets[i] for _,i in touched],
                    copy=bool(copies),numeric_consumer=bool(pending),
                    aliased_return=any(ret.alias_info is not None for ret in func._schema.returns)))
                r.consumer_operations=r.consumer_operations[-64:]
            if copies:
                from .consumer_aliases import copy_edges
                copy_edges(r,copies,tensors(result))
            for p, index in pending:
                from .consumer_aliases import consumed
                consumed(r,p,func._schema.name)
            name = func._schema.name
            if 'quant_matmul' in name or name in ('aten::linear', 'aten::mm', 'aten::addmm'):
                for p in used.intersection(r.weight_pointers):
                    r.counts[r.weight_pointers[p], 1].add_(1)
                if getattr(r,'acceptance_trace',None) is not None:
                    from .weight_trace import consumed
                    for p in used.intersection(r.weight_trace_readers):consumed(r,p,name)
            if kv_read_operator(name):
                arguments = {field.name: value for field, value in zip(func._schema.arguments, args)}
                arguments.update(kwargs)
                keys = {(t.data_ptr(), t.numel()) for t in tensors((arguments.get('key'), arguments.get('key_cache'),
                                                                 arguments.get('value'), arguments.get('value_cache')))}
                counted = set()
                for p in keys.intersection(r.kv_pointers):
                    index, ledger_site = r.kv_pointers[p]
                    if index not in counted:
                        r.counts[index, 1].add_(1)
                        counted.add(index)
                    if r.kv_ledger is not None:
                        for rid in r.request_ids:
                            r.kv_ledger.consumed(ledger_site, rid)
                            if getattr(r,'acceptance_trace',None) is not None:
                                from .kv_trace import consumed
                                consumed(r,ledger_site,rid,name)
        return result


class Runtime:
    def __init__(self, worker, *, exchange=None, group=None, mode='daily', native_config=None, native_factory=None, readonly=False, contract_store=None):
        started = time.monotonic()
        self.readonly = readonly
        self.worker = worker
        self.runner = worker.model_runner
        self.model = self.runner.model
        self.model_device = next(self.model.parameters()).device
        require(mode in ('daily', 'acceptance'), 'B3_MODE_INVALID')
        self.mode = mode
        self.contract_store = contract_store
        self.module_contracts = None
        self.quant_contracts = None
        self.parameter_contracts = None
        self.logits_contracts = None
        self.collective_contracts = None
        self.attention_contracts = None
        self.alias_contracts = None
        self.kv_backend_contracts = None
        self.sampling_contracts = None
        self.vision_contracts = None
        self.rope_contracts = None
        self.boot_id = contract_store.boot_id if contract_store is not None else uuid.uuid4().hex
        self.exchange = exchange
        if exchange is None:
            group, self.exchange = actual_group(worker)
        require(group is not None, 'B3_ACTUAL_GROUP_REQUIRED')
        self.group, self.rank = group, group.rank
        self.owner = None
        self.generation = 0
        self.row = None
        self.recipe = None
        self.recipe_sha256 = None
        self.failure = None
        self.quarantined = False
        self.hooks = []
        self.method_pins = []
        self.snapshots = []
        self.targets = []
        self.parents = []
        self.pending = {}
        self.pending_origins = {}
        self.acceptance_trace = None
        self.trace_pending = {}
        self.weight_trace_regions=[];self.weight_trace_readers={}
        self.kv_trace_events={};self.misdirect_trace_events={}
        self.frame_evidence = None
        self.consumer_operations = []
        self.consumer_failure_diagnostics = None
        self.weight_pointers = {}
        self.kv_pointers = {}
        self.kv_ledger = None
        self.kv_notices = {}
        self.barrier_seen = False
        self.kv_dispatchers = []
        self.requests = []
        self.request_count = self.frame_count = 0
        self.request_ids = []
        self.logits = {}
        self.measurement = False
        self.sequence = 0
        self.in_step = False
        self.modules = dict(self.model.named_modules())
        resolver = SemanticTargets(self.model, self.modules, self.runner)
        from . import mla_admission
        mla_initial = mla_admission.selected(resolver)
        self.target_cache, self.catalogue, self.dispatch_hooks = {}, {}, []
        self.file_hash_cache = {}
        self.stack_adapter = StackAdapter(self._source_sha)
        from . import environment_runtime
        environment_runtime.initialize(self)
        self.weight_metadata = {}
        self.vocabulary_guards = {}
        self.pre_rope = {}
        self.global_bindings = []
        self.permanent_bindings = []
        self.alias_context = None
        self.native = None
        self.native_config = native_config
        self.native_factory = native_factory
        self.native_residuals, self.native_fia_sources, self.native_kv_writes = {}, {}, {}
        self.native_mapping_diagnostics = {}
        self.comm_group = self.hccl_native = None
        self.collective_sequence = 0
        # A changed opaque consumer makes dependent capabilities unknown; it
        # must not abort construction of unrelated capability descriptions.
        from .opaque_consumers import validated_reader
        self.opaque_probe_error = None
        try:validated_reader(self)
        except (ValueError, ImportError, AttributeError) as error:
            self.opaque_probe_error = str(error)
        # One initialization RPC resolves every pilot role. An unsupported
        # recipe cannot prevent unrelated, supported roles from bootstrapping.
        for name, definition in RECIPES.items():
            self.stack_adapter.current_recipe = name
            pairs = []
            try:
                if mla_initial:mla_admission.validate_recipe(self,resolver,name)
                ready_handlers = {'gain256', 'gain8', 'gain_eighth', 'zero', 'mantissa0',
                                  'inf_last', 'weight_requant', 'weight_sign', 'generic', 'key_quant',
                                  'saturation','requant','floor','batch','scale_over','scale_transfer','requant_output','input_gain',
                                  'weight_scale', 'vocabulary_zero', 'position_clip', 'position_row_swap',
                                  'accumulation_precision', 'accumulation_range', 'denominator64', 'noise_bias',
                                  'compute_precision', 'operand_cast', 'padding', 'operand_quant', 'input_quant', 'misdirect', 'alias',
                                  'input_buffer_swap', 'attention_destination', 'kv_tail', 'communication_quant'}
                require(definition['handler'] in ready_handlers, 'B3_HANDLER_IMPLEMENTATION_PENDING:' + definition['handler'])
                require(self.mode!='acceptance' or acceptance_supported(definition),
                        'B3_ACCEPTANCE_EVIDENCE_IMPLEMENTATION_PENDING')
                if definition['kind'] == 'logits':
                    require(callable(getattr(self.runner, 'sample_tokens', None)), 'B3_SAMPLER_BOUNDARY_REQUIRED')
                    cfg = getattr(self.model, 'config', None)
                    vocabulary = getattr(cfg, 'vocab_size', None) or getattr(getattr(cfg, 'text_config', None), 'vocab_size', None)
                    require(type(vocabulary) is int and vocabulary > 0, 'B3_LOGITS_VOCABULARY_UNPROVEN')
                from .model_profile import stored
                scheduler_config = stored(stored(self.runner, 'vllm_config'), 'scheduler_config')
                applicability = self.group.applicability(definition['sharding'], self.mode,
                    max_num_seqs=stored(scheduler_config, 'max_num_seqs'))
                if applicability.get('state') == 'unknown':
                    from .unreviewed_path import UnreviewedPath
                    raise UnreviewedPath(applicability['reason'])
                require(applicability['applicable'], applicability.get('reason', 'B3_ENVIRONMENT_NOT_APPLICABLE'))
                if definition['kind']=='communication':
                    from .communication import actual,NativeHCCL
                    if self.comm_group is None:self.comm_group=actual(self)
                    if definition['route']=='native' and self.hccl_native is None:
                        if readonly:
                            from .stack_probe import readonly_hccl
                            self.hccl_native=readonly_hccl()
                        else:self.hccl_native=NativeHCCL()
                    pairs=[('@tp',self.comm_group)]
                else:
                    pairs = resolver.resolve(definition['scope'])
                require(bool(pairs), 'B3_SEMANTIC_ROLE_EMPTY')
                if definition['kind'] in ('quant','input','native_input'):
                    from .quant import validate_pairs
                    validate_pairs(self, pairs)
                if definition['kind'].startswith('native_'):
                    from .native import configuration,factory
                    if self.native_config is None:self.native_config=configuration()
                    if self.native_factory is None:self.native_factory=factory
                if definition['kind']=='sampling':
                    from .sampling import validate
                    validate(self)
                if definition['kind']=='vision' or definition['scope']=='vision.patch_conv3d':
                    from .vision import validate
                    for _,m in pairs:validate(m,definition['handler'])
                if definition['kind']=='rope' or (definition['kind']=='kv' and definition.get('scale_source')=='pre'):
                    from .rope import validate
                    for site,_ in pairs:
                        validate(self,self.modules[site.rsplit('.',1)[0]],pre=definition.get('scale_source')=='pre')
                if definition['handler'] == 'weight_scale':
                    from .weights import prepare_metadata
                    metadata = prepare_metadata(self, pairs)
                    require(len(metadata) == len(pairs), 'B3_WEIGHT_SCALE_TARGETS_INCOMPLETE')
                    self.weight_metadata.update(metadata)
                if definition['handler'] == 'vocabulary_zero':
                    from .weights import vocabulary_rows
                    if self.model_device.type != 'cpu':
                        from demoncat.runtime.vllm_ascend.worker_extension.qwen38.lm_head_provider import audit_sources
                        audit_sources()
                    for _, module in pairs:
                        vocabulary_rows(module, self.modules, definition['token_ids'])
                if definition['handler']=='accumulation_precision':
                    require(all(m.weight.dtype==torch.bfloat16 and m.weight.ndim==2 and m.weight.shape[1]>=32
                                for _,m in pairs),'B3_REVERSE_HEAD_BF16_K32_REQUIRED')
                if definition['kind'] in ('attention','alias','native_attention','native_kv'):
                    from .attention import validate
                    for _,m in pairs:validate(self,m.impl)
                    if definition['kind']=='alias':
                        require(all(callable(getattr(m.impl,'forward',None)) for _,m in pairs),'B3_ALIAS_REAL_WRITER_REQUIRED')
                if definition['kind'] == 'kv':
                    require(all(type(getattr(m, 'impl', None)).__name__ == 'AscendAttentionBackendImpl' for _, m in pairs),
                            'B3_KV_BACKEND_ADAPTER_REQUIRED')
                    from .attention import validate
                    for _,m in pairs:validate(self,m.impl)
                if definition['kind'] in ('native_input','native_attention'):
                    from .native import validate_residual_sources
                    validate_residual_sources(self)
                self.target_cache[name] = pairs
                self.catalogue[name] = dict(self._describe(name, pairs), applicability=applicability)
                if definition['scope'] in resolver.exclusions:
                    self.catalogue[name]['excluded_targets']=resolver.exclusions[definition['scope']]
            except ValueError as exc:
                from .unreviewed_path import UnreviewedPath
                self.catalogue[name] = dict(name=name, supported=False, reason=str(exc),unreviewed_path=isinstance(exc,UnreviewedPath))
            environment = environment_runtime.evaluate(self, name, pairs, self.catalogue[name])
            self.catalogue[name]['environment'] = environment
            if self.model_device.type == 'npu' and not environment['allowed']:
                self.catalogue[name].update(supported=False, reason=environment['reason'])
                self.target_cache.pop(name, None)
        self.stack_adapter.current_recipe = None
        if readonly:
            from .quant import validated_sites
            validated_sites(self)
            self.configure_seconds=time.monotonic()-started
            return
        self.foundation_protocol = None
        if contract_store is not None:
            from .foundation_protocol import FoundationProtocol
            self.foundation_protocol = FoundationProtocol(self)
        if self.model_device.type == 'npu' and not self.target_cache:
            # The v1.1 foundation observes real execution independently of
            # recipe availability; no numerical dispatcher is installed here.
            if contract_store is not None:self._pin_control_boundaries()
            self.configure_seconds=time.monotonic()-started
            return
        self._install_dispatchers()
        self._install_kv_dispatchers()
        from .quant import install as install_quant
        install_quant(self)
        from .rope import install as install_rope
        install_rope(self)
        from .sampling import install as install_sampling
        install_sampling(self)
        from .vision import install as install_vision
        install_vision(self)
        from .alias import install as install_alias
        install_alias(self)
        from .native import install_residuals
        install_residuals(self)
        from .communication import install as install_communication
        install_communication(self)
        from .opaque_consumers import install as install_opaque_consumers
        if self.opaque_probe_error is None:install_opaque_consumers(self)
        self._pin_control_boundaries()
        if contract_store is not None:
            from .module_contracts import ModuleContracts
            self.module_contracts = ModuleContracts(self)
            from .quant_contracts import QuantContracts
            self.quant_contracts = QuantContracts(self)
            from .parameter_contracts import ParameterContracts
            self.parameter_contracts = ParameterContracts(self)
            from .logits_contracts import LogitsContracts
            self.logits_contracts = LogitsContracts(self)
            from .vision_contracts import VisionContracts
            self.vision_contracts = VisionContracts(self)
            from .rope_contracts import RopeContracts
            self.rope_contracts = RopeContracts(self)
            from .sampling_contracts import SamplingContracts
            self.sampling_contracts = SamplingContracts(self)
            from .collective_contracts import CollectiveContracts
            self.collective_contracts = CollectiveContracts(self)
            from .attention_contracts import AttentionContracts
            self.attention_contracts = AttentionContracts(self)
            from .attention_alias_contracts import AliasContracts
            self.alias_contracts = AliasContracts(self)
            from .kv_backend_contracts import KVBackendContracts
            self.kv_backend_contracts = KVBackendContracts(self)
        self.configure_seconds = time.monotonic() - started

    def _install_dispatchers(self):
        unique = {}
        for name, pairs in self.target_cache.items():
            if RECIPES[name]['kind'] == 'transient':
                for site, module in pairs:
                    unique[site] = module
        for site, module in unique.items():
            def post(mod, args, result, site=site):
                if self.owner is None or self.recipe['kind'] != 'transient' or site not in self.indices:
                    return result
                value = result[0] if isinstance(result, tuple) else result
                changed = self.replace(site, value)
                return (changed,) + result[1:] if isinstance(result, tuple) else changed
            self.dispatch_hooks.append(module.register_forward_hook(post))

    def _identity_current(self):
        require(self.worker.model_runner is self.runner and self.runner.model is self.model,
                'B3_MODEL_CHANGED_RESTART_BOOTSTRAP_REQUIRED')
        require(all(getattr(obj,name) is wrapper for obj,name,wrapper in self.global_bindings),
                'B3_GLOBAL_BINDING_CHANGED_RESTART_REQUIRED')
        require(all(vars(obj).get(name) is wrapper for obj,name,wrapper in self.permanent_bindings),
                'B3_DISPATCH_BINDING_CHANGED_RESTART_REQUIRED')

    def bootstrap(self):
        self._identity_current()
        entries, shared = self.catalogue, None
        if self.contract_store is not None:
            from .contract_runtime import catalogue
            entries, shared = catalogue(self)
        return dict(rank=self.rank, mode=self.mode, boot_id=self.boot_id, configure_seconds=self.configure_seconds,
                    recipes=entries, configured_once=True, **({'shared_contracts': shared} if shared is not None else {}),
                    model_step_observer=any(obj is self.runner and name=='execute_model'
                        for obj,name,_ in self.permanent_bindings),
                    installed_dispatchers=len(self.dispatch_hooks), audit=self.audit())

    def fence(self):
        if self.model_device.type == 'npu':
            # Controls drain every device stream; no fence runs in a hook.
            torch.npu.synchronize()

    def _pin(self, obj, name, fn, *, permanent=False):
        original = getattr(obj, name)
        existing = vars(obj).get(name)
        require(existing is None or (isinstance(existing, types.MethodType) and
                existing.__self__ is obj and existing.__func__ is getattr(type(obj), name)),
                'B3_FOREIGN_METHOD_WRAPPER:' + name)
        setattr(obj, name, fn)
        if permanent:
            self.permanent_bindings.append((obj,name,fn))
        else:
            self.method_pins.append((obj, name, fn, existing))
        return original

    def _pin_control_boundaries(self):
        original = self.runner.execute_model

        def execute(scheduler, *args, **kwargs):
            # The hybrid scheduler may emit empty housekeeping steps. They do
            # not execute the model and must not add TP observation collectives.
            if not scheduler.num_scheduled_tokens:
                return original(scheduler, *args, **kwargs)
            # Fixed boundaries run on both ranks, including while quarantined.
            self.sequence += 1
            ids = list(scheduler.num_scheduled_tokens)
            binding=dict(mode=self.mode,generation=self.generation if self.owner is not None else 0,
                         recipe_sha256=self.recipe_sha256 if self.owner is not None else None)
            rows = self.exchange(dict(rank=self.rank, sequence=self.sequence, ids=ids,
                                      members=self.group.members, quarantined=self.quarantined, owner=self.owner,**binding))
            rows = self._checked_step_replies(rows,binding)
            if (any(r['quarantined'] for r in rows) or
                    any(r['sequence'] != self.sequence or r['ids'] != ids or r['owner'] != self.owner for r in rows)):
                self.quarantined = True
                raise RuntimeError('B3_RECOVERY_REQUIRED_WORKER_BLOCKED')
            self.request_ids = ids
            if self.foundation_protocol is not None:
                self.foundation_protocol.append('execute_begin', scheduled=dict(scheduler.num_scheduled_tokens),
                    metadata_replies=rows)
            new=[i for i in ids if i not in self.requests]
            self.request_count+=len(new);self.requests.extend(new);self.requests=self.requests[-256:]
            if self.owner is not None:self.frame_count+=1
            frame_record=None
            if self.owner is not None and self.measurement:
                frame_record=self.frame_evidence.begin(rank=self.rank,sequence=self.sequence,owner=self.owner,
                    generation=self.generation,recipe_sha256=self.recipe_sha256,scheduled=scheduler.num_scheduled_tokens,
                    counts=self.counts,skipped=getattr(self,'skipped_batch_frames',0))
            self.in_step = True
            try:
                with (self.module_contracts.scope(scheduler) if self.module_contracts is not None else contextlib.nullcontext()), \
                        (self.quant_contracts.scope(scheduler) if self.quant_contracts is not None else contextlib.nullcontext()), \
                        (self.parameter_contracts.scope(scheduler) if self.parameter_contracts is not None else contextlib.nullcontext()), \
                        (self.logits_contracts.scope(scheduler) if self.logits_contracts is not None else contextlib.nullcontext()), \
                        (self.vision_contracts.scope(scheduler) if self.vision_contracts is not None else contextlib.nullcontext()), \
                        (self.rope_contracts.scope(scheduler) if self.rope_contracts is not None else contextlib.nullcontext()), \
                        (self.sampling_contracts.scope(scheduler) if self.sampling_contracts is not None else contextlib.nullcontext()), \
                        (self.collective_contracts.scope(scheduler) if self.collective_contracts is not None else contextlib.nullcontext()), \
                        (self.attention_contracts.scope(scheduler) if self.attention_contracts is not None else contextlib.nullcontext()), \
                        (self.alias_contracts.scope(scheduler) if self.alias_contracts is not None else contextlib.nullcontext()), \
                        (self.kv_backend_contracts.scope(scheduler) if self.kv_backend_contracts is not None else contextlib.nullcontext()), \
                        (Consumption(self) if self.owner is not None else contextlib.nullcontext()):
                    value = original(scheduler, *args, **kwargs)
                from .prepared_runtime import end_frame
                end_frame(self)
                if self.pending and not (self.owner is not None and self.recipe['kind'] == 'logits'):
                    self.failure = self.failure or 'B3_CONSUMER_UNPROVEN'
                    self._record_unconsumed()
                    self._trace_unconsumed()
                    self.pending.clear()
                    self.pending_origins.clear()
            except BaseException as exc:
                # No legal result to return: never replay an operator or fake output.
                self.quarantined = True
                self.failure = self.failure or type(exc).__name__ + ':' + str(exc)
                raise
            finally:
                self.in_step = False
                if frame_record is not None:
                    self.frame_evidence.finish(frame_record,self.counts,getattr(self,'skipped_batch_frames',0),failure=self.failure)
                    if self.recipe['kind'] in ('logits','sampling') and not self.quarantined:
                        self.frame_evidence.expect_sample(frame_record)
            rows = self.exchange(dict(rank=self.rank, members=self.group.members,sequence=self.sequence,owner=self.owner,
                                      failure=self.failure, quarantined=self.quarantined,**binding))
            rows = self._checked_step_replies(rows,binding)
            if any(r['quarantined'] for r in rows):
                self.quarantined = True
            if any(r['failure'] for r in rows):
                self.failure = self.failure or 'B3_PEER_FAILURE'
            if self.foundation_protocol is not None:
                self.foundation_protocol.append('execute_end', metadata_replies=rows, failure=self.failure)
            return value

        self._pin(self.runner, 'execute_model', execute, permanent=True)
        if callable(getattr(self.runner, 'sample_tokens', None)):
            sample_original = self.runner.sample_tokens
            def sample_body(*args, **kwargs):
                if self.owner is None or self.recipe['kind'] != 'logits':
                    if self.foundation_protocol is not None:self.foundation_protocol.append('sample_begin')
                    result = sample_original(*args, **kwargs)
                    if self.foundation_protocol is not None:self.foundation_protocol.append('sample_end')
                    return result
                with Consumption(self):
                    result = sample_original(*args, **kwargs)
                if self.pending:
                    self.failure = self.failure or 'B3_SAMPLER_CONSUMER_UNPROVEN'
                    self._record_unconsumed()
                    self._trace_unconsumed()
                    self.pending.clear()
                    self.pending_origins.clear()
                return result
            def sample(*args, **kwargs):
                before=self.counts.clone() if self.frame_evidence is not None and self.frame_evidence.pending_sample is not None else None
                failed=False
                try:
                    with (self.logits_contracts.sample_scope(args,kwargs) if self.logits_contracts is not None else contextlib.nullcontext()), \
                         (self.sampling_contracts.sample_scope(args,kwargs) if self.sampling_contracts is not None else contextlib.nullcontext()):
                        return sample_body(*args,**kwargs)
                except BaseException:
                    failed=True
                    raise
                finally:
                    if before is not None and not failed:
                        self.frame_evidence.finish_sample(rank=self.rank,sequence=self.sequence,owner=self.owner,
                            generation=self.generation,counts_before=before,counts=self.counts,failure=self.failure)
            self._pin(self.runner, 'sample_tokens', sample, permanent=True)
        logits_original = self.model.compute_logits

        def logits(*args, **kwargs):
            if self.owner is not None and self.recipe['kind']=='matmul':
                from .matmul import HeadMode
                site,module=self.target_cache[self.recipe['name']][0]
                mode=HeadMode(self,site,module)
                with mode:out=logits_original(*args,**kwargs)
                if mode.calls!=1:
                    self.failure=self.failure or 'B3_HEAD_REAL_LINEAR_UNPROVEN'
                    self.counts[0,2].add_(1)
            else:
                out = logits_original(*args, **kwargs)
            if self.foundation_protocol is not None:self.foundation_protocol.logits(out)
            if out is not None and self.request_ids:
                if self.owner is not None and self.recipe['kind'] == 'logits':
                    # compute_logits returns the gathered vocabulary. An
                    # adapter must prove the real vocabulary boundary first.
                    vocabulary = getattr(getattr(self.model, 'config', None), 'vocab_size', None)
                    if vocabulary is None:
                        vocabulary = getattr(getattr(getattr(self.model, 'config', None), 'text_config', None), 'vocab_size', None)
                    require(type(vocabulary) is int and 0 < vocabulary <= out.shape[-1], 'B3_LOGITS_VOCABULARY_UNPROVEN')
                    original_logits=out
                    out = generic.logits_transform(out, generic.RECIPES[self.recipe['name']],
                        site='model.compute_logits', valid_columns=vocabulary, call_index=self.call_ordinals[0])
                    out=self._trace_replacement(self.targets[0],original_logits,out,
                        lambda:generic.logits_transform(original_logits.detach().cpu(),generic.RECIPES[self.recipe['name']],
                            site='model.compute_logits',valid_columns=vocabulary,call_index=self.call_ordinals[0]))
                    self.call_ordinals[0] += 1
                    if out is not original_logits:
                        self.counts[0, 0].add_(1)
                        self.pending[pointer(out)] = (0, out)
                # Observation must not count as the sampler or downstream consumer.
                with _disable_current_modes():
                    # Collect device evidence; copy only when queried at a control boundary.
                    if self.measurement or self.owner is not None or self.row is None:
                        actual_ids=list(getattr(getattr(self.runner,'input_batch',None),'req_ids',[]))
                        joined=(out.ndim==2 and out.shape[0]==len(actual_ids) and
                                len(set(actual_ids))==len(actual_ids) and set(actual_ids)==set(self.request_ids))
                        row_ids=actual_ids if joined else self.request_ids
                        for offset,rid in enumerate(row_ids):
                            selected=out[offset:offset+1] if joined else out
                            flags = torch.stack((torch.isnan(selected).sum(), torch.isposinf(selected).sum(), torch.isneginf(selected).sum()))
                            entry = self.logits.setdefault(rid, [])
                            if len(entry)>=32:
                                self.failure=self.failure or 'B3_LOGITS_EVIDENCE_STEP_BUDGET'
                                continue
                            retained=sum(step['full'].numel()*step['full'].element_size()
                                         for steps in self.logits.values() for step in steps if step['full'] is not None)
                            full=None
                            if self.measurement:
                                if retained+selected.numel()*selected.element_size()<=32*1024*1024:
                                    full=selected.detach().clone()
                                else:self.failure=self.failure or 'B3_MEASUREMENT_32MIB_BUDGET'
                            entry.append(dict(flags=flags, request_row_join=joined,full=full))
                        while len(self.logits)>256:self.logits.pop(next(iter(self.logits)))
            if self.logits_contracts is not None:self.logits_contracts.capture_logits(out)
            return out
        self._pin(self.model, 'compute_logits', logits, permanent=True)

    def _checked_step_replies(self,rows,binding):
        try:
            return self.group.checked_replies(rows,sequence=self.sequence,owner=self.owner,
                binding=(binding['mode'],binding['generation'],binding['recipe_sha256']))
        except Exception as error:
            self.quarantined=True;self.failure=self.failure or str(error)
            raise

    def _select(self, row, name=None):
        self._identity_current()
        name = name or next(n for n, value in RECIPES.items() if value['row'] == row)
        require(name in self.target_cache, self.catalogue.get(name, {}).get('reason', 'B3_UNKNOWN_RECIPE'))
        selected = self.target_cache[name]
        # Only the selected recipe's live object bindings are checked here.
        for path, module in selected:
            if path=='@tp':
                require(module is self.comm_group,'B3_TP_GROUP_OBJECT_CHANGED')
                continue
            actual = self.runner if path.startswith('@runner.') else self.model
            parts = path.removeprefix('@runner.').split('.')
            for part in parts:
                actual = getattr(actual, part)
            require(actual is module, 'B3_TARGET_BINDING_CHANGED_RESTART_BOOTSTRAP_REQUIRED')
        return selected, []

    def inspect(self, name):
        self._identity_current()
        require(name in self.catalogue, 'B3_UNKNOWN_RECIPE')
        return self.catalogue[name]

    def _source_sha(self, path):
        if path is None:
            return None
        if path not in self.file_hash_cache:
            self.file_hash_cache[path] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        return self.file_hash_cache[path]

    def _describe(self, name, pairs):
        definition, digest = recipe(name)
        result = []
        for site, module in pairs:
            fn = module.all_reduce if site=='@tp' else module.forward
            path = inspect.getsourcefile(fn)
            weight = getattr(module, 'weight', None)
            result.append(dict(name=site, type=type(module).__module__ + '.' + type(module).__qualname__,
                               forward_qualname=getattr(fn, '__qualname__', None), source_path=path,
                               source_sha256=self._source_sha(path),
                               weight_shape=list(weight.shape) if weight is not None else None,
                               weight_dtype=str(weight.dtype) if weight is not None else None))
            actual = getattr(module, '_forward_method', None) or getattr(module, 'forward_oot', None)
            if actual is not None:
                actual_path = inspect.getsourcefile(actual)
                result[-1]['actual_forward'] = dict(qualname=getattr(actual, '__qualname__', None),
                    source_path=actual_path, source_sha256=self._source_sha(actual_path))
            if definition['kind']=='rope':
                parent_name=site.rsplit('.',1)[0];parent=self.modules[parent_name]
                parent_path=inspect.getsourcefile(parent.forward)
                result[-1]['fused_parent']=dict(name=parent_name,
                    forward_qualname=getattr(parent.forward,'__qualname__',None),
                    source_path=parent_path,source_sha256=self._source_sha(parent_path))
                cache=module.cos_sin_cache
                result[-1]['rotary_cache']=dict(canonical_module=next(n for n,m in self.modules.items() if m is module),
                    shape=list(cache.shape),dtype=str(cache.dtype),mutated=False)
            if definition['row'] == 14:
                cache = getattr(module.impl, 'key_cache', None)
                if cache is not None:
                    fmt = None
                    physical = cache.numel()*cache.element_size()
                    if cache.device.type == 'npu':
                        import torch_npu
                        fmt=int(torch_npu.get_npu_format(cache))
                        physical=int(torch_npu.get_storage_size(cache))*cache.element_size()
                    result[-1]['key_cache'] = dict(shape=list(cache.shape), stride=list(cache.stride()),
                        storage_offset=cache.storage_offset(), format=fmt, physical_bytes=physical)
        return dict(rank=self.rank, recipe=definition, recipe_sha256=digest, targets=result,
                    fused_parent_count=0, mutation=False, supported=True)

    def replace(self, name, value):
        index = self.indices[name]
        handler = self.recipe['handler']
        with _disable_current_modes():
            if handler == 'generic':
                result = generic.transform(value, generic.RECIPES[self.recipe['name']], site=name,
                                           call_index=self.call_ordinals[index])
            elif handler == 'mantissa0':
                result = primitives.mantissa(value, 0)
            elif handler == 'inf_last':
                result = primitives.nonfinite_row(value)
            elif handler == 'zero':
                result = torch.zeros_like(value)
            else:
                result = value * {'gain256': 256, 'gain8': 8, 'gain_eighth': .125}[handler]
            def reference():
                original=value.detach().cpu()
                if handler=='generic':return generic.transform(original,generic.RECIPES[self.recipe['name']],site=name,
                                                                call_index=self.call_ordinals[index])
                if handler=='mantissa0':return primitives.mantissa(original,0)
                if handler=='inf_last':return primitives.nonfinite_row(original)
                if handler=='zero':return torch.zeros_like(original)
                return original*{'gain256':256,'gain8':8,'gain_eighth':.125}[handler]
            result=self._trace_replacement(name,value,result,reference)
            self.call_ordinals[index] += 1
            if result is not value:
                self.counts[index, 0].add_(1)
                self.pending[pointer(result)] = (index, result)
        return result

    def _trace_replacement(self,site,original,replacement,reference):
        if self.acceptance_trace is None:return replacement
        event=None
        try:
            with _disable_current_modes():
                event=self.acceptance_trace.begin(site=site,frame=self.sequence,request_ids=self.request_ids,eligible=True)
                self.acceptance_trace.prepare(event,original,replacement,reference())
                self.acceptance_trace.applied(event)
            self.trace_pending[pointer(replacement)]=(event,original)
            return replacement
        except Exception as error:
            if event is not None:self.acceptance_trace.fail(event,str(error))
            self.failure=self.failure or str(error)
            self.counts[self.indices[site],2].add_(1)
            return original  # No shared write; preserve a legal forward value.

    def _trace_consumed(self,storage,reader):
        entry=self.trace_pending.pop(storage,None)
        if entry is None:return
        event,original=entry
        try:
            self.acceptance_trace.consumed(event,reader)
            self.acceptance_trace.restored(event,original,boundary='ORIGINAL_UNMODIFIED_AFTER_REAL_CONSUMER')
        except Exception as error:
            self.acceptance_trace.fail(event,str(error));self.failure=self.failure or str(error)
        for p,value in list(self.trace_pending.items()):
            if value[0]==event:self.trace_pending.pop(p)

    def _trace_unconsumed(self):
        for event,_ in self.trace_pending.values():self.acceptance_trace.fail(event,'REAL_CONSUMER_NOT_OBSERVED')
        self.trace_pending.clear()

    def _record_unconsumed(self):
        indices=sorted({index for index,_ in self.pending.values()})
        for index in indices:self.counts[index,2].add_(1)
        if self.consumer_failure_diagnostics is None:
            self.consumer_failure_diagnostics=dict(sequence=self.sequence,requests=list(self.request_ids),
                sites=[self.targets[i] for i in indices],operations=list(self.consumer_operations))

    def enable(self, name, owner, generation, *, control_contract=None):
        if self.contract_store is not None:
            from .contract_runtime import before_enable
            before_enable(self, name, owner, generation, control_contract)
        require(not self.readonly, 'V11_READONLY_SURVEY_CANNOT_ENABLE')
        require(not self.quarantined, 'B3_RECOVERY_REQUIRED')
        require(self.owner is None, 'B3_ALREADY_ENABLED')
        require(isinstance(owner, str) and owner and type(generation) is int and generation > self.generation,
                'B3_OWNER_GENERATION_REQUIRED')
        definition, digest = recipe(name)  # Only this recipe is resolved.
        if definition['kind'] in ('kv','native_kv'):
            require(self.barrier_seen and not self.kv_notices, 'B3_KV_PAGE_BARRIER_REQUIRED')
        pairs, fused = self._select(definition['row'], name)
        names = [n for n, _ in pairs] + [n + '.fused.' + s for n, _ in fused for s in ('q_norm', 'k_norm')]
        require(names and len(set(names)) == len(names), 'B3_TARGET_CENSUS')
        self.owner, self.generation = owner, generation
        self.recipe, self.recipe_sha256, self.row = definition, digest, definition['row']
        self.targets, self.indices = names, {n: i for i, n in enumerate(names)}
        self.call_ordinals = [0] * len(names)
        self.counts = torch.zeros((len(names), 3), dtype=torch.int64, device=self.model_device)
        from .frame_evidence import FrameEvidence
        self.frame_evidence=FrameEvidence(capacity=8192 if self.mode=='acceptance' else 256)
        self.acceptance_trace=None;self.trace_pending.clear()
        self.pending_origins.clear()
        self.weight_trace_regions=[];self.weight_trace_readers={}
        self.kv_trace_events={};self.misdirect_trace_events={}
        if self.mode=='acceptance' and acceptance_supported(definition):
            from .acceptance_trace import AcceptanceTrace
            self.acceptance_trace=AcceptanceTrace(mode=self.mode,rank=self.rank,owner=owner,generation=generation,
                                                   recipe_sha256=digest)
        self.requests, self.logits, self.failure = [], {}, None
        self.consumer_operations=[];self.consumer_failure_diagnostics=None
        self.native_mapping_diagnostics = {}
        self.request_count = self.frame_count = 0
        self.vocabulary_guards = {}
        self.skipped_multi_request_frames = self.skipped_batch_frames = 0
        self.kv_ledger = None  # Never attribute an earlier owner's KV proofs to this cycle.
        try:
            if definition['kind'] in ('transient', 'logits', 'quant', 'input', 'rope', 'matmul', 'attention', 'sampling', 'vision', 'alias', 'communication'):
                pass  # Dispatchers were installed once; owner/indices activate them.
            elif definition['kind'].startswith('native_'):
                self.native=self.native_factory(self.native_config,owner,generation)
            elif definition['kind'] == 'weight':
                from .weights import activate
                activate(self, pairs)
            else:
                self._activate_kv(pairs)
            self.fence()
        except BaseException:
            try:
                self.clean(owner, generation)
            except BaseException:
                self.quarantined = True
            raise
        return self.status()

    def _activate_kv(self, pairs):
        require(not self.kv_ledger or not self.kv_ledger.entries, 'B3_KV_LIVE_LEASES')
        self.kv_ledger = SlotLedger(1 << 30,proof_limit=8192 if self.mode=='acceptance' else 256)
        for name,module in pairs:
            impl = module.impl
            t = impl.key_cache
            require(isinstance(t,torch.Tensor) and t.dtype==torch.bfloat16 and t.ndim==4 and t.is_contiguous(),
                    'B3_KV_WARMUP_CONTIGUOUS_BFLOAT16_REQUIRED')
            require(getattr(impl,'kv_sharing_target_layer_name',None) is None, 'B3_KV_SHARED_CACHE_UNSUPPORTED')
            if t.device.type == 'npu':
                import torch_npu
                require(int(torch_npu.get_npu_format(t)) == 2, 'B3_KV_ND_STORAGE_REQUIRED')
            index = self.indices[name]
            self.kv_pointers[(t.data_ptr(), t.numel())] = (index, name)
            if self.recipe['handler'] in ('generic','misdirect'):
                value = impl.value_cache
                require(value is not None and value.shape == t.shape and value.dtype == t.dtype and value.is_contiguous(),
                        'B3_VALUE_CACHE_LAYOUT_UNPROVEN')
                self.kv_pointers[(value.data_ptr(), value.numel())] = (index, name + '/value')
        for obj,name,wrapper in self.kv_dispatchers:
            require(vars(obj).get(name) is wrapper,'B3_KV_DISPATCHER_CHANGED')

    def _install_kv_dispatchers(self):
        pairs = self.target_cache.get('b3.row14.key_integer_quant.token_post', [])
        for site,module in pairs:
            impl = module.impl
            for method, key_pos in (('reshape_and_cache', 1), ('do_kv_cache_update', 1)):
                original = getattr(impl, method)
                signature = inspect.signature(original)
                def writer(*args, _original=original, _site=site, _impl=impl, _sig=signature, _method=method, _key_pos=key_pos, **kwargs):
                    if self.owner is None or self.recipe['kind'] not in ('kv','native_kv'):
                        return _original(*args, **kwargs)
                    if len(self.request_ids) != 1:
                        self.skipped_multi_request_frames = getattr(self, 'skipped_multi_request_frames', 0) + 1
                        return _original(*args, **kwargs)
                    rid=self.request_ids[0];notice=self.kv_notices.get(rid)
                    require(notice is not None,'B3_KV_ENGINE_NOTICE_MISSING')
                    require(sorted(notice['full_attention_layers'])==sorted(self.targets),'B3_KV_ENGINE_TARGETS_CHANGED')
                    binding=_sig.bind(*args,**kwargs)
                    bound=binding.arguments
                    values = list(args)
                    key = bound['key'];metadata=bound.get('attn_metadata')
                    count=notice['token_count']
                    slots=bound.get('slot_mapping') if metadata is None else metadata.slot_mapping[:metadata.num_actual_tokens]
                    require(slots.numel()==count and key.shape[0]>=count,'B3_KV_ACTUAL_TOKEN_COUNT_CHANGED')
                    allocation=notice['allocation_block_size']
                    pages=[p for g,p in notice['pages'] if g==notice['group_id']]
                    positions=range(notice['token_start'],notice['token_start']+count)
                    require(notice['token_start']>=0 and max(positions)//allocation<len(pages),'B3_KV_TOKEN_PAGE_RANGE')
                    expected=[pages[pos//allocation]*allocation+pos%allocation for pos in positions]
                    expected_tensor=torch.tensor(expected,dtype=slots.dtype,device=slots.device)
                    mapping_valid=(slots.reshape(-1)==expected_tensor).all()
                    index=self.indices[_site]
                    if self.recipe['kind']=='native_kv':
                        result=_original(*args,**kwargs)
                        if count==1 and notice['token_start']>0:
                            cache=_impl.value_cache
                            source=bound['value'][:1].reshape(1,*cache.shape[-2:])[0]
                            actual=cache.view(-1,*cache.shape[-2:])[expected[0]]
                            valid=mapping_valid & (source.view(torch.int16)==actual.view(torch.int16)).all()
                            self.native_kv_writes[_site]=dict(slot=expected[0],valid=valid)
                        return result
                    if self.recipe['handler']=='misdirect':
                        from .kv_misdirect import call
                        return call(self,_site,_impl,notice,expected,mapping_valid,binding,_original)
                    if self.recipe['handler'] == 'generic':
                        candidate = generic.RECIPES[self.recipe['name']]
                        ordinal = self.call_ordinals[index]
                        replacement = generic.transform(key, candidate, site=_site+'/key', call_index=ordinal)
                        replacement_value = generic.transform(bound['value'], candidate, site=_site+'/value', call_index=ordinal)
                        valid = mapping_valid
                    else:
                        pre = None
                        if self.recipe.get('scale_source') == 'pre':
                            pair = self.pre_rope.pop(_site,None)
                            if pair is None or pair[0].data_ptr()!=key.data_ptr() or pair[0].numel()!=key.numel():
                                self.failure=self.failure or 'B3_PRE_ROPE_WRITER_JOIN_UNPROVEN'
                                self.counts[index,2].add_(1)
                                return _original(*args,**kwargs)
                            pre = pair[1].reshape_as(key)
                        replacement, valid = primitives.key_quant(key,
                            granularity=self.recipe['granularity'], format=self.recipe['format'],pre_rope=pre)
                    valid=valid & mapping_valid
                    replacement=torch.where(valid,replacement,key)
                    cache=_impl.key_cache
                    require(cache is not None,'B3_KV_CACHE_NOT_INITIALIZED')
                    required=len(expected)*cache.shape[-2]*cache.shape[-1]*cache.element_size()
                    if self.recipe['handler']=='generic':required*=2
                    require(self.kv_ledger.bytes+required<=self.kv_ledger.budget,'B3_KV_NEW_SLOT_BUDGET')
                    trace_key=trace_value=None
                    if self.acceptance_trace is not None:
                        from . import kv_trace
                        with _disable_current_modes():
                            try:
                                if not bool(valid.item()):raise ValueError('B3_KV_ACCEPTANCE_INVALID_MAPPING_OR_SOURCE')
                                if self.recipe['handler']=='generic':
                                    oracle=generic.transform(key.detach().cpu(),candidate,site=_site+'/key',call_index=ordinal)
                                    oracle_value=generic.transform(bound['value'].detach().cpu(),candidate,site=_site+'/value',call_index=ordinal)
                                else:
                                    oracle,_=primitives.key_quant(key.detach().cpu(),granularity=self.recipe['granularity'],
                                        format=self.recipe['format'],pre_rope=pre.detach().cpu() if pre is not None else None)
                                trace_key=kv_trace.prepare(self,_site,cache,expected,notice,key,replacement,oracle)
                                if self.recipe['handler']=='generic':
                                    trace_value=kv_trace.prepare(self,_site+'/value',_impl.value_cache,expected,notice,
                                        bound['value'],replacement_value,oracle_value)
                            except ValueError as error:
                                self.failure=self.failure or str(error);self.counts[index,2].add_(1)
                                return _original(*args,**kwargs)
                    self.kv_ledger.capture(_site,cache,expected,notice,valid)
                    if self.recipe['handler'] == 'generic':
                        self.kv_ledger.capture(_site+'/value', _impl.value_cache, expected, notice, valid)
                        binding.arguments['value'] = torch.where(valid, replacement_value, bound['value'])
                    self.call_ordinals[index] += 1
                    self.counts[index, 0].add_(valid.to(torch.int64))
                    self.counts[index, 2].add_((~valid).to(torch.int64))
                    original_value = bound['value'] if self.recipe['handler'] != 'generic' else (
                        kwargs.get('value') if 'value' in kwargs else values[2])
                    binding.arguments['key'] = replacement
                    result=_original(*binding.args, **binding.kwargs)
                    if self.acceptance_trace is not None:
                        with _disable_current_modes():
                            kv_trace.written(self,trace_key,cache,expected)
                            if trace_value is not None:kv_trace.written(self,trace_value,_impl.value_cache,expected)
                    # Change KV writer inputs only. A direct no-cache prefill
                    # consumer retains its original K argument.
                    if _method=='reshape_and_cache':
                        result=(result[0],key,original_value,*result[3:])
                    return result
                self._pin(impl, method, writer, permanent=True)
                self.kv_dispatchers.append((impl,method,writer))
            original_consumer = impl.forward_impl
            def consumer(*args, _original=original_consumer, _site=site, _impl=impl, **kwargs):
                if self.owner is not None and self.recipe['kind'] in ('native_attention','native_kv') and _site in self.indices:
                    from .native import FIACapture,KVTail
                    mode=FIACapture(self,_site,_original,args,kwargs) if self.recipe['kind']=='native_attention' else KVTail(self,_site,_impl)
                    with _disable_current_modes(),mode:return _original(*args,**kwargs)
                if self.owner is not None and self.recipe['kind']=='attention' and _site in self.indices:
                    from .attention import AttentionMode
                    with _disable_current_modes(), Consumption(self), AttentionMode(self,_site):
                        return _original(*args,**kwargs)
                if self.owner is None or self.recipe['kind'] != 'kv':
                    return _original(*args, **kwargs)
                # vLLM's outer custom attention op hides its internals from an
                # execute_model-level TorchDispatchMode. Enter inside that op,
                # at the real backend consumer, without double-counting modes.
                with _disable_current_modes(), Consumption(self):
                    return _original(*args, **kwargs)
            self._pin(impl, 'forward_impl', consumer, permanent=True)
            self.kv_dispatchers.append((impl,'forward_impl',consumer))

    def page_notice(self, action, payload):
        self.barrier_seen=True
        rid=payload['request_id']
        if action=='before_execute':
            previous=self.kv_notices.get(rid)
            require(previous is None or previous['request_generation']==payload['request_generation'], 'B3_KV_REQUEST_GENERATION_CHANGED')
            self.kv_notices[rid]=payload
        elif action=='before_free':
            require(rid in self.kv_notices and self.kv_notices[rid]['request_generation']==payload['request_generation'], 'B3_KV_FREE_TICKET_MISMATCH')
            self.fence()
            if self.kv_ledger is not None:
                self.kv_ledger.release(payload)
                if self.acceptance_trace is not None:
                    from .kv_trace import restored
                    restored(self,rid)
            self.fence()
            del self.kv_notices[rid]
        else:
            raise ValueError('B3_KV_NOTICE_UNKNOWN')
        return dict(rank=self.rank,sequence=payload['sequence'],request_id=rid,
            request_generation=payload['request_generation'],acknowledged=True,
            device_readers_complete=action=='before_free',bytes_restored=action=='before_free',
            request_leases=sum(key[1]==rid for key in self.kv_ledger.entries) if self.kv_ledger else 0)

    def clean(self, owner, generation):
        require(self.owner == owner and self.generation == generation, 'B3_OWNER_MISMATCH')
        require(not self.in_step, 'B3_INFLIGHT_MODEL_STEP')
        self.fence()
        require(not self.kv_ledger or not self.kv_ledger.entries, 'B3_KV_RELEASE_BARRIER_NOT_COMPLETED')
        require(self.native is None or self.native.count()==0,'B3_NATIVE_LIVE_REGIONS_RECOVERY_REQUIRED')
        if self.hccl_native is not None:
            hccl=self.hccl_native.audit()
            require(hccl['state']==0 and hccl['buffer_bytes']==0,'B3_HCCL_STATE_NOT_RELEASED')
        for obj, name, wrapper, _ in self.method_pins:
            require(vars(obj).get(name) is wrapper, 'B3_WRAPPER_OWNER_CHANGED')
        proofs = [s.restore() for s in self.snapshots]
        if self.acceptance_trace is not None and self.recipe['kind']=='weight':
            from .weight_trace import restored
            restored(self)
        for obj, name, wrapper, previous in reversed(self.method_pins):
            if previous is None:
                delattr(obj, name)
            else:
                setattr(obj, name, previous)
        for hook in self.hooks:
            hook.remove()
        self.fence()
        previous = self.status()
        self.method_pins.clear()
        self.hooks.clear()
        self.snapshots.clear()
        self.pending.clear()
        self.pending_origins.clear()
        self.trace_pending.clear()
        from .prepared_runtime import clear_after_recovery
        clear_after_recovery(self)
        self.weight_trace_regions.clear();self.weight_trace_readers.clear()
        self.weight_pointers.clear()
        self.kv_pointers.clear()
        self.parents.clear()
        self.owner = None
        self.row = None
        self.native=None
        self.native_residuals.clear();self.native_fia_sources.clear();self.native_kv_writes.clear()
        return dict(rank=self.rank, restored=True, snapshots=proofs, final=previous,
                    audit=self.audit())

    def audit(self):
        from .prepared_runtime import pending as prepared_pending
        hccl=self.hccl_native.audit() if self.hccl_native is not None else dict(state=0,buffer_bytes=0,library_sha256=None)
        return dict(rank=self.rank, owner=self.owner,
                    active_hooks=len(self.targets) if self.owner is not None and self.recipe['kind'] in ('transient', 'logits') else len(self.hooks),
                    installed_dispatchers=len(self.dispatch_hooks),
                    installed_kv_dispatchers=len(self.kv_dispatchers),
                    kv_leases=len(self.kv_ledger.entries) if self.kv_ledger else 0,
                    method_pins=len(self.method_pins), snapshots=len(self.snapshots),
                    native_regions=self.native.count() if self.native is not None else 0,
                    hccl_state=hccl['state'],hccl_buffer_bytes=hccl['buffer_bytes'],hccl_library_sha256=hccl['library_sha256'],
                    pending=len(self.pending)+prepared_pending(self), recovery_required=(self.quarantined or hccl['state']!=0 or hccl['buffer_bytes']!=0))

    def status(self):
        counts = self.counts.cpu().tolist() if hasattr(self, 'counts') else []
        return dict(rank=self.rank, owner=self.owner, generation=self.generation,
                    recipe=self.recipe, recipe_sha256=self.recipe_sha256,
                    targets=[dict(name=n, applied=c[0], consumed=c[1], failed=c[2]) for n, c in zip(self.targets, counts)],
                    requests=list(self.requests), failure=self.failure, audit=self.audit(),
                    consumer_failure_diagnostics=self.consumer_failure_diagnostics,
                    request_count=self.request_count,frame_count=self.frame_count,
                    count_basis='scheduled_frame',mode=self.mode,measurement=self.measurement,
                    acceptance_trace=self.acceptance_trace.summary() if self.acceptance_trace else None,
                    acceptance_trace_scope='PER_RECIPE_PROOF_ADAPTER_SEE_CAPABILITIES',
                    vocabulary_guards=self.vocabulary_guards,
                    skipped_multi_request_frames=getattr(self, 'skipped_multi_request_frames', 0),
                    skipped_batch_frames=getattr(self, 'skipped_batch_frames', 0),
                    skipped_no_destination=getattr(self, 'skipped_no_destination', 0),
                    snapshot_bytes=sum(s.size for s in self.snapshots)+(self.kv_ledger.bytes if self.kv_ledger else 0),
                    kv_peak_snapshot_bytes=self.kv_ledger.peak_bytes if self.kv_ledger else 0,
                    kv_restore_proofs=self.kv_ledger.proofs if self.kv_ledger else [],
                    kv_proof_records_total=self.kv_ledger.proof_records_total if self.kv_ledger else 0,
                    kv_proof_records_dropped=self.kv_ledger.proof_records_dropped if self.kv_ledger else 0,
                    native_mapping_diagnostics=self.native_mapping_diagnostics)

    def score(self, request_id, position, token_id):
        from .measurement import score_record
        self.fence()
        cfg=getattr(self.model,'config',None)
        vocabulary=getattr(cfg,'vocab_size',None) or getattr(getattr(cfg,'text_config',None),'vocab_size',None)
        return dict(rank=self.rank,recipe_sha256=self.recipe_sha256,
                    **score_record(self.logits,request_id,position,token_id,vocabulary))

    def evidence(self, request_id=None):
        self.fence()
        result = {}
        for rid, steps in self.logits.items():
            if request_id is not None and rid!=request_id and not rid.startswith(request_id+'-'):
                continue
            rows = []
            for step in steps:
                row = dict(zip(('nan', 'posinf', 'neginf'), step['flags'].cpu().tolist()))
                row['request_row_join']=step.get('request_row_join',False)
                if step['full'] is not None:
                    full = step['full'].float().cpu()
                    row['logits_sha256'] = hashlib.sha256(full.numpy().tobytes()).hexdigest()
                    # NLL uses the API's supplied, fixed next-token id; full raw
                    # logits stay on the Worker and are saved by a separate RPC.
                rows.append(row)
            result[rid] = rows
        return dict(rank=self.rank, requests=result, recipe_sha256=self.recipe_sha256)


class B3PilotExtension:
    def demoncat_b3_page(self, action, payload):
        import os
        require(os.environ.get('DCAT_B3_PILOT_AUTHORITY')=='dedicated-development-only' and
                os.environ.get('DCAT_B3_KV_ENGINE')=='1','B3_KV_ENGINE_AUTHORITY_REQUIRED')
        if not hasattr(self,'_b3_pilot'):
            self._b3_pilot=Runtime(self)
        try:
            return self._b3_pilot.page_notice(action,payload)
        except Exception:
            self._b3_pilot.quarantined=True
            raise

    def demoncat_b3(self, action, payload=None):
        import os
        require(os.environ.get('DCAT_B3_PILOT_AUTHORITY') == 'dedicated-development-only', 'B3_AUTHORITY_REQUIRED')
        payload = payload or {}
        if not hasattr(self, '_b3_pilot'):
            self._b3_pilot = Runtime(self)
        r = self._b3_pilot
        try:
            if action == 'bootstrap':
                value = r.bootstrap()
            elif action == 'enable':
                value = r.enable(payload['name'], payload['owner'], payload['generation'])
            elif action == 'clean':
                value = r.clean(payload['owner'], payload['generation'])
            elif action == 'rollback_if_owner':
                if r.owner is None:
                    value = dict(rank=r.rank, unchanged=True, recovery_required=r.quarantined)
                else:
                    value = r.clean(payload['owner'], payload['generation'])
            elif action == 'quarantine':
                r.quarantined = True
                r.failure = r.failure or payload['reason']
                value = r.audit()
            elif action == 'status':
                value = r.status()
            elif action == 'inspect':
                value = r.inspect(payload['name'])
            elif action == 'audit':
                value = r.audit()
            elif action == 'evidence':
                value = r.evidence(payload.get('request_id'))
            elif action == 'measurement':
                r.measurement = payload['enabled'] is True
                r.logits.clear()
                value = dict(rank=r.rank, measurement=r.measurement)
            else:
                raise ValueError('B3_UNKNOWN_CONTROL')
            return dict(ok=True, value=value, rank=self.rank)
        except Exception as exc:
            if action == 'clean':
                r.quarantined = True
            return dict(ok=False, code=str(exc), type=type(exc).__name__, rank=self.rank,
                        audit=r.audit())
