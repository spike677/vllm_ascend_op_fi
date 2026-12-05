"""B.3 Worker candidate. Hooks do no host tensor reads.

The launcher binds a private API, serializes traffic and disables prefix cache.
Persistent controls additionally drain and pause the scheduler. This deliberately
bounded pilot does not implement general concurrent page lifecycle management.
"""
import hashlib
import inspect
import json
import types
import time
import contextlib
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes
from . import primitives, generic
from .group import Group, actual_group
from .recipes import recipe, SemanticTargets, RECIPES
from .storage import Snapshot, SlotLedger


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


class Consumption(TorchDispatchMode):
    def __init__(self, runtime):
        super().__init__()
        self.r = runtime

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        r = self.r
        kwargs = kwargs or {}
        used = {pointer(t) for t in tensors((args, kwargs))}
        pending = [(p, r.pending[p][0]) for p in used if p in r.pending]
        copies = pending if func._schema.name in ('aten::clone', 'aten::_to_copy', 'aten::copy_') else []
        if copies or any(ret.alias_info is not None for ret in func._schema.returns):
            pending = []
        result = func(*args, **kwargs)
        with _disable_current_modes():
            if copies:
                indices={index for _,index in copies}
                if len(indices)!=1:
                    r.failure=r.failure or 'B3_CONSUMER_COPY_ATTRIBUTION_AMBIGUOUS'
                else:
                    index=next(iter(indices))
                    for p,_ in copies:r.pending.pop(p,None)
                    for output in tensors(result):r.pending[pointer(output)]=(index,output)
            for p, index in pending:
                r.counts[index, 1].add_(1)
                del r.pending[p]
            name = func._schema.name
            if 'quant_matmul' in name or name in ('aten::linear', 'aten::mm', 'aten::addmm'):
                for p in used.intersection(r.weight_pointers):
                    r.counts[r.weight_pointers[p], 1].add_(1)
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
        return result


class Runtime:
    def __init__(self, worker, *, exchange=None, group=None, mode='daily'):
        started = time.monotonic()
        self.worker = worker
        self.runner = worker.model_runner
        self.model = self.runner.model
        self.model_device = next(self.model.parameters()).device
        require(mode in ('daily', 'acceptance'), 'B3_MODE_INVALID')
        self.mode = mode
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
        self.weight_pointers = {}
        self.kv_pointers = {}
        self.kv_ledger = None
        self.kv_notices = {}
        self.barrier_seen = False
        self.kv_dispatchers = []
        self.requests = []
        self.request_ids = []
        self.logits = {}
        self.measurement = False
        self.sequence = 0
        self.in_step = False
        self.modules = dict(self.model.named_modules())
        resolver = SemanticTargets(self.model, self.modules, self.runner)
        self.target_cache, self.catalogue, self.dispatch_hooks = {}, {}, []
        self.file_hash_cache = {}
        self.weight_metadata = {}
        self.vocabulary_guards = {}
        self.pre_rope = {}
        self.global_bindings = []
        # One initialization RPC resolves every pilot role. An unsupported
        # recipe cannot prevent unrelated, supported roles from bootstrapping.
        for name, definition in RECIPES.items():
            try:
                ready_handlers = {'gain256', 'gain8', 'gain_eighth', 'zero', 'mantissa0',
                                  'inf_last', 'weight_requant', 'weight_sign', 'generic', 'key_quant',
                                  'saturation','requant','floor','batch','scale_over','scale_transfer','requant_output','input_gain',
                                  'weight_scale', 'vocabulary_zero', 'position_clip', 'position_row_swap',
                                  'accumulation_precision', 'accumulation_range', 'denominator64', 'noise_bias'}
                require(definition['handler'] in ready_handlers, 'B3_HANDLER_IMPLEMENTATION_PENDING:' + definition['handler'])
                if definition['kind'] == 'logits':
                    require(callable(getattr(self.runner, 'sample_tokens', None)), 'B3_SAMPLER_BOUNDARY_REQUIRED')
                    cfg = getattr(self.model, 'config', None)
                    vocabulary = getattr(cfg, 'vocab_size', None) or getattr(getattr(cfg, 'text_config', None), 'vocab_size', None)
                    require(type(vocabulary) is int and vocabulary > 0, 'B3_LOGITS_VOCABULARY_UNPROVEN')
                applicability = self.group.applicability(definition['sharding'], self.mode)
                require(applicability['applicable'], applicability.get('reason', 'B3_ENVIRONMENT_NOT_APPLICABLE'))
                pairs = resolver.resolve(definition['scope'])
                require(bool(pairs), 'B3_SEMANTIC_ROLE_EMPTY')
                if definition['kind']=='sampling':
                    from .sampling import validate
                    validate(self)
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
                if definition['kind']=='attention':
                    from .attention import validate
                    for _,m in pairs:validate(self,m.impl)
                if definition['kind'] == 'kv':
                    require(all(type(getattr(m, 'impl', None)).__name__ == 'AscendAttentionBackendImpl' for _, m in pairs),
                            'B3_KV_BACKEND_ADAPTER_REQUIRED')
                self.target_cache[name] = pairs
                self.catalogue[name] = dict(self._describe(name, pairs), applicability=applicability)
            except ValueError as exc:
                self.catalogue[name] = dict(name=name, supported=False, reason=str(exc))
        self._install_dispatchers()
        self._install_kv_dispatchers()
        from .quant import install as install_quant
        install_quant(self)
        from .rope import install as install_rope
        install_rope(self)
        from .sampling import install as install_sampling
        install_sampling(self)
        self._pin_control_boundaries()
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

    def bootstrap(self):
        self._identity_current()
        return dict(rank=self.rank, configure_seconds=self.configure_seconds,
                    recipes=self.catalogue, configured_once=True,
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
        if not permanent:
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
            rows = self.exchange(dict(rank=self.rank, sequence=self.sequence, ids=ids,
                                      members=self.group.members, quarantined=self.quarantined, owner=self.owner))
            rows = self.group.checked_replies(rows, sequence=self.sequence, owner=self.owner)
            if (any(r['quarantined'] for r in rows) or
                    any(r['sequence'] != self.sequence or r['ids'] != ids or r['owner'] != self.owner for r in rows)):
                self.quarantined = True
                raise RuntimeError('B3_RECOVERY_REQUIRED_WORKER_BLOCKED')
            self.request_ids = ids
            self.requests.extend(i for i in ids if i not in self.requests)
            self.in_step = True
            try:
                with Consumption(self) if self.owner is not None else contextlib.nullcontext():
                    value = original(scheduler, *args, **kwargs)
                if self.pending and not (self.owner is not None and self.recipe['kind'] == 'logits'):
                    self.failure = self.failure or 'B3_CONSUMER_UNPROVEN'
                    self.pending.clear()
            except BaseException as exc:
                # No legal result to return: never replay an operator or fake output.
                self.quarantined = True
                self.failure = self.failure or type(exc).__name__ + ':' + str(exc)
                raise
            finally:
                self.in_step = False
            rows = self.exchange(dict(rank=self.rank, failure=self.failure, quarantined=self.quarantined))
            if any(r['quarantined'] for r in rows):
                self.quarantined = True
            if any(r['failure'] for r in rows):
                self.failure = self.failure or 'B3_PEER_FAILURE'
            return value

        self._pin(self.runner, 'execute_model', execute, permanent=True)
        if callable(getattr(self.runner, 'sample_tokens', None)):
            sample_original = self.runner.sample_tokens
            def sample(*args, **kwargs):
                if self.owner is None or self.recipe['kind'] != 'logits':
                    return sample_original(*args, **kwargs)
                with Consumption(self):
                    result = sample_original(*args, **kwargs)
                if self.pending:
                    self.failure = self.failure or 'B3_SAMPLER_CONSUMER_UNPROVEN'
                    self.pending.clear()
                return result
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
            if out is not None and self.request_ids:
                if self.owner is not None and self.recipe['kind'] == 'logits':
                    # compute_logits returns the gathered vocabulary. An
                    # adapter must prove the real vocabulary boundary first.
                    vocabulary = getattr(getattr(self.model, 'config', None), 'vocab_size', None)
                    if vocabulary is None:
                        vocabulary = getattr(getattr(getattr(self.model, 'config', None), 'text_config', None), 'vocab_size', None)
                    require(type(vocabulary) is int and 0 < vocabulary <= out.shape[-1], 'B3_LOGITS_VOCABULARY_UNPROVEN')
                    out = generic.logits_transform(out, generic.RECIPES[self.recipe['name']],
                        site='model.compute_logits', valid_columns=vocabulary, call_index=self.call_ordinals[0])
                    self.call_ordinals[0] += 1
                    self.counts[0, 0].add_(1)
                    self.pending[pointer(out)] = (0, out)
                # Collect device evidence; copy only when queried at a control boundary.
                if self.measurement or self.row in (None, 0, 18, 23):
                    flags = torch.stack((torch.isnan(out).sum(), torch.isposinf(out).sum(), torch.isneginf(out).sum()))
                    for rid in self.request_ids:
                        entry = self.logits.setdefault(rid, [])
                        require(len(entry) < 32, 'B3_LOGITS_BUDGET')
                        entry.append(dict(flags=flags, full=out.detach().clone() if self.measurement else None))
            return out
        self._pin(self.model, 'compute_logits', logits, permanent=True)

    def _select(self, row, name=None):
        self._identity_current()
        name = name or next(n for n, value in RECIPES.items() if value['row'] == row)
        require(name in self.target_cache, self.catalogue.get(name, {}).get('reason', 'B3_UNKNOWN_RECIPE'))
        selected = self.target_cache[name]
        # Only the selected recipe's live object bindings are checked here.
        for path, module in selected:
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
            fn = module.forward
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
            self.call_ordinals[index] += 1
            self.counts[index, 0].add_(1)
            self.pending[pointer(result)] = (index, result)
        return result

    def enable(self, name, owner, generation):
        require(not self.quarantined, 'B3_RECOVERY_REQUIRED')
        require(self.owner is None, 'B3_ALREADY_ENABLED')
        require(isinstance(owner, str) and owner and type(generation) is int and generation > self.generation,
                'B3_OWNER_GENERATION_REQUIRED')
        definition, digest = recipe(name)  # Only this recipe is resolved.
        if definition['kind'] == 'kv':
            require(self.barrier_seen and not self.kv_notices, 'B3_KV_PAGE_BARRIER_REQUIRED')
        pairs, fused = self._select(definition['row'], name)
        names = [n for n, _ in pairs] + [n + '.fused.' + s for n, _ in fused for s in ('q_norm', 'k_norm')]
        require(names and len(set(names)) == len(names), 'B3_TARGET_CENSUS')
        self.owner, self.generation = owner, generation
        self.recipe, self.recipe_sha256, self.row = definition, digest, definition['row']
        self.targets, self.indices = names, {n: i for i, n in enumerate(names)}
        self.call_ordinals = [0] * len(names)
        self.counts = torch.zeros((len(names), 3), dtype=torch.int64, device=self.model_device)
        self.requests, self.logits, self.failure = [], {}, None
        self.vocabulary_guards = {}
        self.skipped_multi_request_frames = self.skipped_batch_frames = 0
        self.kv_ledger = None  # Never attribute an earlier owner's KV proofs to this cycle.
        try:
            if definition['kind'] in ('transient', 'logits', 'quant', 'input', 'rope', 'matmul', 'attention', 'sampling'):
                pass  # Dispatchers were installed once; owner/indices activate them.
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
        self.kv_ledger = SlotLedger(1 << 30)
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
            if self.recipe['handler'] == 'generic':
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
                    if self.owner is None or self.recipe['kind'] != 'kv':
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
                    # Change KV writer inputs only. A direct no-cache prefill
                    # consumer retains its original K argument.
                    if _method=='reshape_and_cache':
                        result=(result[0],key,original_value,*result[3:])
                    return result
                self._pin(impl, method, writer, permanent=True)
                self.kv_dispatchers.append((impl,method,writer))
            original_consumer = impl.forward_impl
            def consumer(*args, _original=original_consumer, _site=site, **kwargs):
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
        for obj, name, wrapper, _ in self.method_pins:
            require(vars(obj).get(name) is wrapper, 'B3_WRAPPER_OWNER_CHANGED')
        proofs = [s.restore() for s in self.snapshots]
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
        self.weight_pointers.clear()
        self.kv_pointers.clear()
        self.parents.clear()
        self.owner = None
        self.row = None
        return dict(rank=self.rank, restored=True, snapshots=proofs, final=previous,
                    audit=self.audit())

    def audit(self):
        return dict(rank=self.rank, owner=self.owner,
                    active_hooks=len(self.targets) if self.owner is not None and self.recipe['kind'] in ('transient', 'logits') else len(self.hooks),
                    installed_dispatchers=len(self.dispatch_hooks),
                    installed_kv_dispatchers=len(self.kv_dispatchers),
                    kv_leases=len(self.kv_ledger.entries) if self.kv_ledger else 0,
                    method_pins=len(self.method_pins), snapshots=len(self.snapshots),
                    pending=len(self.pending), recovery_required=self.quarantined)

    def status(self):
        counts = self.counts.cpu().tolist() if hasattr(self, 'counts') else []
        return dict(rank=self.rank, owner=self.owner, generation=self.generation,
                    recipe=self.recipe, recipe_sha256=self.recipe_sha256,
                    targets=[dict(name=n, applied=c[0], consumed=c[1], failed=c[2]) for n, c in zip(self.targets, counts)],
                    requests=list(self.requests), failure=self.failure, audit=self.audit(),
                    vocabulary_guards=self.vocabulary_guards,
                    skipped_multi_request_frames=getattr(self, 'skipped_multi_request_frames', 0),
                    skipped_batch_frames=getattr(self, 'skipped_batch_frames', 0),
                    snapshot_bytes=sum(s.size for s in self.snapshots)+(self.kv_ledger.bytes if self.kv_ledger else 0),
                    kv_peak_snapshot_bytes=self.kv_ledger.peak_bytes if self.kv_ledger else 0,
                    kv_restore_proofs=self.kv_ledger.proofs if self.kv_ledger else [])

    def evidence(self, request_id=None):
        self.fence()
        result = {}
        for rid, steps in self.logits.items():
            if request_id is not None and not rid.startswith(request_id):
                continue
            rows = []
            for step in steps:
                row = dict(zip(('nan', 'posinf', 'neginf'), step['flags'].cpu().tolist()))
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
