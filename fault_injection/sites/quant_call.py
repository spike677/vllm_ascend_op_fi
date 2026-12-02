"""Source-pinned W8A8 interception for 31/34 only. Old sites are untouched.

Each quant/QMM pair belongs to one scheme.apply and one stream. Whole-output
leases accept only a proved full-region value read; partial reads, writers and
asynchronous collectives fail closed. No device completion is inferred from a
Python return: RegionLeases completes an event on the recorded stream.
"""
import hashlib
import inspect
import threading
from pathlib import Path
import torch
from torch.utils._python_dispatch import _disable_current_modes
from .projection39 import ProjectionConsumerMode, tensors
from .mla28 import require, fingerprint
from fault_injection.engines.region_lease import exact
from fault_injection.engines.splitk_cast import operands, reference, splitk_cast, relative_max_error
from fault_injection.engines.quant_path31 import replace_scales, dequant_requant
from fault_injection.effect_summary import numeric_change, actual_request_effect

SOURCE_SHA = 'ac9bd6ec05356b639665ec05ae21b19e1d0f0dc6723f7568b2f0ab70821285de'


class WholeOutputConsumerMode(ProjectionConsumerMode):
    """Reuse the existing lease completion; strengthen membership to full bytes."""
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        schema = func._schema
        view = any(r.alias_info is not None for r in schema.returns) and not schema.is_mutable
        metadata = schema.name in ('aten::empty_like', 'aten::zeros_like', 'aten::ones_like',
            'aten::full_like', 'aten::new_empty', 'aten::new_empty_strided',
            'aten::new_zeros', 'aten::new_ones', 'aten::new_full', 'aten::is_pinned',
            # Ascend uses x only for shape; returning residual is not an x value read.
            'vllm::maybe_chunk_residual')
        matched = []
        for lease in self.pending:
            region = lease['region']
            reads = False
            for index, argument in enumerate(schema.arguments):
                value = args[index] if index < len(args) else kwargs.get(argument.name)
                for t in tensors(value):
                    if t.device != region.device or t.untyped_storage()._cdata != region.untyped_storage()._cdata:
                        continue
                    require(argument.alias_info is None or not argument.alias_info.is_write,
                            'QUANT_OUTPUT_CONSUMER_WRITES_REGION')
                    if view or metadata:
                        continue
                    require(t.dtype == region.dtype and t.is_contiguous()
                            and t.storage_offset() <= region.storage_offset()
                            and t.storage_offset() + t.numel() >= region.storage_offset() + region.numel(),
                            'QUANT_OUTPUT_FULL_REGION_READ_UNPROVEN')
                    require(not any(x in schema.name.lower() for x in ('c10d', 'allreduce', 'all_reduce', 'hccl')),
                            'QUANT_OUTPUT_COLLECTIVE_STREAM_UNPROVEN')
                    reads = True
            if reads:
                matched.append(lease)
        result = func(*args, **kwargs)
        # Completion, byte restoration and allocation generation checks are
        # the original RegionLeases/ProjectionConsumerMode implementation.
        self.complete_consumers(matched, schema.name)
        for lease in matched:
            e = lease['event']
            e['consumers'] = [schema.name]
            if e.get('applied'):
                e['actual_request_effect'] = actual_request_effect(dict(
                    request_id=e['request_ids'][0], phase='fault', invocation=e['ordinal'],
                    input=dict(q_sha256=e['q_sha256']), mechanism=dict(events=[e])))
        return result


class QuantCallSite:
    def __init__(self, model, runner, *, fault, region_leases, options):
        self.model, self.runner, self.fault = model, runner, fault
        self.region_leases, self.options = region_leases, options
        self.mode = WholeOutputConsumerMode(region_leases)
        self.local = threading.local()
        self.events, self.sites, self.hooks, self.patches = [], [], [], []
        self.uncovered, self.excluded, self.forward_calls = [], [], []
        self.active = False
        self.previous = {}
        self.weight_donors = {}
        self.occurrences = {}

    @property
    def pending(self):
        return len(self.mode.pending)

    def actual_rows(self):
        from vllm.forward_context import get_forward_context
        metadata = get_forward_context().attn_metadata
        items = list(metadata.values()) if isinstance(metadata, dict) else [metadata]
        counts = {int(m.num_actual_tokens) for m in items if hasattr(m, 'num_actual_tokens')}
        require(len(counts) == 1, 'QUANT_ROWS_ACTUAL_TOKEN_METADATA_UNPROVEN')
        return counts.pop()

    def prepare_input(self, name, module, x):
        return x

    def candidate_types(self):
        from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear
        return (ColumnParallelLinear, RowParallelLinear)

    def install(self):
        import torch_npu
        from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear, QKVParallelLinear
        candidates, seen = [], set()
        for name, module in self.model.named_modules():
            if not isinstance(module, self.candidate_types()):
                continue
            scheme = getattr(getattr(module, 'quant_method', None), 'quant_method', None)
            if type(scheme).__name__ != 'AscendW8A8DynamicLinearMethod':
                continue
            require(hashlib.sha256(Path(inspect.getsourcefile(type(scheme))).read_bytes()).hexdigest() == SOURCE_SHA,
                    'QUANT_ROWS_SCHEME_SOURCE_CHANGED')
            require(id(scheme) not in seen and 'apply' not in vars(scheme), 'QUANT_ROWS_SCHEME_ALREADY_OWNED')
            seen.add(id(scheme))
            require(getattr(module, '_chunk_size', 0) == 0, 'QUANT_ROWS_CHUNKED_QMM_UNSUPPORTED')
            candidates.append((name, module, scheme))
        require(candidates, 'QUANT_ROWS_NO_DYNAMIC_LINEAR_SITES')
        names = [n for n, _, _ in candidates]
        # QKV outputs are split into independent consumers. A whole-output
        # lease cannot be released after just the Q read. Still observe their
        # quant calls as donor sources, but never select them as write targets.
        targetable = [n for n, m, _ in candidates if not isinstance(m, QKVParallelLinear)
                      and n.rsplit('.', 1)[-1] in ('o_proj', 'out_proj', 'down_proj', 'gate_up_proj')]
        if self.options.target_layers:
            require(set(self.options.target_layers) <= set(targetable), 'QUANT_ROWS_FULL_OUTPUT_TARGET_UNPROVEN')
            self.targets = set(self.options.target_layers)
        else:
            require(targetable, 'QUANT_ROWS_NO_FULL_OUTPUT_TARGET')
            start = max(0, (len(targetable) - self.options.target_count) // 2)
            self.targets = set(targetable[start:start + self.options.target_count])
        self.sites = names
        self.npu = torch_npu
        self.real_quant, self.real_qmm = torch_npu.npu_dynamic_quant, torch_npu.npu_quant_matmul
        require(not getattr(self.real_quant, '_dcat_site', False) and not getattr(self.real_qmm, '_dcat_site', False),
                'QUANT_ROWS_OPERATOR_ALREADY_OWNED')

        def enter(*unused):
            require(not self.active and not self.pending, 'QUANT_ROWS_FORWARD_OVERLAP')
            self.previous.clear(); self.weight_donors.clear()
            self.forward_calls.append({})
            self.mode.__enter__(); self.active = True

        def leave(*unused):
            require(self.active and not self.pending, 'QUANT_ROWS_CONSUMER_MISSING')
            self.mode.__exit__(None, None, None); self.active = False
            self.previous.clear(); self.weight_donors.clear()

        def quant(x, *args, **kwargs):
            c = getattr(self.local, 'context', None)
            if c is None:
                return self.real_quant(x, *args, **kwargs)
            require(c['x'] is x and c['quant'] is None, 'QUANT_ROWS_DYNAMIC_CALL_JOIN_FAILED')
            result = self.real_quant(x, *args, **kwargs)
            require(type(result) in (tuple, list) and len(result) == 2, 'QUANT_ROWS_DYNAMIC_RETURN_CHANGED')
            c['quant'] = result
            return result

        def qmm(q, w, ws, *args, **kwargs):
            c = getattr(self.local, 'context', None)
            if c is None:
                return self.real_qmm(q, w, ws, *args, **kwargs)
            require(not args and c['qmm'] == 0, 'QUANT_ROWS_SINGLE_QMM_REQUIRED')
            c['qmm'] += 1
            return self.qmm(c, q, w, ws, kwargs)

        quant._dcat_site = qmm._dcat_site = True
        self.wrappers = quant, qmm
        try:
            torch_npu.npu_dynamic_quant, torch_npu.npu_quant_matmul = self.wrappers
            for name, module, scheme in candidates:
                original = scheme.apply
                def apply(layer, x, *args, _name=name, _module=module, _original=original, **kwargs):
                    require(self.active and layer is _module and getattr(self.local, 'context', None) is None,
                            'QUANT_ROWS_APPLY_OWNERSHIP_FAILED')
                    x = self.prepare_input(_name, layer, x)
                    c = dict(name=_name, module=layer, x=x, quant=None, qmm=0, stream=torch.npu.current_stream())
                    self.local.context = c
                    try:
                        result = _original(layer, x, *args, **kwargs)
                        require(c['qmm'] == 1, 'QUANT_ROWS_NO_REAL_QMM')
                        return result
                    finally:
                        self.local.context = None
                scheme.apply = apply
                self.patches.append((scheme, apply))
            self.hooks.extend([self.model.register_forward_pre_hook(enter), self.model.register_forward_hook(leave)])
        except BaseException:
            self.close()
            raise
        return self.sites

    def qmm(self, c, q, w, ws, kwargs):
        ps = kwargs.get('pertoken_scale')
        require(c['quant'] is not None and c['quant'][0] is q and c['quant'][1] is ps,
                'QUANT_ROWS_QMM_QUANT_IDENTITY_FAILED')
        require(torch.npu.current_stream() == c['stream'], 'QUANT_ROWS_STREAM_CHANGED')
        require(set(kwargs) <= {'pertoken_scale', 'bias', 'output_dtype'} and kwargs.get('bias') is None,
                'QUANT_ROWS_QMM_SCHEMA_OR_BIAS_UNSUPPORTED')
        require(q.ndim == 2 and w.ndim == 2 and q.shape[0] == self.actual_rows()
                and ps.shape == (q.shape[0],) and w.shape[0] == q.shape[1]
                and ws.numel() == w.shape[1], 'QUANT_ROWS_LAYOUT_OR_PADDING_UNPROVEN')
        with _disable_current_modes():
            operands(q, w, ps, ws)
        name = c['name']
        calls = self.forward_calls[-1]; calls[name] = calls.get(name, 0) + 1
        if q.shape[0] == self.options.token_count:
            self.occurrences[name] = self.occurrences.get(name, 0) + 1
        eligible, reason = self.options.matches(name, q.shape[0], self.occurrences.get(name, 0))
        if name not in self.targets:
            eligible, reason = False, 'LAYER_NOT_SELECTED'
        from vllm.model_executor.layers.linear import RowParallelLinear
        if isinstance(c['module'], RowParallelLinear) and getattr(c['module'], 'tp_size', None) != 1:
            eligible, reason = False, 'ROW_COLLECTIVE_DEVICE_COMPLETION_UNPROVEN'
        if getattr(c['module'], 'gather_output', False):
            eligible, reason = False, 'COLUMN_GATHER_DEVICE_COMPLETION_UNPROVEN'
        event = dict(site=name, path=name, ordinal=len(self.events) + 1, forward=len(self.forward_calls),
            request_ids=list(self.runner.input_batch.req_ids), eligible=eligible, reason=reason,
            applied=False, changed=0, consumed=False, restored=False, failed=False,
            shape=[q.shape[0], w.shape[1]], qmm_boundary='BEFORE_MODULE_REDUCE')
        self.events.append(event)
        with _disable_current_modes():
            previous = self.previous.get(q.shape[0])
            donor = self.weight_donors.get(w.shape[1])
            needs_previous = (self.options.mechanism == '31.scale_transfer_break' and self.options.mode == 'pertoken_stale'
                or self.options.mechanism == '31.dequant_requant_path' and self.options.requant_scale_source == 'stale_previous_call')
            needs_weight = self.options.mechanism == '31.scale_transfer_break' and self.options.mode == 'weight_scale_mismatch'
            if eligible and (needs_previous and previous is None or needs_weight and (donor is None or donor[0] == name)):
                eligible = False
                event.update(eligible=False, reason='NO_COMPATIBLE_SAME_FORWARD_DONOR')
            out = self.real_qmm(q, w, ws, **kwargs)
            require(out.is_contiguous() and out.shape == (q.shape[0], w.shape[1])
                    and out.dtype == kwargs.get('output_dtype') and self.npu.get_npu_format(out) == 2,
                    'QUANT_ROWS_OUTPUT_LAYOUT_CHANGED')
            if eligible and self.fault:
                try:
                    out = self.inject(c, event, q, w, ps, ws, kwargs, out, previous, donor)
                except BaseException:
                    event['failed'] = True
                    raise
            self.previous[q.shape[0]] = ps.detach().clone()
            self.weight_donors[w.shape[1]] = (name, ws.detach().clone())
        if eligible:
            # Injection registered a lease (or a no-write watch for substituted
            # arguments). Baseline watches still require an actual downstream read.
            if not self.fault:
                self.mode.watch(out, event, inject=False)
        return out

    def inject(self, c, event, q, w, ps, ws, kwargs, out, previous, donor):
        before = out.detach().clone()
        hashes = {k: fingerprint(t) for k, t in dict(q=q, w=w, ps=ps, ws=ws).items()}
        event['q_sha256'] = hashes['q']
        mechanism = self.options.mechanism
        if mechanism == '31.scale_transfer_break':
            new_ps, new_ws = replace_scales(ps, ws, mode=self.options.mode, previous=previous,
                                          other_weight=donor[1] if donor else None)
            tokens = [self.region_leases.acquire(t) for t in (ps, ws)]
            value = self.real_qmm(q, w, new_ws, **dict(kwargs, pertoken_scale=new_ps))
            # Existing event completion proves the real QMM has finished reading.
            for token in tokens:
                self.region_leases.consumed(token)
                self.region_leases.release_unmodified(token)
            scale_sha = hashlib.sha256((hashes['ps'] + hashes['ws']).encode()).hexdigest()
            event.update(before_sha256=scale_sha, restored_sha256=scale_sha,
                restored=True, restore_kind='ARGUMENT_SUBSTITUTION_ORIGINAL_BYTES_UNMODIFIED', applied=True)
            result = value
            self.mode.watch(result, event, inject=False)
        else:
            fmt = self.npu.get_npu_format(w)
            require(fmt in (2, 29), 'QUANT_ROWS_WEIGHT_FORMAT_UNSUPPORTED')
            nd = self.npu.npu_format_cast(w, 2) if fmt == 29 else w
            full = reference(q, nd, ps, ws)
            # Compare all real QMM outputs before substituting a torch result.
            tolerance = torch.maximum(full.abs(), before.float().abs()) * torch.finfo(out.dtype).eps + 1e-5
            require(torch.isfinite(full).all().item() and ((full - before.float()).abs() <= tolerance).all().item(),
                    'QUANT_ROWS_FULL_REFERENCE_CONTROL_FAILED')
            if mechanism == '31.dequant_requant_path':
                value, info = dequant_requant(q, nd, ps, ws, previous=previous,
                    scale_source=self.options.requant_scale_source, strength=self.options.strength, output_dtype=out.dtype)
                event.update(info)
            else:
                value = splitk_cast(q, nd, ps, ws, splits=self.options.splits, partial_dtype=self.options.partial_dtype,
                                    order=self.options.order, output_dtype=out.dtype)
                event['relative_max_error'] = relative_max_error(value, before)
            del nd
            self.mode.watch(out, event, replacement=lambda region: value)
            result = out
        require(torch.npu.current_stream() == c['stream'], 'QUANT_ROWS_STREAM_CHANGED')
        after_hashes = {k: fingerprint(t) for k, t in dict(q=q, w=w, ps=ps, ws=ws).items()}
        require(hashes == after_hashes, 'QUANT_ROWS_ORIGINAL_PARAMETER_MUTATED')
        event['parameter_sha256_before'] = hashes; event['parameter_sha256_after'] = after_hashes
        event['original_execution_verified'] = True
        event['return_readback_exact'] = exact(result, value)
        event['changed_elements'] = int((before != result).sum().item())
        event['changed'] = int(not exact(before, result))
        event['mse'] = float((before.float() - result.float()).square().mean().item())
        event['effect'] = dict(comparison='SAME_ACTUAL_RETURN_BEFORE_AFTER',
            semantic_position={k: event[k] for k in ('path', 'ordinal', 'forward')},
            values=numeric_change(before.cpu(), result.detach().cpu()))
        return result

    def close(self):
        require(not self.pending and self.region_leases.count() == 0, 'QUANT_ROWS_RECOVERY_REQUIRED')
        if self.active:
            self.mode.__exit__(None, None, None); self.active = False
        for h in self.hooks:
            h.remove()
        self.hooks.clear()
        for scheme, wrapped in reversed(self.patches):
            require(vars(scheme).get('apply') is wrapped, 'QUANT_ROWS_SCHEME_OWNER_CHANGED')
            delattr(scheme, 'apply')
        self.patches.clear()
        if hasattr(self, 'wrappers'):
            require(self.npu.npu_dynamic_quant is self.wrappers[0] and self.npu.npu_quant_matmul is self.wrappers[1],
                    'QUANT_ROWS_OPERATOR_OWNER_CHANGED')
            self.npu.npu_dynamic_quant, self.npu.npu_quant_matmul = self.real_quant, self.real_qmm
            del self.wrappers
        self.previous.clear(); self.weight_donors.clear()
