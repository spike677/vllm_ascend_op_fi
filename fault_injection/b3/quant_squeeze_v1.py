"""D032 candidate for the replicated V4.1 index projection in the eager V1 runner.

The caller must establish an isolated, unsharded token path and authorize the
whole group. This adapter has no RPC, product authority, or fallback target.
"""
import threading
import torch

from .quant import same
from .quant_squeeze_v1_rows import v1_projection_spans, v1_schedule
from .quant_squeeze_v2 import SqueezeV2, require


def index_projection(model, config, get_format):
    """Resolve from the deployed layer map, never by matching tensor widths alone."""
    from .service_profiles import V41 as profile
    from .bindings.config import settings
    if settings():
        from dataclasses import replace
        from .service_model_manifest import service
        plan = service().release.native_document['projection']
        g = plan['geometry']
        source = g['index_source_layer_ids'][0]
        require(source == config.index_source_layer_ids[0], 'D032_INDEX_SOURCE')
        profile = replace(profile, hidden=g['q_lora_rank'], ratio=g['compress_ratios'][source],
                          heads=g['index_n_heads'], head_dim=g['index_head_dim'])
    layer = profile.index_source(config)
    heads, width = profile.heads, profile.head_dim
    require((config.q_lora_rank, config.index_n_heads, config.index_head_dim) ==
            (profile.hidden, heads, width), 'D032_INDEX_GEOMETRY')
    suffix = profile.path.format(layer=layer)
    found = [(name, obj) for name, obj in model.named_modules(remove_duplicate=False)
             if name == suffix or name.endswith('.' + suffix)]
    require(len(found) == 1, 'D032_INDEX_COUNT')
    name, obj = found[0]
    parent = model.get_submodule(name.rsplit('.', 1)[0])
    require(model.get_submodule(name) is obj and parent.wq_b is obj
            and type(parent).__name__ == profile.parent
            and (parent.n_heads, parent.width) == (heads, width)
            and getattr(obj, 'bias', None) is None, 'D032_INDEX_OWNER')
    scheme = getattr(getattr(obj, 'quant_method', None), 'quant_method', None)
    require(type(scheme).__name__ == profile.method
            and scheme.act_quant_type == torch.int8
            and not getattr(obj, '_fused_preprocess_managed', False), 'D032_INDEX_SCHEME')
    w, s = obj.weight, obj.weight_scale
    require(w.shape == (profile.hidden, heads * width) and w.dtype == torch.int8 and get_format(w) == profile.storage_format
            and s.shape == (heads * width,) and s.dtype == torch.bfloat16 and w.device == s.device
            and torch.isfinite(s).all().item(), 'D032_INDEX_LAYOUT')
    for tensor in (w, s):
        require(not tensor.requires_grad and tensor.is_contiguous() and tensor.storage_offset() == 0
                and tensor.untyped_storage().nbytes() == tensor.numel()*tensor.element_size(),
                'D032_INDEX_VIEW')
        aliases = [p for _, p in model.named_parameters(remove_duplicate=False)
                   if p.device == tensor.device and
                   p.untyped_storage().data_ptr() == tensor.untyped_storage().data_ptr()]
        require(len(aliases) == 1 and aliases[0] is tensor, 'D032_INDEX_ALIAS')
    return name, obj


class SqueezeV1(SqueezeV2):
    """Use the V2 adapter's operand check, statistics and exact unbind on a V1 step."""

    def _bind(self, obj, name, call):
        # A joint-cache reader is independent of the runner's row API. Capture
        # the prepared MRv2 frame only after its native schedule has succeeded.
        from .service_admission import runner_api
        if obj is self.runner and name == '_prepare_inputs' and runner_api(obj) == 'v2':
            require(getattr(obj, 'batch_sharder', None) is None, 'D032_SHARDED_ROWS')
            name, call = 'prepare_inputs', self.prepare_v2
        return super()._bind(obj, name, call)

    def prepare_v2(self, base, scheduler_output, *args, **kwargs):
        batch = SqueezeV2.prepare(self, base, scheduler_output, *args, **kwargs)
        if self.frame is not None and self.thread == threading.get_ident():
            try:
                self.frame[0]['positions'] = batch.positions
            except Exception as exc:
                from .bindings.guards import reject
                self.frame = None
                reject(self,exc,'prepare_positions')
        return batch

    def attach(self):
        require(not self.pins and not self.steps, 'D032_ALREADY_ATTACHED')
        cfg = self.runner.vllm_config
        require(cfg.model_config.enforce_eager and not cfg.parallel_config.enable_dbo
                and cfg.parallel_config.pipeline_parallel_size == 1
                and cfg.parallel_config.data_parallel_size >= 1 and cfg.speculative_config is None
                and cfg.lora_config is None and cfg.kv_transfer_config is None,
                'D032_V1_UNREVIEWED_PATH')
        self.source = None
        try:
            self._bind(self.runner, 'execute_model', self.execute)
            self._bind(self.runner, '_prepare_inputs', self.prepare)
            self._bind(self.module, 'forward', self.project)
            self._bind(self.ops, 'npu_dynamic_quant', self.dq)
            self._bind(self.ops, 'npu_quant_matmul', self.qmm)
        except Exception:
            self.detach()
            raise

    def prepare(self, base, scheduler_output, num_scheduled_tokens, *args, **kwargs):
        result = base(scheduler_output, num_scheduled_tokens, *args, **kwargs)
        if self.thread != threading.get_ident():
            return result
        self.steps += 1
        try:
            require(self.frame is None, 'D032_DUPLICATE_FRAME')
            self.frame = v1_schedule(self.runner, scheduler_output, num_scheduled_tokens, result)
        except Exception as exc:
            # Preparation already ran. Preserve the actual batch and fail closed
            # at the selected matmul, where an untouched call remains possible.
            from .bindings.guards import reject
            self.frame = self.pending = None
            reject(self,exc,'_prepare_inputs')
        return result

    def project(self, base, *args, **kwargs):
        if self.thread != threading.get_ident():
            return base(*args, **kwargs)
        self.source = args[0] if args else kwargs.get('x')
        self.pending = None
        try:
            return base(*args, **kwargs)
        finally:
            self.source = self.pending = None

    def scale_read(self, kwargs, spans):
        if self.spec.mode != 'previous_scale':
            return None
        # The index DQ has one QMM consumer. V1 exposes the actual positions
        # for this unsharded step, but no persistent request-slot lifetime.
        # Never borrow across steps, requests, padding or position gaps.
        from .service_scale_history import predecessor
        n = spans[-1].stop
        positions = (self.frame[0]['positions'][:n] if getattr(self,'frame',None) and 'positions' in self.frame[0]
                     else self.runner._get_positions(n))
        require(isinstance(positions,torch.Tensor) and positions.shape == (n,),
                'D032_INDEX_POSITIONS')
        return predecessor(kwargs['pertoken_scale'], positions, spans, {})

    def _paired(self, base, args, kwargs):
        require(not self.first_failure and self.frame and self.pending
                and same(self.source, self.pending[0]), 'D032_V1_INDEX_INPUT')
        v1_projection_spans(self.frame, self.source.shape[0])
        return super()._paired(base, args, kwargs)


class IndexV2(SqueezeV1):
    """MRv2 schedule with the same index source and one private QMM consumer."""

    def _paired(self, base, args, kwargs):
        # V2 may pad the tensor to match another engine. request_rows plus
        # local_spans proves only the scheduled prefix; never route the suffix.
        require(self.frame and self.pending and same(self.source, self.pending[0]),
                'D032_V2_INDEX_INPUT')
        return SqueezeV2._paired(self, base, args, kwargs)
