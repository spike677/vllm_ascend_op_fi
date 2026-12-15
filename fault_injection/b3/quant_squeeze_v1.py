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
    sources = tuple(config.index_source_layer_ids)
    require(sources and all(type(i) is int and 0 <= i < config.num_hidden_layers for i in sources)
            and tuple(sorted(set(sources))) == sources, 'D032_INDEX_SOURCES')
    layer = sources[0]
    require(layer in config.kv_source_layer_ids and len(config.compress_ratios) > layer
            and config.compress_ratios[layer] == 2, 'D032_INDEX_RATIO')
    require((config.q_lora_rank, config.index_n_heads, config.index_head_dim) == (1280, 32, 128),
            'D032_INDEX_GEOMETRY')
    suffix = f'layers.{layer}.self_attn.indexer.wq_b'
    found = [(name, obj) for name, obj in model.named_modules(remove_duplicate=False)
             if name == suffix or name.endswith('.' + suffix)]
    require(len(found) == 1, 'D032_INDEX_COUNT')
    name, obj = found[0]
    parent = model.get_submodule(name.rsplit('.', 1)[0])
    require(model.get_submodule(name) is obj and parent.wq_b is obj
            and type(parent).__name__ == 'DeepseekV41Indexer'
            and (parent.n_heads, parent.width) == (32, 128)
            and getattr(obj, 'bias', None) is None, 'D032_INDEX_OWNER')
    scheme = getattr(getattr(obj, 'quant_method', None), 'quant_method', None)
    require(type(scheme).__name__ == 'AscendW8A8DynamicLinearMethod'
            and scheme.act_quant_type == torch.int8
            and not getattr(obj, '_fused_preprocess_managed', False), 'D032_INDEX_SCHEME')
    w, s = obj.weight, obj.weight_scale
    require(w.shape == (1280, 4096) and w.dtype == torch.int8 and get_format(w) == 29
            and s.shape == (4096,) and s.dtype == torch.bfloat16 and w.device == s.device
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

    def attach(self):
        require(not self.pins and not self.steps, 'D032_ALREADY_ATTACHED')
        cfg = self.runner.vllm_config
        require(cfg.model_config.enforce_eager and not cfg.parallel_config.enable_dbo
                and cfg.parallel_config.pipeline_parallel_size == 1
                and cfg.parallel_config.data_parallel_size == 1 and cfg.speculative_config is None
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
            self.frame = None
            self.first_failure = self.first_failure or (
                str(exc)[:160] if str(exc).startswith('D032_') else type(exc).__name__)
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

    def _paired(self, base, args, kwargs):
        require(not self.first_failure and self.frame and self.pending
                and same(self.source, self.pending[0]), 'D032_V1_INDEX_INPUT')
        v1_projection_spans(self.frame, self.source.shape[0])
        return super()._paired(base, args, kwargs)
