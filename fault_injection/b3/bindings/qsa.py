"""Physical QSA projection boundaries for a single native TP session."""
from ..service_catalogue import COMPUTE_MODES
import threading
import torch

from ..quant import same
from ..quant_squeeze_v2 import SqueezeV2, require
from ..quant_squeeze_join import local_spans, invoke_qmm
from ..service_scale_history import History
from .. import service_qsa_input as qsa


def geometry(owner, module, text, world):
    n, kv, dim = text.num_attention_heads, text.num_key_value_heads, text.head_dim
    require(n % world == 0 and (kv % world == 0 or world % kv == 0), 'QSA_SHARD')
    cols = [2 * (n // world) * dim, max(1, kv // world) * dim, max(1, kv // world) * dim]
    index = (text.indexer_n_heads + text.indexer_kv_heads) * text.indexer_head_dim
    require(owner.fuse_indexer_projection is True and owner.qkv_proj is module
            and getattr(owner.indexer, 'index_qk_proj', None) is None
            and list(module.output_partition_sizes) == cols + [index]
            and owner.main_qkv_size == sum(cols) and owner.index_qk_size == index
            and module.tp_size == world and module.num_kv_head_replicas == max(1, world // kv)
            and list(module.weight.shape) == [text.hidden_size, sum(cols) + index]
            and module.weight_scale.shape == (sum(cols) + index,), 'QSA_FUSED_LAYOUT')
    return tuple(cols + [index])


def replace_columns(original, private, widths, *, index):
    """Preserve the sibling's exact output before the joint split."""
    require(len(widths) == 2 and min(widths) > 0 and original.ndim == 2 and
            original.shape == private.shape and original.shape[1] == sum(widths)
            and original.dtype == private.dtype and private.device == original.device
            and type(index) is bool, 'QSA_FUSED_LAYOUT')
    region = slice(widths[0], None) if index else slice(None, widths[0])
    result = original.clone()
    result[:, region].copy_(private[:, region])
    return result


def joint(runner, site, target, identity):
    owner = runner.model.get_submodule(site.rsplit('.', 1)[0])
    widths = (owner.main_qkv_size, owner.index_qk_size)
    reader = qsa.fused_at(runner, target, site.rsplit('.', 1)[0], qsa.review_sources({}),
                          widths, identity['tp'], identity['rank'])
    require(reader is not None, 'QSA_FUSED_INDEX_SLICE')
    return reader


class JointProjection(SqueezeV2):
    """Widened W8 producer and its first real consumer, one transaction."""
    def attach(self):
        require(self.spec.mode != 'previous_scale', 'QSA_FUSED_INDEX_SLICE')
        self.expected = None
        self.reads = 0
        self.reader.current()
        super().attach()
        try:
            self._bind(self.reader.owner, '_project_qkv_indexer_gate', self.consume)
        except BaseException:
            self.detach()
            raise

    def _paired(self, base, args, kwargs):
        self.reader.current()
        require(self.expected is None, 'QSA_JOINT_REENTRY')
        # Producer-level requantization feeds both readers. A main-only
        # perturbation must keep the original replicated index output.
        if self.spec.mode in COMPUTE_MODES:
            self.main_columns=self.reader.owner.main_qkv_size
            out=super()._paired(base,args,kwargs)
        elif self.spec.mode in ('saturation', 'requant', 'weight', 'weight_scale'):
            out = super()._paired(base, args, kwargs)
        else:
            original = base(*args, **kwargs)
            private = super()._paired(base, args, kwargs)
            owner = self.reader.owner
            out = replace_columns(original, private, (owner.main_qkv_size, owner.index_qk_size), index=False)
        self.expected = out
        return out

    def consume(self, base, projection, *args, **kwargs):
        if self.thread == threading.get_ident() and self.frame is not None:
            try:
                self.reader.current()
                require(self.expected is not None and same(self.expected, projection), 'QSA_JOINT_CONSUMER')
            except Exception as exc:
                from .guards import reject
                reject(self,exc,'qsa_consume')
                self.expected = None
                return base(projection,*args,**kwargs)
            self.expected = None
            result = base(projection, *args, **kwargs)
            self.reads += 1
            return result
        return base(projection, *args, **kwargs)

    def execute(self, base, *args, **kwargs):
        try:
            result = super().execute(base, *args, **kwargs)
            if self.expected is not None:
                from .guards import reject
                reject(self,ValueError('QSA_JOINT_UNCONSUMED'),'qsa_execute')
            return result
        finally:
            self.expected = None

    def report(self):
        return dict(super().report(), joint_reads=self.reads)


class PreviousScale(SqueezeV2):
    """Borrow a prior scale at the main reader without modifying its producer."""
    def attach(self):
        self.history = History([('qkv', 'index')], self.runner.vllm_config.scheduler_config.max_num_seqs)
        super().attach()

    def execute(self, base, scheduler_output, *args, **kwargs):
        self.history.retire(scheduler_output)
        try:
            return super().execute(base, scheduler_output, *args, **kwargs)
        finally:
            self.batch = None
            if self.history.positions is not None:
                self.history.clear()

    def prepare(self, *args, **kwargs):
        self.batch = super().prepare(*args, **kwargs)
        return self.batch

    def _paired(self, base, args, kwargs):
        require(self.frame and self.pending, 'D032_CURRENT_BATCH_PAIR_MISSING')
        source, produced = self.pending
        self.pending = None
        rows, planned = self.frame
        spans = local_spans(rows, planned, source.shape[0])
        stream = qsa._stream()
        self.history.prepare(self.batch, rows, spans, stream)
        read = self.history.plan('qkv', kwargs['pertoken_scale'], spans, stream)
        result = invoke_qmm(base, args, kwargs, module=self.module, source=source, produced=produced,
                            spans=spans, spec=self.spec, stats=self.stats, scale_read=read)
        self.history.commit()
        self.completed += len(spans)
        return result

    def detach(self):
        self.history.clear()
        super().detach()

    def report(self):
        return dict(super().report(), history=self.history.report())
