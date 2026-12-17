"""Read-only projection survey for a dedicated, unarmed measurement process.

Retain operand metadata and summaries of isolated synthetic comparisons. Dispatch observations do not identify the
native accumulator or the compiler pass. Never retry a model call.
"""
import json
import threading

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from .quant import same
from .quant_squeeze_v2 import require, SqueezeV2
from .service_matmul_trace import ProjectionTrace
from .service_vocabulary_read import sample_rows
from .service_vocabulary_site import SITE


def v41_linear_op(layer):
    """Bind the reviewed frontend only. Do not infer the native provider."""
    import sys
    from .service_qsa_input import _digest
    module = sys.modules.get('vllm_ascend.ops.linear')
    method = layer.quant_method
    if (module is None or type(method) is not getattr(module,'AscendUnquantizedLinearMethod',None)
            or getattr(method.apply,'__func__',None) is not type(method).apply
            or _digest(module) != '28a0e5ec9ac35a82fa3d9a95e0e45fc6f7e0bbaf32e968d5cc5a007a7beb5b44'):
        return None
    packet = getattr(torch.ops.vllm, 'unquantized_gemm', None)
    return getattr(packet,'default',None)


class Boundary(TorchDispatchMode):
    """Report observed copies and collectives. Never infer missing edges."""
    def __init__(self):
        self.edges = []
        self.truncated = False
        self.measuring = False
        self.local = self.projected = None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if self.measuring:
            return result
        name = str(func)
        if any(key in name for key in ('reduce', 'all_to_all', 'copy_', 'all_gather')):
            if len(self.edges) >= 16:
                self.truncated = True
            else:
                self.edges.append(dict(op=name, local_inputs=[
                    i for i, value in enumerate(args) if same(value, self.local)],
                    projected_destination=bool(args and same(args[0], self.projected))))
        return result


class ProjectionSurvey:
    """One observer per dedicated Worker. Bind only instance methods."""
    _bind = SqueezeV2._bind
    detach = SqueezeV2.detach

    def __init__(self, runner, identity, root, storage_format, *, q4):
        self.pins = []
        self.pending = self.thread = self.frame = None
        self.calls = self.dropped = 0
        self.failed = None
        self.fmt = storage_format
        self.identity = identity
        self.linear_op = None
        self.controls_seen = set()
        self.measure_start = root / 'survey-before.json'
        self.file = root / ('projection-%d.jsonl' % identity['rank'])
        self.file.touch(mode=0o600, exist_ok=False)
        try:
            if q4:
                self.site = SITE
                self.module = runner.model.get_submodule(SITE)
                p = runner.model.get_submodule('language_model.logits_processor')
                self._bind(runner, 'sample', self.sample)
                self._bind(p, '_get_logits_normal', self.normal)
                self._bind(p, '_gather_logits', self.gather)
            else:
                from .service_v41_text import first_decoder
                path, layer = first_decoder(runner)
                self.site = path + '.self_attn.wo_b'
                attention = layer.self_attn
                impl = attention.dsa_attn.dsa_attn.impl
                self.module = attention.wo_b
                self.grouped = attention.wo_a
                self.linear_op = v41_linear_op(self.module)
                require(impl.wo_a is self.grouped and impl.wo_b is self.module, 'RANGE_PROJECTOR')
                self._bind(attention.v41_impl, '_project_output', self.project)
                self._bind(impl, '_wo_a_bmm', self.bmm)
                self._bind(layer, 'hc_post', self.post)
            self._bind(self.module.quant_method, 'apply', self.apply)
        except Exception:
            self.detach()
            raise

    def status(self):
        return dict(calls=self.calls, dropped=self.dropped, failed=self.failed,
                    pending=self.pending is not None or self.frame is not None,
                    site=self.site, read_only=True)

    def begin(self):
        require(self.pending is None and self.thread is None, 'RANGE_OVERLAP')
        self.thread = threading.get_ident()
        self.pending = dict(call=self.calls, site=self.site, rank=self.identity['rank'],
                            boot=self.identity['boot'], tp=self.identity['tp'],
                            applications=[], gathers=[], qualified=False)
        self.boundary = Boundary()

    def finish(self):
        try:
            self.pending.update(edges=self.boundary.edges, truncated=self.boundary.truncated)
            if self.calls < 128:
                with self.file.open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(self.pending, allow_nan=False)+'\n')
            else:
                self.dropped += 1
            self.calls += 1
        except Exception as exc:
            self.failed = self.failed or type(exc).__name__
        finally:
            self.thread = self.pending = self.boundary = None

    def live(self):
        return self.pending is not None and self.thread == threading.get_ident()

    def sample(self, base, hidden_states, input_batch, *args, **kwargs):
        require(self.frame is None, 'RANGE_SAMPLE_OVERLAP')
        self.frame = input_batch
        try:
            return base(hidden_states, input_batch, *args, **kwargs)
        finally:
            self.frame = None

    def normal(self, base, hidden_states, lm_head, embedding_bias=None):
        if self.frame is None or lm_head is not self.module:
            return base(hidden_states, lm_head, embedding_bias)
        self.begin()
        try:
            ids, valid = sample_rows(self.frame)
            self.pending.update(rows=len(ids), valid=list(valid), bias=embedding_bias is not None)
            with self.boundary:
                return base(hidden_states, lm_head, embedding_bias)
        finally:
            self.finish()

    def apply(self, base, layer, x, bias=None):
        if not self.live() or layer is not self.module:
            return base(layer, x, bias=bias)
        with ProjectionTrace(x, layer.weight, storage_format=self.fmt) as watch:
            local = base(layer, x, bias=bias)
        self.boundary.local = local
        facts = watch.review(local, linear_op=self.linear_op)
        facts.update(method=type(layer.quant_method).__qualname__, bias=bias is not None)
        self.pending['applications'].append(facts)
        # The controller writes this marker only after the business warmup,
        # cancellation and idle audit. Never substitute a probe for the result.
        if len(x)==1 and self.measure_start.is_file() and not self.controls_seen:
            self.controls_seen.add(self.pending['call'])
            if 'valid' in self.pending:
                live=self.pending['rows']==1 and self.pending['valid']==[0] and not self.pending['bias']
            else:
                live=(self.pending['actual']==self.pending['hidden_rows']==self.pending['attention_rows']==1
                      and self.pending['reduce_results'] is True)
            if not live or not facts.get('layout') or facts['bias']:
                facts['control_skip']='INCOMPLETE_ROW_OR_LAYOUT'
            else:
                try:
                    self.boundary.measuring = True
                    from .service_matmul_measure import local_controls
                    facts['comparison']=local_controls(x,layer.weight,local,facts,
                        linear_op=self.linear_op,storage_format=self.fmt,live_rows=(0,),
                        free_bytes=torch.npu.mem_get_info()[0])
                except Exception as exc:
                    # Preserve the original result for the pending TP collective.
                    # A failed comparison is never retried in this process.
                    facts['control_error']=type(exc).__name__+':'+str(exc)[:140]
                    self.failed='RANGE_CONTROL'
                finally:
                    self.boundary.measuring = False
        return local

    def gather(self, base, logits):
        if self.live():
            self.pending['gathers'].append(same(self.boundary.local, logits))
        return base(logits)

    def bmm(self, base, o_proj_input):
        if not self.live():
            return base(o_proj_input)
        with ProjectionTrace(o_proj_input, self.grouped.weight, storage_format=self.fmt,
                             grouped=True) as trace:
            output = base(o_proj_input)
        # No Python option witness at this boundary. Report actual dispatch,
        # without assuming the archived options or marking the layout proven.
        self.pending.setdefault('grouped', []).append(trace.review(output))
        return output

    def project(self, base, attn, output, hidden_states, metadata, *, projected):
        self.begin()
        try:
            n = int(metadata.swa.num_actual_tokens)
            self.pending.update(actual=n, attention_rows=len(output), hidden_rows=len(hidden_states),
                                reduce_results=self.module.reduce_results)
            self.boundary.projected = projected
            with self.boundary:
                result = base(attn, output, hidden_states, metadata, projected=projected)
            self.pending['projected_return'] = same(result, projected)
            return result
        except BaseException:
            self.failed = 'RANGE_PROJECT'
            self.finish()
            raise

    def post(self, base, x, residual, post, comb):
        if not self.live():
            return base(x, residual, post, comb)
        try:
            self.pending['post_input'] = same(x, self.boundary.projected)
            return base(x, residual, post, comb)
        finally:
            self.finish()
