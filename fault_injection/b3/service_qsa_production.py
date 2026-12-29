"""Qwen4 QSA adapter for dynamic INT8 producer events on the V2 runner.

The caller must attest the loaded implementation, unsharded token schedule,
private lifetime and group before installation. This adapter grants nothing.
"""
import threading
from functools import partial

import torch

from .quant import same
from .quant_squeeze_join import local_spans
from .quant_squeeze_v2 import SqueezeV2
from .service_projection_events import require
from .service_qsa_input import _stream


class QsaProduction(SqueezeV2):
    """Watch operator calls only while a selected quantization scheme is running."""
    def __init__(self, dispatch, ops):
        self.dispatch=dispatch
        self.scope=None
        self._axes={}
        require(dispatch.cache.profile=='q4' and all(
            role in ('qkv','qsa_index') for _,owners in dispatch.scope.physical
            for role,_,_ in owners), 'QSA_DOMAIN')
        self._init_schedule(dispatch.runner,None,ops,dispatch.spec,dispatch.measure)

    def attach(self):
        require(not self.pins and self.steps==0 and not self.dispatch.failure,'ATTACHED')
        by_scheme={}
        for path,module in self.dispatch.modules.items():
            scheme=module.quant_method.quant_method
            require(scheme.act_quant_type==torch.int8,'SCHEME')
            by_scheme.setdefault(id(scheme),scheme)
        try:
            super().attach()
            for scheme in by_scheme.values():
                self._bind(scheme,'prepare_input_for_overlap',partial(self.project,True))
                self._bind(scheme,'apply',partial(self.project,False))
        except Exception:
            self.detach()
            raise

    def execute(self,base,scheduler_output,*args,**kwargs):
        require(self.thread is self.frame is self.scope is None,'OVERLAP')
        self.thread=threading.get_ident()
        try:
            require(all(getattr(o,key) is hook for o,key,hook,_,_ in self.pins),'METHOD_CHANGED')
            self.dispatch.begin(self.pins)
            result=base(scheduler_output,*args,**kwargs)
            self.dispatch.end()
            return result
        except Exception as error:
            self.dispatch.abort(error)
            raise
        finally:
            self.thread=self.frame=self.scope=None
            self._axes.clear()

    def _spans(self, rows):
        # prepare_inputs owns one CPU snapshot per execute_model. Recheck
        # each distinct physical extent, e.g. QKV padding vs. index prefix.
        if rows not in self._axes:
            spans=local_spans(*self.frame,rows)
            require(spans[0].start==0 and all(a.stop==b.start for a,b in zip(spans,spans[1:])),
                    'QSA_GAPPED_ROWS')
            self._axes[rows]=(self.frame,spans)
        frame,spans=self._axes[rows]
        require(frame is self.frame,'QSA_AXIS_CHANGED')
        return spans

    def project(self,prepared,base,*args,**kwargs):
        module=args[0] if args else kwargs.get('layer')
        if self.thread!=threading.get_ident() or id(module) not in self.dispatch.paths:
            return base(*args,**kwargs)
        source=args[1] if len(args)>=2 else kwargs.get('x')
        require(self.scope is None and self.frame is not None, 'CALL_CONTEXT')
        self.scope=(module,source,prepared)
        try:
            return base(*args,**kwargs)
        finally:
            self.scope=None

    def dq(self,base,x,*args,**kwargs):
        if self.thread!=threading.get_ident() or self.scope is None:
            return base(x,*args,**kwargs)
        obj,source,shared=self.scope
        require(same(source,x) and not args and kwargs=={'dst_type':torch.int8},'QUANT_ARGUMENTS')
        spans=self._spans(len(x))
        # The checked no-PCP QSA indexer slices a shared packet to the
        # actual-token prefix. Confirm that prefix again at the indexer QMM.
        prefix=spans[-1].stop if shared else None
        stream=_stream()
        raw=base(x,*args,**kwargs)
        require(_stream()==stream,'STREAM_CHANGED')
        return self.dispatch.produce(obj,x,raw,spans,stream,prepared=shared,prefix=prefix)

    def qmm(self,base,*args,**kwargs):
        if self.thread!=threading.get_ident():
            return base(*args,**kwargs)
        if self.scope is None:
            self.dispatch.step.outside(args[0] if args else kwargs.get('x1'),
                                       kwargs.get('pertoken_scale'))
            weight=args[1] if len(args)>1 else kwargs.get('x2')
            require(not any(same(weight,obj.weight) for obj in self.dispatch.modules.values()),
                    'QMM_OUTSIDE_CALL')
            return base(*args,**kwargs)
        obj,_,preparing=self.scope
        require(not preparing,'PREPARATION_CONSUMED')
        return self.dispatch.consume(obj,_stream(),base,*args,**kwargs)

    def report(self):
        out=self.dispatch.report()
        return dict(out,pins=len(self.pins),idle=not self.pins and self.scope is None
                    and self.thread is self.frame is self.dispatch.step is None)
