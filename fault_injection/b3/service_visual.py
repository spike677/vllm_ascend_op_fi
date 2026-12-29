"""Service-level image binding scoped to the live image encoder call."""
import threading
from collections import Counter

import torch
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode

from .quant_squeeze_v2 import SqueezeV2, require, _hash
from .service_visual_rows import patch_spans
from .service_visual_read import PatchCall, PositionRead


class ProjectionRead(TorchFunctionMode):
    """Reach the installed function through the real layer, only in this context."""
    def __init__(self, call):
        super().__init__()
        self.call = call
        self.function = F.conv3d if call.convolution else F.linear

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is self.function:
            return self.call.project(func, *args, **(kwargs or {}))
        return func(*args, **(kwargs or {}))


class Visual(SqueezeV2):
    @staticmethod
    def operands(module):
        return dict(projection=type(module).__name__,shape=list(module.weight.shape),
                    dtype=str(module.weight.dtype),weight=_hash(module.weight),bias=_hash(module.bias))

    def __init__(self,runner,module,ops,spec,*,measure=False):
        self._init_schedule(runner,module,ops,spec,measure)
        self.root = runner.model
        self.q4 = self.model == 'q4'
        self.tower = self.root.visual if self.q4 else self.root.vision
        self.norm = None if self.q4 else self.tower.blocks[0].norm1
        self.weight,self.bias = module.weight,module.bias
        self.totals = Counter()
        require(self.bound(),'PATCH_TARGET')

    def bound(self):
        return (self.root is self.runner.model and
                self.tower is (self.root.visual if self.q4 else self.root.vision) and
                self.tower.patch_embed.proj is self.module and
                (self.q4 or self.tower.blocks[0].norm1 is self.norm) and
                self.weight is self.module.weight and self.bias is self.module.bias and
                all(getattr(o,k,None) is wrapper for o,k,wrapper,_,_ in self.pins))

    def attach(self):
        require(not self.pins and not self.steps and self.bound(),'PATCH_ATTACH')
        try:
            self._bind(self.root,'_process_image_input',self.images)
            self._bind(self.tower,'forward',self.encode)
            self._bind(self.module,'forward',self.project)
            if self.q4:
                self._bind(self.tower,'prepare_encoder_metadata',self.metadata)
            else:
                self._bind(self.norm,'forward',self.read)
        except Exception:
            self.detach()
            raise

    def images(self,base,*args,**kwargs):
        require(self.thread is None and self.pending is None,'PATCH_OVERLAP')
        self.thread = threading.get_ident()
        previous = self.steps
        try:
            require(self.bound(),'PATCH_BINDING')
            result = base(*args,**kwargs)
            if previous == self.steps:
                self.totals['bypassed_image_encoder'] += 1
            return result
        except Exception as exc:
            self.first_failure = self.first_failure or (str(exc)[:128] if str(exc).startswith('PATCH_')
                                                         else type(exc).__name__)
            self.stats.record('FAILED',error=self.first_failure)
            raise
        finally:
            self.thread = self.pending = None

    def active(self):
        return self.thread == threading.get_ident() and self.pending is not None

    def metadata(self,base,*args,**kwargs):
        values = base(*args,**kwargs)
        if self.active():
            self.pending.metadata(values)
        return values

    def project(self,base,*args,**kwargs):
        if not self.active():
            return base(*args,**kwargs)
        require(self.bound(),'PATCH_TARGET_CHANGED')
        with ProjectionRead(self.pending):
            return base(*args,**kwargs)

    def read(self,base,*args,**kwargs):
        if not self.active():
            return base(*args,**kwargs)
        return self.pending.read('blocks.0.norm1',base,*args,**kwargs)

    def encode(self,base,*args,**kwargs):
        # Exclude video, direct model warm-up, and any unrelated use of this tower.
        if self.thread != threading.get_ident():
            return base(*args,**kwargs)
        require(self.pending is None and self.bound(),'PATCH_NESTED_TOWER')
        x = args[0] if args else kwargs['x' if self.q4 else 'patches']
        if self.q4:
            grid = args[1] if len(args)>1 else kwargs['grid_thw']
        else:
            h = args[1] if len(args)>1 else kwargs['n_vit_h']
            w = args[2] if len(args)>2 else kwargs['n_vit_w']
            grid = [[h,w]]
        spans = patch_spans(grid,len(x),single_tile_call=not self.q4)
        group = str(min(len(spans),9)) + ('-multi' if len(spans)>1 else '-single')
        sample = self.measure and group not in self.examples
        self.steps += 1
        self.pending = call = PatchCall(self.module,spans,self.spec.mode,self.spec.gain,
                                        convolution=self.q4,measure=sample)
        try:
            if self.q4:
                if kwargs.get('encoder_metadata') is not None:
                    call.metadata(kwargs['encoder_metadata'])
                with PositionRead(call):
                    result = base(*args,**kwargs)
            else:
                result = base(*args,**kwargs)
            facts = call.finish()
            require(self.bound(),'PATCH_AFTER')
            self.batches[group] += 1
            self.totals.update({k:facts[k] for k in ('images','patches','pairs')})
            self.completed += len(spans)
            self.trace.update(repr([(s.start,s.stop) for s in spans]).encode())
            if sample:
                self.examples[group] = dict(step=self.steps,read=facts)
            self.stats.record('CHANGED' if facts['changed'] else
                              'NO_PREVIOUS_PATCH' if self.spec.mode=='image_previous' and not facts['pairs']
                              else 'SAME_VALUE')
            return result
        finally:
            self.pending = None

    def report(self):
        return dict(super().report(),role=self.spec.role.key,reader=self.spec.role.reader(self.model),
                    visual=dict(self.totals))


class Q4Visual(Visual):
    model = 'q4'


class V41Visual(Visual):
    model = 'v41'
