"""Trace the Ascend random sampler's real draws and division, then the row selection."""
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from .quant import same
from .quant_squeeze_v2 import _hash, require
from .service_sampling_ops import check_choices, scale_exponentials


class DivisionRead(TorchDispatchMode):
    """Scoped to a single random_sample call. Never draw or restore a generator."""
    def __init__(self, probs, generators, selected, gain, *, measure=False):
        super().__init__()
        from .bindings.operators import resolve_operator
        self.draw_op = resolve_operator(torch.ops.aten.exponential_, 'aten::exponential_')
        self.argmax_op = resolve_operator(torch.ops.aten.argmax, 'aten::argmax')
        self.probs = probs
        self.generators = dict(generators)
        self.selected = selected
        self.gain = gain
        self.measure = measure
        self.draws = []
        self.facts = self.result = self.chosen = None
        self.error = None

    def prepare(self, noise):
        n = len(self.probs)
        require(self.result is None and self.probs.ndim == 2 and self.probs.dtype == torch.float32
                and self.probs.shape == noise.shape and noise.is_contiguous()
                and noise.device == self.probs.device, 'SAMPLE_DIVISION')
        full = len(self.generators) != n
        require(all(type(i) is int and 0<=i<n for i in self.generators)
                and len(self.draws)==len(self.generators)+int(full),'SAMPLE_DRAW_COUNT')
        if full:
            x, g = self.draws[0]
            require(g is None and same(x,noise),'SAMPLE_GLOBAL_DRAW')
        for (i,g), (view,gen) in zip(self.generators.items(),self.draws[int(full):]):
            # Dispatch can wrap the same GeneratorImpl in a different Python object.
            handle = getattr(g,'_cdata',None)
            bound = isinstance(g,torch.Generator) and (gen is g or (
                isinstance(gen,torch.Generator) and type(handle) is int and handle != 0
                and getattr(gen,'_cdata',None)==handle))
            require(bound and same(view, noise[i]), 'SAMPLE_ROW_REDRAW')
        operand = scale_exponentials(noise, self.selected, self.gain)
        rows = list(self.selected)
        changed = int((noise != operand).sum().item())
        require(changed == len(rows)*(noise.shape[1]//2), 'SAMPLE_NOISE_DELTA')
        self.facts = dict(rows=n, valid=list(rows), columns=noise.shape[1], changed=changed,
                          full_draw=full, overrides=list(self.generators))
        if self.measure:
            cpu = noise.detach().cpu()
            ref = cpu.clone()
            ref[rows,1::2] *= self.gain
            require(torch.equal(ref.view(torch.int32), operand.detach().cpu().view(torch.int32)),
                    'SAMPLE_DIVISOR_REFERENCE')
            self.facts.update(before=_hash(noise), divisor=_hash(operand),
                              probabilities=_hash(self.probs), reference=_hash(ref))
        return operand

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        if func is self.draw_op:
            x = func(*args,**kw)
            self.draws.append((x, kw.get('generator')))
            return x
        if func is torch.ops.aten.div_.Tensor and same(args[0],self.probs):
            try:
                require(len(args)==2 and not kw,'SAMPLE_DIVISION_PROTOCOL')
                operand = self.prepare(args[1])
            except Exception as exc:
                self.error = exc
                return func(*args,**kw)
            # The real division is executed exactly once, in its original stream.
            self.result = func(args[0],operand)
            if self.measure:
                self.facts.update(after=_hash(args[1]), quotient=_hash(self.result))
            return self.result
        if func is self.argmax_op and same(args[0],self.result):
            self.chosen = func(*args,**kw)
            return self.chosen
        return func(*args,**kw)

    def review(self, tokens):
        if self.error is not None:
            raise self.error
        require(self.result is not None and self.chosen is not None and same(self.chosen,tokens)
                and same(self.result,self.probs) and tokens.shape==(len(self.probs),),
                'SAMPLE_ARGMAX_RECEIVER')
        if self.measure:
            require(self.facts['before']==self.facts['after']
                    and self.facts['reference']==self.facts['divisor'], 'SAMPLE_NOISE_RESTORED')
        return self.facts


class SelectionRead(TorchDispatchMode):
    """Resolve mixed sampling by observing the real torch.where output."""
    def __init__(self, selected):
        super().__init__()
        self.selected = selected
        self.random = self.mask = self.chosen = None
        self.calls = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args,**(kwargs or {}))
        if (self.random is not None and func._schema.name=='aten::where' and len(args)==3
                and same(args[2],self.random)):
            self.calls += 1
            self.mask, self.chosen = args[0], result
        return result

    def review(self, tokens, random_mask):
        require(self.random is not None and len(random_mask)==len(tokens), 'SAMPLE_BRANCH')
        if all(random_mask):
            require(not self.calls and same(self.random,tokens), 'SAMPLE_RANDOM_PATH')
        else:
            require(self.calls==1 and same(self.chosen,tokens) and self.mask.dtype==torch.bool
                    and self.mask.tolist()==[not r for r in random_mask], 'SAMPLE_WHERE')
        check_choices(self.random, tokens, self.selected)
