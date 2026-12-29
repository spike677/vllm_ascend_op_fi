"""One patch projection and its actual first reader, inside one tower call."""
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from .quant import same
from .quant_squeeze_v2 import require, _hash
from .service_visual_ops import patch_operands


class PatchCall:
    """Never search a later image for a reader of a previous projection."""

    def __init__(self, target, spans, mode, strength, *, convolution, measure):
        self.target = target
        self.spans = tuple(spans)
        self.mode, self.strength = mode, strength
        self.convolution, self.measure = convolution, measure
        self.output = self.bits = self.metrics = None
        self.used = False
        self.position = None

    def metadata(self, values):
        p = values.get('pos_embeds') if isinstance(values,dict) else None
        require(self.convolution and isinstance(p,torch.Tensor)
                and (self.position is None or same(self.position,p)), 'PATCH_POSITION_OWNER')
        self.position = p

    def project(self, base, x, weight, bias=None, *args, **kwargs):
        require(not self.used and weight is self.target.weight and bias is self.target.bias,
                'PATCH_PROJECTION_OWNER')
        self.used = True
        if self.convolution:
            require(not args and x.ndim == 5 and set(kwargs) == {'stride','padding','dilation','groups'}
                    and tuple(kwargs['stride']) == tuple(weight.shape[2:])
                    and tuple(kwargs['padding']) == (0,0,0)
                    and tuple(kwargs['dilation']) == (1,1,1) and kwargs['groups'] == 1,
                    'PATCH_CONV_CONTRACT')
        else:
            require(not args and not kwargs and (x.ndim==2 or x.ndim==3 and len(x)==1), 'PATCH_LINEAR_CONTRACT')
        original = (x, weight, bias)
        before = [_hash(t) if t is not None else None for t in original] if self.measure else None
        op = patch_operands(*original, mode=self.mode, strength=self.strength, spans=self.spans)
        actual = op[:3]
        different = [a is not b and (a.shape != b.shape or not torch.equal(a.float(),b.float()))
                     for a,b in zip(original,actual)]
        result = base(*actual, **kwargs)
        expected = (len(x),len(weight),1,1,1) if self.convolution else (*x.shape[:-1],len(weight))
        require(result.shape == expected and result.dtype == op.inputs.dtype
                and result.device == x.device, 'PATCH_RESULT')
        # The Conv3d tower flattens each 1x1x1 output before adding positions.
        out = result.to(x.dtype)
        self.output = out.view(-1,len(weight))
        self.bits = self.output.detach().contiguous().view(torch.uint8).clone()
        self.metrics = dict(changed=sum(different), patches=len(self.output), images=len(self.spans),
                            pairs=len(op.pairs), reader=None)
        if self.measure:
            require(before == [_hash(t) if t is not None else None for t in original], 'PATCH_ORIGINAL_CHANGED')
            self.metrics.update(before=before, actual=[_hash(t) if t is not None else None for t in actual],
                                swaps=[list(p) for p in op.pairs],
                                spans=[[s.start,s.stop] for s in self.spans],
                                incoming=list(x.shape), applied=list(op.inputs.shape),
                                effective_dtype=str(result.dtype), output=_hash(out))
        return out

    def read(self, reader, base, x, *args, **kwargs):
        require(self.output is not None and same(x,self.output)
                and torch.equal(x.contiguous().view(torch.uint8),self.bits),
                'PATCH_READER_SOURCE')
        require(reader == ('aten.add.Tensor' if self.convolution else 'blocks.0.norm1'),
                'PATCH_READER_ID')
        value = base(x,*args,**kwargs)
        require(isinstance(value,torch.Tensor) and value.shape == x.shape
                and value.device == x.device, 'PATCH_READER_RESULT')
        self.metrics['reader'] = reader
        if self.measure:
            self.metrics['read_output'] = _hash(value)
        self.output = self.bits = self.position = None
        return value

    def finish(self):
        require(self.used and self.output is None and self.metrics
                and self.metrics['reader'] is not None, 'PATCH_READER_MISSING')
        return self.metrics


class PositionRead(TorchDispatchMode):
    """Observe only the left patch argument of the published positional add."""

    def __init__(self, call):
        super().__init__()
        self.call = call

    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        options = kwargs or {}
        if (self.call.output is not None and func is torch.ops.aten.add.Tensor
                and len(args) == 2 and same(args[0],self.call.output)):
            require(options.get('alpha',1) == 1 and args[1].shape == args[0].shape
                    and same(args[1],self.call.position) and not same(args[0],args[1]), 'PATCH_POSITION')
            return self.call.read('aten.add.Tensor',func,*args,**options)
        return func(*args,**options)
