"""Readonly C10 operands and scalar options; no convolution substitution."""
import contextlib
from torch.utils._python_dispatch import TorchDispatchMode
from .contract_observer import ReadonlyObserver, request_rows
from .quant_contract_observer import actual_options

CONV3D='aten::conv3d(Tensor input, Tensor weight, Tensor? bias=None, SymInt[3] stride=[1, 1, 1], SymInt[3] padding=[0, 0, 0], SymInt[3] dilation=[1, 1, 1], SymInt groups=1) -> Tensor'
CONVOLUTION='aten::convolution(Tensor input, Tensor weight, Tensor? bias, SymInt[] stride, SymInt[] padding, SymInt[] dilation, bool transposed, SymInt[] output_padding, SymInt groups) -> Tensor'
CONV2D=CONV3D.replace('conv3d','conv2d').replace('SymInt[3]','SymInt[2]').replace('[1, 1, 1]','[1, 1]').replace('[0, 0, 0]','[0, 0]')
SCHEMAS=(CONV3D,CONV2D,CONVOLUTION)

class VisionOptions(TorchDispatchMode):
    def __init__(self,o):super().__init__();self.o=o
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        kwargs=kwargs or {};o=self.o
        if str(func._schema) not in SCHEMAS:return func(*args,**kwargs)
        try:metadata=actual_options(func._schema,args,kwargs)
        except (ValueError,TypeError) as error:o.capture_error(str(error));metadata={'actual_options_complete':False}
        stack=getattr(o.local,'vision_options',[]);o.local.vision_options=stack
        row=dict(schema=str(func._schema),metadata=metadata,observations=0);stack.append(row)
        try:return func(*args,**kwargs)
        finally:
            if stack.pop() is not row or row['observations']!=1:o.capture_error('VISION_OPTIONS_JOIN')

class VisionObserver(ReadonlyObserver):
    def append(self,event):
        if event['kind']=='operator' and event['schema'] in SCHEMAS:
            stack=getattr(self.local,'vision_options',[])
            if not stack or stack[-1]['schema']!=event['schema']:self.capture_error('VISION_OPTIONS_MISSING')
            else:event.update(stack[-1]['metadata']);stack[-1]['observations']+=1
        super().append(event)

    @contextlib.contextmanager
    def scope(self,boundary,args,kwargs):
        nested=bool(getattr(self.local,'depth',0))
        with super().scope(boundary,args,kwargs):
            with (contextlib.nullcontext() if nested else VisionOptions(self)):yield

    def install_targets(self,modules):
        for site,module in modules.items():
            def before(mod,args,kwargs,site=site):
                if not getattr(self.local,'depth',0):return
                call=self.next_id();self.local.modules.append(site)
                try:
                    x=args[0] if args else kwargs.get('x',kwargs.get('input'))
                    def dims(v):
                        return [v]*(mod.weight.ndim-2) if type(v) is int else list(v)
                    options=dict(stride=dims(mod.stride),padding=dims(mod.padding),
                                 dilation=dims(mod.dilation),groups=mod.groups)
                    self.append(dict(kind='vision_begin',frame=self.local.frame,site=site,call=call,options=options,
                        inputs={n:self.values(v) for n,v in dict(input=x,weight=mod.weight,bias=mod.bias).items()},
                        rows=request_rows(self.runner)))
                except Exception as error:self.capture_error('VISION_INPUT:'+str(error))
            def after(mod,args,output,site=site):
                if not getattr(self.local,'depth',0):return
                try:self.append(dict(kind='module_output',boundary='vision',frame=self.local.frame,
                    site=site,outputs=self.values(output),rows=request_rows(self.runner)))
                finally:
                    if not self.local.modules or self.local.modules.pop()!=site:self.capture_error('VISION_MODULE_STACK')
            self.handles.append(module.register_forward_pre_hook(before,with_kwargs=True))
            self.handles.append(module.register_forward_hook(after,always_call=True))
        self.installed=True
