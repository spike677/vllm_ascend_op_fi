"""Observe real head operands, gathered logits and the actual sampler input."""
import contextlib
import inspect
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from .contract_observer import ReadonlyObserver, _ABSENT, request_rows
from .foundation_binding import require

LINEAR='aten::linear(Tensor input, Tensor weight, Tensor? bias=None) -> Tensor'
MM='aten::mm(Tensor self, Tensor mat2) -> Tensor'
ADDMM='aten::addmm(Tensor self, Tensor mat1, Tensor mat2, *, Scalar beta=1, Scalar alpha=1) -> Tensor'
GATHER='vllm::all_gather(Tensor tensor, SymInt dim, SymInt world_size, str group_name) -> Tensor'
LOGSOFTMAX='aten::log_softmax.int(Tensor self, int dim, ScalarType? dtype=None) -> Tensor'
ARGMAX='aten::argmax(Tensor self, int? dim=None, bool keepdim=False) -> Tensor'
SLICE='aten::slice.Tensor(Tensor(a) self, int dim=0, SymInt? start=None, SymInt? end=None, SymInt step=1) -> Tensor(a)'
SCHEMAS=(LINEAR,MM,ADDMM,GATHER,LOGSOFTMAX,ARGMAX,SLICE)


def scalar_options(schema,args,kwargs):
    values={field.name:value for field,value in zip(schema.arguments,args)}
    require(not set(values)&set(kwargs),'LOGITS_DUPLICATE_ARGUMENT')
    values.update(kwargs);require(set(values)<={f.name for f in schema.arguments},'LOGITS_UNKNOWN_ARGUMENT')
    options={};origins={}
    for field in schema.arguments:
        supplied=field.name in values
        require(supplied or field.has_default_value(),'LOGITS_MISSING_ARGUMENT')
        value=values[field.name] if supplied else field.default_value
        if 'Tensor' in str(field.type):continue
        if isinstance(value,torch.dtype):value=str(value)
        require(value is None or type(value) in (int,float,bool,str),'LOGITS_SCALAR_ARGUMENT_TYPE')
        options[field.name]=value;origins[field.name]='provided' if supplied else 'omitted_schema_default'
    return dict(actual_options=options,actual_option_sources=origins,actual_options_complete=True)


class LogitsOptionsMode(TorchDispatchMode):
    def __init__(self,observer):super().__init__();self.o=observer
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        kwargs=kwargs or {};o=self.o
        if str(func._schema) not in SCHEMAS:return func(*args,**kwargs)
        try:metadata=scalar_options(func._schema,args,kwargs)
        except ValueError as error:o.capture_error(str(error));metadata=dict(actual_options_complete=False)
        stack=getattr(o.local,'logits_options',[]);o.local.logits_options=stack
        row=dict(schema=str(func._schema),metadata=metadata,observations=0);stack.append(row)
        try:return func(*args,**kwargs)
        finally:
            if not stack or stack.pop() is not row:o.capture_error('LOGITS_OPTION_STACK')
            if row['observations']!=1:o.capture_error('LOGITS_OPTIONS_CALL_JOIN')


class LogitsObserver(ReadonlyObserver):
    def append(self,event):
        if event['kind']=='operator' and event['schema'] in SCHEMAS:
            stack=getattr(self.local,'logits_options',[])
            if not stack or stack[-1]['schema']!=event['schema']:self.capture_error('LOGITS_OPTIONS_MISSING')
            else:event.update(stack[-1]['metadata']);stack[-1]['observations']+=1
        super().append(event)

    @contextlib.contextmanager
    def scope(self,boundary,args,kwargs):
        nested=bool(getattr(self.local,'depth',0))
        with super().scope(boundary,args,kwargs):
            with (contextlib.nullcontext() if nested else LogitsOptionsMode(self)):yield

    def pin_owned(self,obj,name,wrapper,permanent):
        original=getattr(obj,name);declared=inspect.getattr_static(type(obj),name,None)
        plain=inspect.ismethod(original) and original.__self__ is obj and original.__func__ is declared
        owned=any(o is obj and n==name and f is original for o,n,f in permanent)
        require(plain or owned,'LOGITS_FOREIGN_METHOD:'+name)
        old=vars(obj).get(name,_ABSENT);fn=wrapper(original)
        setattr(obj,name,fn);self.pins.append((obj,name,old,fn))

    def install_boundaries(self,head_site,head,permanent,*,pin_logits=True):
        scheme=head.quant_method
        require(not hasattr(scheme,'quant_method'),'LOGITS_HEAD_SCHEME_WRAPPER_UNREVIEWED')
        def apply_wrapper(original):
            signature=inspect.signature(inspect.getattr_static(type(scheme),'apply'))
            def apply(layer,x,*args,**kwargs):
                if not getattr(self.local,'depth',0):return original(layer,x,*args,**kwargs)
                call=self.next_id();self.local.modules.append(head_site)
                try:
                    try:
                        actual=signature.bind(scheme,layer,x,*args,**kwargs);actual.apply_defaults()
                        require(layer is head,'LOGITS_HEAD_LAYER_CHANGED')
                        self.append(dict(kind='head_apply_begin',frame=self.local.frame,site=head_site,call=call,
                            inputs={k:self.values(v) for k,v in dict(x=x,weight=head.weight,bias=actual.arguments.get('bias')).items()},
                            rows=request_rows(self.runner)))
                    except Exception as error:self.capture_error('LOGITS_HEAD_INPUT:'+str(error))
                    result=original(layer,x,*args,**kwargs)
                    self.append(dict(kind='module_output',boundary='head_apply',frame=self.local.frame,site=head_site,
                        call=call,outputs=self.values(result),rows=request_rows(self.runner)))
                    return result
                finally:self.local.modules.pop()
            return apply
        def logits_wrapper(original):
            def logits(*args,**kwargs):
                with self.scope('compute_logits',args,kwargs):
                    result=original(*args,**kwargs)
                    self.append(dict(kind='logits_boundary_result',frame=self.local.frame,outputs=self.values(result),
                        rows=request_rows(self.runner),scheduled=getattr(self.local,'scheduled',None)))
                    return result
            return logits
        def sample_wrapper(original):
            signature=inspect.signature(original)
            def sample(*args,**kwargs):
                if not getattr(self.local,'depth',0):return original(*args,**kwargs)
                try:
                    bound=signature.bind(*args,**kwargs);value=bound.arguments['logits']
                    self.append(dict(kind='module_output',boundary='sampler_input',frame=self.local.frame,
                        site='runner._sample',outputs=self.values(value),rows=request_rows(self.runner)))
                except Exception as error:self.capture_error('SAMPLER_INPUT:'+str(error))
                return original(*args,**kwargs)
            return sample
        self.pin_owned(scheme,'apply',apply_wrapper,permanent)
        if pin_logits:self.pin_owned(self.model,'compute_logits',logits_wrapper,permanent)
        self.pin_owned(self.runner,'_sample',sample_wrapper,permanent)
        self.installed=True
