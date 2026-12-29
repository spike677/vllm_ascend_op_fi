"""Observe the existing C15 reference/quantizer, without changing their math.

Only a baseline survey enters the existing RopeMode with a private runtime:
its identity-rotation result stays private. Fault capture observes the product's
existing mode and never adds a second reference invocation.
"""
import copy
from types import SimpleNamespace
import torch
from torch.utils._python_dispatch import _disable_current_modes
from .foundation_binding import require
from .rope import RopeMode
from .primitives import key_quant
from .rope_contract_observer import FUSED,lookup_proof
from .pre_rope_fragment import tensor_fact,reference,quantized,writer


def arguments(schema,args,kwargs):
    values={f.name:v for f,v in zip(schema.arguments,args)}
    require(not set(values)&set(kwargs),'PRE_ROPE_DUPLICATE_ARGUMENT')
    values.update(kwargs)
    for field in schema.arguments:
        if field.name not in values:
            require(field.has_default_value(),'PRE_ROPE_ARGUMENT_MISSING')
            values[field.name]=field.default_value
    require(set(values)=={f.name for f in schema.arguments},'PRE_ROPE_UNKNOWN_ARGUMENT')
    return values


class PreRopeCalls:
    def __init__(self,observer,runtime,parents,*,baseline):
        self.o,self.r,self.parents,self.baseline=observer,runtime,parents,baseline
        self.pending={};self.references={};self.quantizations={};self.parent_modes={}
        self.proxy=SimpleNamespace(indices={s:i for i,s in enumerate(parents)},pre_rope={},
            counts=torch.zeros((len(parents),3),dtype=torch.int64),failure=None)
        self.writer_codes={fn.__code__ for _,_,fn in runtime.kv_dispatchers}

    def profile(self,frame,event,arg):
        if event not in ('call','return'):return
        try:
            if frame.f_code is RopeMode.__torch_dispatch__.__code__:
                v=frame.f_locals;mode=v['self'];func=v['func']
                if str(func._schema)!=FUSED or not mode.pre:return
                require(mode.r is (self.proxy if self.baseline else self.r)
                    and mode.site in self.parents and mode.module is self.parents[mode.site]
                    and self.o.local.depth>0,'PRE_ROPE_REAL_PARENT')
                if event=='call':self.begin_reference(frame,mode,func)
                else:self.finish_reference(frame,mode,arg)
            elif frame.f_code is key_quant.__code__ and not self.baseline:
                parent=frame.f_back
                if parent is None or parent.f_code not in self.writer_codes:return
                require(parent.f_locals.get('self') is self.r,'PRE_ROPE_REAL_RUNTIME_WRITER')
                if event=='return':self.finish_quantization(frame,parent,arg)
        except Exception as error:
            self.pending.pop(id(frame),None);self.o.capture_error('PRE_ROPE:'+str(error))

    def begin_reference(self,frame,mode,func):
        require(mode.site not in self.references,'PRE_ROPE_REFERENCE_ALREADY_PENDING')
        with _disable_current_modes():
            values=arguments(func._schema,frame.f_locals.get('args',()),frame.f_locals.get('kwargs') or {})
            lookup=lookup_proof(mode.module,mode.positions,values['cos_sin'],None)
            self.pending[id(frame)]=dict(values=values,before={n:tensor_fact(t) for n,t in values.items()
                if isinstance(t,torch.Tensor)},lookup=lookup,frame=self.o.local.frame)

    def finish_reference(self,frame,mode,result):
        p=self.pending.pop(id(frame));v=frame.f_locals;o=self.o
        require(p['frame']==o.local.frame and result is v['actual'],'PRE_ROPE_REAL_RESULT_RETURN')
        with _disable_current_modes():
            control=arguments(v['func']._schema,v['control_args'],v['control_kwargs'])
            proof=reference(v['func']._schema,p['values'],control,v['actual'][1],v['reference'][1],p['before'])
            pair=mode.r.pre_rope.get(mode.site)
            require(pair is not None and pair[0] is v['actual'][1] and pair[1] is v['reference'][1],
                'PRE_ROPE_REAL_REFERENCE_STORAGE')
        record=dict(kind='pre_rope_reference',frame=o.local.frame,site=mode.site,proof=proof,lookup=p['lookup'])
        o.append(record);self.references[mode.site]=record

    def finish_quantization(self,frame,parent,result):
        v=frame.f_locals;site=parent.f_locals['_site'];o=self.o
        require(site in self.references and site not in self.quantizations,'PRE_ROPE_QUANT_REFERENCE_REQUIRED')
        require(self.references[site]['frame']==o.local.frame,'PRE_ROPE_CROSS_FRAME_REFERENCE')
        with _disable_current_modes():
            q=quantized(self.references[site]['proof'],v['value'],v['pre_rope'],result[0],result[1],
                granularity=v['granularity'],format=v['format'])
        require(v['granularity']==self.r.recipe['granularity'] and v['format']==self.r.recipe['format']
            and self.r.recipe.get('scale_source')=='pre','PRE_ROPE_ACTUAL_RECIPE_OPTIONS')
        self.quantizations[site]=q

    def writer_start(self,site,key,call):
        try:
            o=self.o;record=self.references.pop(site)
            require(record['frame']==o.local.frame,'PRE_ROPE_WRITER_FRAME')
            quantization=self.quantizations.pop(site,None)
            with _disable_current_modes():
                proof=writer(record['proof'],quantization,key,baseline=self.baseline)
            if self.baseline:
                pair=self.proxy.pre_rope.pop(site)
                require(pair[0].data_ptr()==key.data_ptr(),'PRE_ROPE_PRIVATE_BASELINE_JOIN')
            o.append(dict(kind='pre_rope_writer',frame=o.local.frame,site=site,writer_call=call,
                reference_sequence=record['sequence'],proof=proof,quantization=copy.deepcopy(quantization)))
        except Exception as error:self.o.capture_error('PRE_ROPE:'+str(error))

    def install_baseline_parents(self):
        if not self.baseline:return
        for site,module in self.parents.items():
            def before(mod,args,kwargs,site=site):
                if not getattr(self.o.local,'depth',0):return
                require(site not in self.parent_modes,'PRE_ROPE_NESTED_PARENT')
                positions=args[0] if args else kwargs.get('positions')
                mode=RopeMode(self.proxy,site,mod,positions,pre=True)
                self.parent_modes[site]=mode;mode.__enter__()
            def after(mod,args,result,site=site):
                mode=self.parent_modes.pop(site,None)
                if mode is None:return
                mode.__exit__(None,None,None)
                if mode.calls!=1 or site in self.proxy.pre_rope or self.proxy.failure:
                    self.o.capture_error('PRE_ROPE:BASELINE_REFERENCE_OR_WRITER_INCOMPLETE')
                    self.proxy.pre_rope.pop(site,None)
            self.o.handles.append(module.register_forward_pre_hook(before,with_kwargs=True))
            self.o.handles.append(module.register_forward_hook(after,always_call=True))

    def close_frame(self):
        if self.pending or self.references or self.quantizations or self.parent_modes:
            self.o.capture_error('PRE_ROPE:INCOMPLETE_FRAME')
        self.pending.clear();self.references.clear();self.quantizations.clear()
        self.proxy.pre_rope.clear()
