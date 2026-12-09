"""Read-only module/operator boundary capture for nondeterminism localization."""
import contextlib
import functools
import hashlib
import json
from pathlib import Path
import re
import torch
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes
from worker_probe import V2ReadonlyExtension


class BoundaryCapture:
    def __init__(self, runner, rank, root, focus=None):
        self.runner, self.rank, self.root, self.focus = runner, rank, Path(root), focus
        self.root.mkdir(parents=True, exist_ok=False)
        self.events, self.errors, self.handles, self.pins = [], [], [], []
        self.frame, self.used, self.operator_index = 0, 0, 0
        self.stack = []
        self.truncated = False

    def tensor_tree(self, value, path='value'):
        rows=[]
        if isinstance(value, torch.Tensor):
            with _disable_current_modes():
                row=dict(path=path,shape=list(value.shape),dtype=str(value.dtype),device=str(value.device))
                size=value.numel()*value.element_size()
                if size>32*1024**2 or self.used+size>512*1024**2:
                    row['omitted']='CAPTURE_BYTE_BUDGET';self.truncated=True
                else:
                    raw=value.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes()
                    name='%06d.bin' % self.used_files
                    self.used_files+=1;self.used+=len(raw);(self.root/name).write_bytes(raw)
                    row.update(file=name,sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))
                rows.append(row)
        elif isinstance(value,(tuple,list)):
            for i,v in enumerate(value):rows+=self.tensor_tree(v,path+'.'+str(i))
        elif isinstance(value,dict):
            for k,v in value.items():rows+=self.tensor_tree(v,path+'.'+str(k))
        return rows

    def capture(self,kind,name,value,**metadata):
        if self.frame!=1:return
        try:
            if len(self.events)>=4096:
                self.truncated=True;return
            self.events.append(dict(sequence=len(self.events),kind=kind,name=name,frame=self.frame,
                tensors=self.tensor_tree(value),**metadata))
        except Exception as error:self.errors.append(repr(error))

    def pin(self,obj,name,wrapper):
        if name in vars(obj):raise ValueError('N1_EXISTING_BINDING:'+name)
        original=getattr(obj,name);wrapped=functools.wraps(original)(wrapper(original))
        setattr(obj,name,wrapped);self.pins.append((obj,name,wrapped))

    def install(self):
        self.used_files=0
        capture=self
        class Ops(TorchDispatchMode):
            def __torch_dispatch__(self,func,types,args=(),kwargs=None):
                kwargs=kwargs or {}
                on=capture.frame==1 and capture.focus and any(x==capture.focus or x.startswith(capture.focus+'.') for x in capture.stack)
                call=capture.operator_index;capture.operator_index+=1
                if on:capture.capture('operator_input',str(func),(args,kwargs),call=call)
                result=func(*args,**kwargs)
                if on:capture.capture('operator_output',str(func),result,call=call)
                return result
        def execute(original):
            def call(*args,**kwargs):
                self.frame+=1
                with Ops() if self.focus and self.frame==1 else contextlib.nullcontext():
                    return original(*args,**kwargs)
            return call
        self.pin(self.runner,'execute_model',execute)
        def logits(original):
            def call(*args,**kwargs):
                result=original(*args,**kwargs);self.capture('logits_output','compute_logits',result);return result
            return call
        self.pin(self.runner.model,'compute_logits',logits)
        for name,module in self.runner.model.named_modules():
            decoder=bool(re.search(r'\.layers\.\d+$',name))
            child=bool(re.search(r'\.layers\.\d+\.(self_attn|linear_attn|mlp)$',name))
            if decoder or child:
                def pre(m,args,kwargs,n=name):
                    self.stack.append(n);self.capture('module_input',n,(args,kwargs))
                def post(m,args,kwargs,result,n=name):
                    self.capture('module_output',n,result)
                    if self.stack and self.stack[-1]==n:self.stack.pop()
                    else:self.errors.append('N1_SCOPE_STACK_MISMATCH:'+n)
                self.handles.append(module.register_forward_pre_hook(pre,with_kwargs=True))
                self.handles.append(module.register_forward_hook(post,with_kwargs=True,always_call=True))
            if name.endswith(('attn_hyper_connection','mlp_hyper_connection')):
                for method in ('mix','combine_and_mix','combine'):
                    if not callable(getattr(module,method,None)):continue
                    def wrapper(original,n=name+'.'+method):
                        def call(*args,**kwargs):
                            self.stack.append(n);self.capture('method_input',n,(args,kwargs))
                            try:
                                result=original(*args,**kwargs);self.capture('method_output',n,result);return result
                            finally:self.stack.pop()
                        return call
                    self.pin(module,method,wrapper)

    def remove(self):
        for handle in self.handles:handle.remove()
        self.handles.clear()
        for obj,name,wrapper in reversed(self.pins):
            if vars(obj).get(name) is wrapper:delattr(obj,name)
            else:self.errors.append('N1_OWNER_CHANGED:'+name)
        self.pins.clear()
        result=dict(rank=self.rank,events=self.events,errors=self.errors,truncated=self.truncated,
            bytes=self.used,focus=self.focus,removed=not self.errors)
        (self.root/'manifest.json').write_text(json.dumps(result,indent=2)+'\n')
        return dict(rank=self.rank,events=len(self.events),errors=self.errors,truncated=self.truncated,bytes=self.used,removed=not self.errors)


import n1_determinism
n1_determinism.install()


class N1Extension(V2ReadonlyExtension):
    def v2_readonly(self,action,payload=None):
        if not action.startswith('n1_'):return super().v2_readonly(action,payload)
        import os
        if os.environ.get('DCAT_V2_READONLY_AUTHORITY')!='determinism-and-survey-only':raise ValueError('AUTHORITY_REQUIRED')
        payload=payload or {}
        if action=='n1_determinism':
            return dict(rank=self.rank,**n1_determinism.facts())
        if action=='n1_identity':
            facts=[]
            for path,module in self.model_runner.model.named_modules():
                if path.endswith('.indexer'):
                    facts.append(dict(path=path,type=type(module).__module__+'.'+type(module).__qualname__,
                        token_topk=getattr(module,'token_topk',None),compress_ratio=getattr(module,'compress_ratio',None),skip_topk=getattr(module,'skip_topk',None)))
            return dict(rank=self.rank,indexers=facts,deterministic_algorithms=torch.are_deterministic_algorithms_enabled())
        if action=='n1_qsa_start':
            from n1_qsa import QSASelectionCapture
            if getattr(self,'_n1_qsa',None):raise ValueError('N1_QSA_ALREADY_ACTIVE')
            label=payload['label']
            if not re.fullmatch(r'[a-zA-Z0-9_-]{1,80}',label):raise ValueError('N1_LABEL_INVALID')
            c=QSASelectionCapture(self.model_runner,int(self.rank),Path('/evidence/qsa')/label/('rank'+str(self.rank)))
            try:c.install()
            except BaseException:c.remove();raise
            self._n1_qsa=c;return dict(rank=self.rank,started=True,targets=c.targets)
        if action=='n1_qsa_stop':
            c=getattr(self,'_n1_qsa',None)
            if c is None:return dict(rank=self.rank,removed=True,not_installed=True)
            result=c.remove();self._n1_qsa=None;return result
        if action=='n1_start':
            if getattr(self,'_n1',None):raise ValueError('N1_ALREADY_ACTIVE')
            label=payload['label'];focus=payload.get('focus')
            if not re.fullmatch(r'[a-zA-Z0-9_-]{1,80}',label):raise ValueError('N1_LABEL_INVALID')
            if focus and not re.fullmatch(r'[a-zA-Z0-9_.]{1,200}',focus):raise ValueError('N1_FOCUS_INVALID')
            c=BoundaryCapture(self.model_runner,int(self.rank),Path('/evidence/boundaries')/label/('rank'+str(self.rank)),focus)
            try:c.install()
            except BaseException:c.remove();raise
            self._n1=c;return dict(rank=self.rank,started=True)
        if action=='n1_stop':
            c=getattr(self,'_n1',None)
            if c is None:return dict(rank=self.rank,removed=True,not_installed=True)
            result=c.remove();self._n1=None;return result
        raise ValueError('N1_ACTION_UNKNOWN')
