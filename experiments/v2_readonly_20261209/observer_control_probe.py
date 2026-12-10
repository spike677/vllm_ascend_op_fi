"""Minimal class-level logits recorder, constant throughout OFF/ON/OFF.

The three-channel observer owns instance wrappers. This recorder owns only a
class function and verifies ownership before restoring it; neither may remove
the other's wrappers. No model arithmetic or returned object is replaced.
"""
import functools
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
from types import FunctionType
from dcatpfi_contract_survey.worker import V11SurveyExtension


class Recorder:
    def __init__(self, model, rank, root):
        self.model,self.rank,self.root=model,rank,Path(root)
        self.cls=type(model);self.original=inspect.getattr_static(self.cls,'compute_logits')
        if type(self.original) is not FunctionType or 'compute_logits' in vars(model):
            raise ValueError('OBSERVER_CONTROL_FOREIGN_BINDING')
        self.owned_original=self.cls.__dict__.get('compute_logits')
        self.label=None;self.events=[];self.errors=[]
        original=self.original
        @functools.wraps(original)
        def recorded(obj,*args,**kwargs):
            result=original(obj,*args,**kwargs)
            if obj is self.model and self.label is not None:
                try:self.record(result)
                except Exception as error:self.errors.append(repr(error))
            return result
        self.wrapper=recorded
        setattr(self.cls,'compute_logits',recorded)

    def record(self,result):
        import torch
        if not isinstance(result,torch.Tensor) or len(self.events)>=32:
            raise ValueError('LOGITS_TYPE_OR_CALL_BUDGET')
        if result.numel()*result.element_size()>64*1024*1024:
            raise ValueError('LOGITS_BYTES_BUDGET')
        raw=result.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
        filename='%03d.bin'%len(self.events);(self.directory/filename).write_bytes(raw)
        self.events.append(dict(call=len(self.events),rank=self.rank,shape=list(result.shape),dtype=str(result.dtype),
            bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),file=filename,
            finite=bool(torch.isfinite(result).all().item()),label=self.label))

    def begin(self,label):
        if self.label is not None or not re.fullmatch(r'[a-zA-Z0-9_-]{1,80}',label):
            raise ValueError('LOGITS_LABEL_OR_ACTIVE')
        self.directory=self.root/label/('rank'+str(self.rank));self.directory.mkdir(parents=True,exist_ok=False)
        self.label=label;self.events=[];self.errors=[]
        return dict(rank=self.rank,started=True)

    def end(self):
        if self.label is None:raise ValueError('LOGITS_NOT_ACTIVE')
        value=dict(rank=self.rank,label=self.label,events=self.events,errors=self.errors,
            complete=bool(self.events) and not self.errors,class_function_owned=self.cls.__dict__.get('compute_logits') is self.wrapper)
        (self.directory/'manifest.json').write_text(json.dumps(value,indent=2)+'\n')
        self.label=None
        return value

    def remove(self):
        if self.label is not None or self.cls.__dict__.get('compute_logits') is not self.wrapper or 'compute_logits' in vars(self.model):
            raise ValueError('OBSERVER_CONTROL_RESTORE_OWNERSHIP')
        if self.owned_original is None:delattr(self.cls,'compute_logits')
        else:setattr(self.cls,'compute_logits',self.owned_original)
        assert inspect.getattr_static(self.cls,'compute_logits') is self.original
        return dict(rank=self.rank,restored=True)


class ObserverControlExtension(V11SurveyExtension):
    def observer_control(self,action,payload=None):
        if os.environ.get('DCAT_V2_READONLY_AUTHORITY')!='determinism-and-survey-only':
            raise ValueError('OBSERVER_CONTROL_AUTHORITY')
        payload=payload or {}
        if action=='install':
            if getattr(self,'_control_recorder',None) is not None:raise ValueError('ALREADY_INSTALLED')
            self._control_recorder=Recorder(self.model_runner.model,int(self.rank),'/evidence/logits')
            return dict(rank=int(self.rank),installed=True)
        if action=='begin':return self._control_recorder.begin(payload['label'])
        if action=='end':return self._control_recorder.end()
        if action=='remove':
            value=self._control_recorder.remove();self._control_recorder=None;return value
        if action=='identity':
            cls=type(self.model_runner);cfg=self.model_runner.vllm_config
            return dict(rank=int(self.rank),runner=cls.__module__+'.'+cls.__qualname__,
                eager=cfg.model_config.enforce_eager,prefix_cache=cfg.cache_config.enable_prefix_caching,
                speculative_config=repr(cfg.speculative_config),
                use_v2_model_runner=cls.__module__+'.'+cls.__qualname__=='vllm_ascend.worker.v2.model_runner.NPUModelRunner')
        raise ValueError('OBSERVER_CONTROL_UNKNOWN_ACTION')
