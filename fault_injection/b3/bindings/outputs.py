"""Trace the real LM gather and patch-to-position read, including the post-tanh result."""
from functools import partial
import threading
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from ..quant import same
from .guards import recomputed
from ..quant_squeeze import Span
from ..service_projection import require
from ..service_reduction_ops import reduce_vocab
from ..service_visual_read import PatchCall
from ..service_vocabulary_read import sample_rows, HeadRead
from ..service_vocabulary_ops import VocabularyPatch
from ..service_vocabulary_site import describe_local, tokens_for


def check_softcap(local,raw,final,valid,shards,cap,*,member=None,original=None,arithmetic=None):
    n=local.shape[-1]
    require(raw.shape[0]==len(local)==len(final) and raw.shape[1]>=final.shape[1]
            and n*shards==raw.shape[1] and n*(shards-1)<final.shape[1],'LOGIT_SHARDS')
    rows=list(valid)
    if arithmetic is not None:
        from ..service_nonfinite_ops import confirm
        require(type(member) is int and 0<=member<shards,'LOGIT_MEMBER')
        received=raw[:,member*n:(member+1)*n]
        require(torch.equal(local,received),'GATHER_PEAK')
        proof=confirm(original,local,tuple(valid),arithmetic=arithmetic)
        total=0
        # Remote shards select their own independent peaks. Inspect the real
        # gathered columns, never assume the same column or sign across ranks.
        for shard in range(shards):
            start=shard*n
            stop=min(start+n,final.shape[1])
            for first in range(0,len(rows),max(1,(1<<20)//n)):
                group=rows[first:first+max(1,(1<<20)//n)]
                inputs=raw[group,start:stop]
                outputs=final[group,start:stop]
                hits=torch.isinf(inputs)
                require(bool((hits.sum(1)<=1).all()),'GATHER_PEAK_COUNT')
                total+=int(hits.sum())
                if cap is None:
                    require(bool((~hits | (outputs==inputs)).all()),'LOGIT_DIRECT_INF')
                else:
                    expected=(inputs.sign()*cap).to(outputs.dtype)
                    require(recomputed(torch.where(hits,outputs,0),
                                       torch.where(hits,expected,0),rounds=1),'LOGIT_SIGNED_CAP')
        facts=dict(local_projection=proof['changed'],raw_logits=total)
        if cap is None:
            return dict(facts,final_inf=total)
        return dict(facts,after_softcap=total,cap=cap)
    columns=slice(0,n*shards,n)
    require(bool(torch.isposinf(local[rows,0]).all()),'LOCAL_INF')
    require(bool(torch.isposinf(raw[rows,columns]).all()),'GATHER_INF')
    capped=final[rows,columns]
    if cap is None:
        require(bool(torch.isposinf(capped).all()),'LOGIT_DIRECT_INF')
        return dict(local_projection=len(rows),raw_logits=len(rows)*shards,
                    final_inf=len(rows)*shards)
    require(recomputed(capped,torch.full_like(capped,cap),rounds=1),'LOGIT_CAP')
    return dict(local_projection=len(rows),raw_logits=len(rows)*shards,
                after_softcap=len(rows)*shards,cap=cap)


class PatchAdd(TorchDispatchMode):
    def __init__(self):
        self.patches=[]
        self.joined=self.added=None
        self.finished=0
        self.failure=None

    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        out=func(*args,**(kwargs or {}))
        if self.patches and self.added is None and self.failure is None:
            try:
                self.observe(func,args,out)
            except Exception as exc:
                self.failure=exc
        return out

    def observe(self,func,args,out):
        if func==torch.ops.aten.cat.default and len(args[0])==len(self.patches) and all(
                same(x,y) for x,y in zip(args[0],self.patches)):
            self.joined=out
        if func==torch.ops.aten.add.Tensor and len(args)==2 and (
                same(args[0],self.joined) if self.joined is not None else same(args[0],self.patches[-1])):
            require(args[0].shape[-2:]==args[1].shape[-2:],'PATCH_POSITION')
            self.added=out


class Outputs:
    def head_hooks(self):
        model=self.runner.model
        path,head=self.items[0]
        self._bind(self.runner,'sample',self.sample)
        self._bind(model,'compute_logits',partial(self.compute,path))
        self._bind(head.quant_method,'apply',partial(self.head,head))
        self._bind(model.logits_processor,'_gather_logits',self.gather)
        if self.role=='vocabulary':
            tp,i=self.module.tp,self.module.member
            _,plan=describe_local(head,tp,i,tokens_for(head))
            self.persistent=VocabularyPatch(head,plan,tp[i],self.spec)
            self.persistent.install(**({'streaming':True} if getattr(self,'streaming',False) else {}))

    def sample(self,base,hidden_states,input_batch,*args,**kwargs):
        require(self.frame is None,'HEAD_OVERLAP')
        self.thread=threading.get_ident()
        self.frame=input_batch
        try:
            return base(hidden_states,input_batch,*args,**kwargs)
        finally:
            self.thread=self.frame=None

    def compute(self,path,base,hidden_states,*args,**kwargs):
        if not self.active():
            return base(hidden_states,*args,**kwargs)
        _,valid=sample_rows(self.frame)
        require(self.reader is None,'HEAD_REENTRY')
        f=self.reader=dict(valid=valid,changed=False)
        self.steps+=1
        try:
            out=base(hidden_states,*args,**kwargs)
            require('raw' in f and 'local' in f,'HEAD_READ')
            if valid and self.role=='projection_output':
                info=check_softcap(f['local'],f['raw'],out,valid,len(self.module.tp),
                                   self.g.get('final_logit_softcapping'),member=self.module.member,
                                   original=f.get('original'),arithmetic=f.get('arithmetic'))
                self.details['softcap' if 'cap' in info else 'nonfinite_head']=info
                self.counts.update({k:v for k,v in info.items() if k!='cap'})
            if self.role=='matmul_inputs':
                info=f['read'].review(f['raw'],self.items[0][1],sample=False)
                if info:
                    self.details['matmul']=info
                    self.counts['operand_rows']+=info['valid_rows']
                    f['changed']=True
            if self.role=='vocabulary':
                read=f['read']
                self.details['head']=read.review(f['raw'][:,:self.g['vocab_size']],self.persistent,
                                                 valid=valid,sample=False)
                f['changed']=bool(valid and self.persistent.owner)
            self.max_consumed_reqs=max(self.max_consumed_reqs,len(valid))
            self.record(path,f['changed'],skip=(f.get('arithmetic')or{}).get('skip','SAME_VALUE'),gathers=1)
            return out
        finally:
            self.reader=None

    def head(self,head,base,layer,x,bias=None):
        f=self.reader
        if layer is not head or not self.active() or f is None:
            return base(layer,x,bias=bias)
        require(bias is None and 'local' not in f,'HEAD_OWNER')
        rows=list(f['valid'])
        if self.role in ('vocabulary','matmul_inputs'):
            if self.role=='matmul_inputs':
                from ..service_matmul_head import RangeRead
                valid=tuple(rows) if len(rows)==len(x) else ()
                f['read']=RangeRead(x,layer.weight,member=self.module.member,valid=valid,gain=self.spec.gain)
            else:
                f['read']=HeadRead(x,layer.weight)
            with f['read']:
                local=base(layer,x,bias=bias)
        else:
            local=base(layer,x,bias=bias)
            if rows:
                require(bool(torch.isfinite(local[rows]).all()),'HEAD_NONFINITE')
                if self.role=='head_reduction':
                    local=local.clone()
                    forward,reverse,tree=reduce_vocab(x[rows],head.weight,groups=self.spec.gain)
                    local[rows]=reverse
                    f['changed']=not torch.equal(forward,reverse)
                    self.counts['order_differences']+=int((forward!=reverse).sum())
                else:
                    from ..service_nonfinite_ops import substitute
                    if self.spec.mode=='fp16_overflow':
                        f['original']=local
                        self.details['arithmetic']=f['arithmetic']={}
                    local=substitute(local,tuple(rows),arithmetic=f.get('arithmetic'))
                    f['changed']=bool(f.get('arithmetic',{}).get('overflow_rows',len(rows)))
        f['local']=local
        return local

    def gather(self,base,logits):
        f=self.reader
        if not self.active() or f is None:
            return base(logits)
        require('raw' not in f and same(logits,f['local']),'HEAD_GATHER')
        f['raw']=f['read'].gather(base,logits) if 'read' in f else base(logits)
        return f['raw']

    def image_hooks(self):
        path,m=self.items[0]
        tower=self.runner.model.get_submodule(path.rsplit('.',1)[0])
        self._bind(tower,'forward',self.vision)
        self._bind(m,'forward',partial(self.patch,path,m))
        self._bind(tower.ln_pre,'forward',self.ln_pre)

    def vision(self,base,*args,**kwargs):
        require(self.reader is None,'IMAGE_REENTRY')
        self.steps+=1
        try:
            with PatchAdd() as self.reader:
                out=base(*args,**kwargs)
            if self.reader.failure is not None:
                raise self.reader.failure
            require(self.reader.finished and not self.reader.patches and self.reader.added is None,
                    'PATCH_READER')
            return out
        finally:
            self.reader=None

    def patch(self,path,m,base,input):
        require(self.reader is not None and not torch.is_grad_enabled() and not m.training,'PATCH_TOWER')
        call=PatchCall(m,[Span('image',0,input.shape[-2])],self.spec.mode,self.spec.gain,
                       convolution=False,measure=self.measure)
        result=call.project(lambda y,w,b:base(y),input,m.weight,m.bias)
        self.reader.patches.append(result)
        self.record(path,bool(call.metrics['changed']),patches=call.metrics['patches'],pairs=call.metrics['pairs'])
        return result

    def ln_pre(self,base,x,*args,**kwargs):
        if self.reader.failure is not None:
            raise self.reader.failure
        y=self.reader.added
        require(y is not None and same(x,y.reshape_as(x)),'PATCH_LN_PRE')
        result=base(x,*args,**kwargs)
        self.counts['position_ln_pre']+=1
        self.reader.finished+=len(self.reader.patches)
        self.reader.patches.clear()
        self.reader.joined=self.reader.added=None
        return result
