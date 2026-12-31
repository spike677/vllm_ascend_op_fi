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


class PatchRead(TorchDispatchMode):
    """Follow storage through views, positional adds and the declared normalization."""

    def __init__(self, reader):
        super().__init__()
        self.reader = reader
        self.pending = []
        self.finished = []
        self.joined = self.added = None
        self.failure = None

    @staticmethod
    def aliases(x, y):
        return (isinstance(x,torch.Tensor) and y is not None and x.device==y.device
                and x.dtype==y.dtype and x.data_ptr()==y.data_ptr() and x.numel()==y.numel())

    def complete(self, x, name):
        source = self.added
        if source is None:
            source = self.joined if self.joined is not None else self.pending[-1][0]
        require(self.aliases(x,source),'PATCH_READER_SOURCE')
        for _,metrics in self.pending:
            self.finished.append(dict(metrics,reader=name))
        self.pending.clear()
        self.joined = self.added = None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args,**(kwargs or {}))
        if self.pending and self.failure is None:
            try:
                self.observe(func,args,out)
            except Exception as exc:
                self.failure=exc
        return out

    def observe(self,func,args,out):
        if func==torch.ops.aten.cat.default and len(args[0])==len(self.pending) and all(
                same(x,y) for x,(y,_) in zip(args[0],self.pending)):
            self.joined=out
        y = self.joined if self.joined is not None else self.pending[-1][0]
        if func==torch.ops.aten.add.Tensor and len(args)==2 and self.added is None:
            if any(self.aliases(x,y) for x in args) and all(isinstance(x,torch.Tensor) for x in args):
                require(out.numel()==y.numel(),'PATCH_POSITION')
                self.added=out
                if self.reader.endswith('position_add'):
                    self.complete(out,self.reader)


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
        from ..service_visual_site import patch_owner
        from ..service_visual import bind_projection, forward_slot
        path,m=self.items[0]
        tower=patch_owner(self.runner.model,path)
        self.patch_reader=self.module.reader or 'ln_pre'
        self._bind(tower,forward_slot(tower),self.vision)
        bind_projection(self,m,partial(self.patch,path,m))
        if not self.patch_reader.endswith('position_add'):
            reader=self.patch_reader.removeprefix('vision.')
            first = tower.get_submodule(reader)
            self._bind(first,forward_slot(first),self.patch_first)
        if callable(getattr(self.runner,'execute_model',None)):
            self._bind(self.runner,'execute_model',lambda base,*a,**kw:base(*a,**kw))

    def vision(self,base,*args,**kwargs):
        require(self.reader is None,'IMAGE_REENTRY')
        self.steps+=1
        self.thread=threading.get_ident()
        try:
            with PatchRead(self.patch_reader) as self.reader:
                out=base(*args,**kwargs)
            if self.reader.failure is not None:
                raise self.reader.failure
            if self.reader.pending or not self.reader.finished:
                self.stats.record('PATCH_READER_MISSING')
                return out
            for info in self.reader.finished:
                self.details['projection']=info
                self.record(self.items[0][0],bool(info['changed']),patches=info['patches'],pairs=info['pairs'])
            return out
        finally:
            self.reader=self.thread=None

    def patch(self,path,m,base,*args,**kwargs):
        if self.reader is None or self.thread!=threading.get_ident():
            return base(*args,**kwargs)
        require(self.bound(),'PATCH_BINDING')
        x=args[0] if args else kwargs.get('input',kwargs.get('x'))
        require(len(args)+len(kwargs)==1 and not torch.is_grad_enabled() and not m.training,'PATCH_TOWER')
        conv=m.weight.ndim!=2
        n=len(x) if conv else x.shape[-2]
        spans=[Span('sample-'+str(i),i,i+1) for i in range(n)] if conv else [Span('image',0,n)]
        call=PatchCall(m,spans,self.spec.mode,self.spec.gain,convolution=conv,measure=self.measure)
        result=call.execute(x)
        self.reader.pending.append((result,call.metrics))
        return result

    def patch_first(self,base,*args,**kwargs):
        if self.reader is not None and self.reader.pending and self.thread==threading.get_ident():
            x=args[0] if args else kwargs.get('input',kwargs.get('x'))
            added=self.reader.added is not None
            self.reader.complete(x,self.patch_reader)
            if added and self.patch_reader=='ln_pre':
                self.counts['position_ln_pre']+=1
        return base(*args,**kwargs)
