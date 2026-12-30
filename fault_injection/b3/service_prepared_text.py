"""Qwen4 text paths with an explicit normalization result and a prepared rotary table.

Use the existing V2 scheduler frame and binding. A fused path requires its own
consumer evidence. No global operator or framework selection flag is changed.
"""
import threading

import torch

from .quant_squeeze_join import local_spans
from .quant_squeeze_v2 import _hash, require
from .service_position_ops import normalized_operand, rotary_operand

NORMALIZATION=('split_reduce','norm_output','variance_over','variance_under')
POSITIONS=('wrong_row_4096','position_clip','previous_position','offset_wraparound')


def confirm_objects(attention,mode):
    require(mode in NORMALIZATION+POSITIONS,'TEXT_MODE')
    rot=attention.rotary_emb
    norm=attention.q_norm if mode in NORMALIZATION else None
    require(type(rot).__name__=='_Qwen4ExpPreparedRotaryEmbedding' and
            callable(rot._forward_prepared) and callable(rot.forward) and
            rot.cos_sin_cache.ndim==2 and 0<rot.cos_sin_cache.shape[-1]==getattr(rot,'rotary_dim',rot.cos_sin_cache.shape[-1]),'TEXT_PREPARED')
    if mode in NORMALIZATION:
        require(type(norm).__name__=='AscendGemmaRMSNorm' and callable(norm.forward) and
                norm.weight.dtype==torch.bfloat16 and norm.weight.ndim==1 and 0<len(norm.weight)==getattr(attention,'head_dim',len(norm.weight)) and
                norm.weight.device==rot.cos_sin_cache.device and
                type(norm.variance_epsilon) is float and 0<norm.variance_epsilon<1,'TEXT_NORM')
    return norm,rot


def select(runner,site,mode):
    target=runner.model.get_submodule(site)
    norm,rot=confirm_objects(target,mode)
    modules=list(runner.model.named_modules(remove_duplicate=False))
    for child,path in ((rot,'.rotary_emb'),(norm,'.q_norm')):
        if child is not None:
            require([n for n,m in modules if m is child]==[site+path],'TEXT_AMBIGUOUS_MODULE')
    return target


def valid_delta(a,b,spans,axis=0):
    require(a.shape==b.shape and a.dtype==b.dtype and a.device==b.device,'TEXT_DELTA_LAYOUT')
    # Compute counts over real rows only. In particular, never read indices in padding.
    x,y=a.movedim(axis,0),b.movedim(axis,0)
    changes=[]
    for part in spans:
        sl=slice(part.start,part.stop)
        # Identical NaN payloads do not count as a changed value.
        changed=(x[sl]!=y[sl]) & ~(torch.isnan(x[sl]) & torch.isnan(y[sl]))
        changes.append(changed.reshape(part.stop-part.start,-1))
    mask=torch.cat(changes,dim=0)
    return dict(changed=int(mask.sum().item()),changed_rows=int(mask.any(dim=-1).sum().item()))


class TextOperand:
    """Per-binding scheduled operand. The caller owns the pins, frame and audit."""
    def __init__(self,live):
        self.live=live
        self.mode=live.spec.mode
        self.refused=False

    def in_step(self):
        return self.live.thread==threading.get_ident() and self.live.frame is not None

    def failure(self,exc):
        x=self.live
        code=str(exc) if str(exc).startswith(('TEXT_','D032_','NORM_','POSITION_','TAIL_')) else type(exc).__name__
        x.first_failure=x.first_failure or code[:160]
        # One failed attempt, also when a refused producer has no reader.
        x.stats.record('FAILED',error=code[:160])
        x.pending=None

    def frame(self,n):
        x=self.live
        rows,planned=x.frame
        return self.frame_info(local_spans(rows,planned,n))

    def frame_info(self,spans):
        x=self.live
        count=len(spans)
        valid=sum(t.stop-t.start for t in spans)
        key=(str(count) if count<=8 else '9+')+('-single' if count==valid else '-multi')
        prior=x.examples.get(key)
        sample=x.measure and (prior is None or prior['detail']['code']=='NO_OPERAND_CHANGE')
        return spans,valid,key,sample

    def finish(self,info,n,out,metrics,source):
        if self.model=='q4':
            require(isinstance(out,tuple) and len(out)==2,'TEXT_READER_PAIR')
            outputs=out
        else:
            outputs=(out,)
        require(all(isinstance(t,torch.Tensor) and t.shape[0]==n
                    and t.dtype==torch.bfloat16 for t in outputs),'TEXT_READER_RESULT')
        self.record_read(info,n,outputs[0],metrics,source)

    def record_read(self,info,n,output,metrics,source):
        x=self.live
        spans,valid,key,sample=info
        code='CHANGED' if metrics['changed'] else 'NO_OPERAND_CHANGE'
        example=None
        if sample:
            example=dict(step=x.steps,source=source,output=_hash(output),
                         per_request_output=[_hash(output[s.start:s.stop]) for s in spans])
        x.trace.update(repr([(s.sequence,s.start,s.stop) for s in spans]).encode())
        x.batches[key]+=1
        x.completed+=len(spans)
        x.padding+=n-valid
        x.stats.record(code,metrics=metrics if sample else {})
        if example and (key not in x.examples or code=='CHANGED'):
            x.examples[key]=dict(example,detail=x.stats.history[-1])

    def normalize(self,base,x,*args,**kw):
        # This is a post-operation boundary. Preserve its real output on refusal.
        y=base(x,*args,**kw)
        if not self.in_step():return y
        self.refused=False
        try:
            require(self.live.pending is None and isinstance(y,torch.Tensor) and not args and not kw
                    and x.shape==y.shape and y.is_contiguous(),'TEXT_NORM_SIGNATURE')
            require(self.live.bound(), 'TEXT_REBOUND')
            info=self.frame(y.shape[0])
            altered=normalized_operand(y,info[0],self.live.spec,x=x,gamma=self.norm.weight,
                                      epsilon=self.norm.variance_epsilon,weight_offset=self.weight_offset)
            delta=valid_delta(y,altered,info[0])
            if info[-1]:
                delta.update(reference=_hash(y),operand=_hash(altered),reader=self.live.spec.role.reader(self.model),
                             epsilon=self.norm.variance_epsilon,weight_offset=self.weight_offset)
            self.live.pending=(altered,info,delta,_hash(x) if info[-1] else None)
            return altered
        except Exception as exc:
            self.failure(exc)
            self.refused=True
            return y


class PreparedText(TextOperand):
    model='q4'
    weight_offset=1

    def __init__(self,live,attention):
        super().__init__(live)
        self.norm,self.rot=confirm_objects(attention,self.mode)

    def attach(self):
        if self.mode in NORMALIZATION:
            self.live._bind(self.norm,'forward',self.normalize)
            self.live._bind(self.rot,'forward',self.read_normalized)
        else:
            self.live._bind(self.rot,'_forward_prepared',self.rotate)

    def read_normalized(self,base,positions,query,key=None,*args,**kw):
        if not self.in_step() or self.refused:
            return base(positions,query,key,*args,**kw)
        try:
            pending=self.live.pending
            self.live.pending=None
            require(pending is not None,'TEXT_UNPAIRED_NORM')
            operand,info,delta,source=pending
            require(query.is_contiguous() and query.shape[0]==operand.shape[0]==positions.shape[-1]
                    and query.device==operand.device and query.dtype==operand.dtype
                    and query.numel()==operand.numel() and query.data_ptr()==operand.data_ptr()
                    and key is not None,'TEXT_READER_MISMATCH')
        except Exception as exc:
            self.failure(exc)
            return base(positions,query,key,*args,**kw)
        out=base(positions,query,key,*args,**kw)
        try:self.finish(info,query.shape[0],out,delta,source)
        except Exception as exc:self.failure(exc)
        return out

    def rotate(self,base,positions,query,key):
        if not self.in_step():return base(positions,query,key)
        try:
            n=positions.shape[-1]
            require(n==query.shape[0]==key.shape[0] and query.dtype==key.dtype==torch.bfloat16,
                    'TEXT_ROTARY_GEOMETRY')
            info=self.frame(n)
            require(self.live.bound(), 'TEXT_REBOUND')
            prepared=self.rot._prepared_cos_sin
            candidate,donors=rotary_operand(prepared,self.rot.cos_sin_cache,positions,info[0],self.live.spec)
            delta=valid_delta(prepared,candidate,info[0],-2)
            record_mapping=getattr(self,'record_mapping',None)
            if record_mapping is not None:
                record_mapping(positions,donors,info[0])
            if not delta['changed'] and info[2] in self.live.examples:
                info=(*info[:3],False)
            source=None
            if info[-1]:
                source=_hash(prepared)
                delta.update(operand=_hash(candidate),reader='_forward_prepared',mapping=[])
                # Small bounded witnesses at the trigger, not a per-request history.
                for s in info[0][:8]:
                    p=positions[...,s.start:s.stop].reshape(-1,s.stop-s.start)[0]
                    d=donors[...,s.start:s.stop].reshape(-1,s.stop-s.start)[0]
                    boundary=self.live.spec.gain
                    if self.mode=='offset_wraparound':
                        cache=self.rot.cos_sin_cache
                        stride=cache.stride(0)*cache.element_size()
                        boundary=((1<<(boundary-1))+stride-1)//stride
                        delta.update(stride_bytes=stride,first_wrap=boundary)
                    for i in (boundary-1,boundary,boundary+1) if self.mode!='previous_position' else (int(p[-1]),):
                        if int(p[0])<=i<=int(p[-1]) and i-int(p[0])<len(d) and int(p[i-int(p[0])])==i:
                            delta['mapping'].append([i,int(d[i-int(p[0])])])
        except Exception as exc:
            self.failure(exc)
            return base(positions,query,key)
        # Only this layer's reference changes. Other layers retain their original view.
        self.rot._prepared_cos_sin=candidate
        try:
            out=base(positions,query,key)
        finally:
            self.rot._prepared_cos_sin=prepared
        try:
            require(self.rot._prepared_cos_sin is prepared and
                    (source is None or _hash(prepared)==source),'TEXT_SHARED_TABLE_CHANGED')
            self.finish(info,n,out,delta,source)
        except Exception as exc:
            self.failure(exc)
        return out
