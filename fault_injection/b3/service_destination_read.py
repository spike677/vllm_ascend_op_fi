"""Join attention output to the *first* HC consumer in one eager decoder step."""
from collections import Counter

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from .quant import same
from .quant_squeeze_v2 import require, _hash
from .service_destination_ops import capture
from .service_prepared_text import TextOperand


class PostRead(TorchDispatchMode):
    """Verify both HC inputs on the actual operation. Never replay an op."""
    def __init__(self,op,projection,residual):
        self.op,self.inputs=op,(projection,residual)
        self.output=None
        self.calls=0

    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        match=False
        if func is self.op:
            self.calls+=1
            match=len(args)>=2 and all(same(arg,x.unsqueeze(0))
                                       for arg,x in zip(args[:2],self.inputs))
        out=func(*args,**(kwargs or {}))
        if match:
            self.output=out
        return out


class ResidualRead(TextOperand):
    def __init__(self,live):
        super().__init__(live)
        self.model=live.model
        self.q4=self.model=='q4'
        self.routes=Counter()
        self.expected=self.received=None
        self.finished=False

    def failure(self,exc):
        if not self.refused:
            self.refused=True
            code=str(exc)[:152] if str(exc).startswith(('DESTINATION_','D032_')) else type(exc).__name__
            self.live.first_failure=self.live.first_failure or code
            self.live.stats.record('FAILED',error=code)
        self.live.pending=None

    def active(self):
        return self.in_step() and not (self.refused or self.finished)

    def start(self,base,*args,**kw):
        out=base(*args,**kw)
        if self.active():
            try:
                live=self.live
                require(live.pending is None and live.bound(),'DESTINATION_FIRST_HC')
                residual=out[0] if self.q4 else args[0]
                require(isinstance(residual,torch.Tensor) and residual.dtype==torch.bfloat16,
                        'DESTINATION_FIRST_LAYOUT')
                live.pending=dict(original=residual,step=live.steps)
            except Exception as exc:
                self.failure(exc)
        return out

    def physical_rows(self,info):
        rows=len(self.live.pending['original'])
        require(0<info[1]<=rows,'DESTINATION_LIVE_LAYOUT')
        return rows

    def save(self,out,info,producer):
        live=self.live
        p=live.pending
        require(p is not None and 'source' not in p and p['step']==live.steps and live.bound(),
                'DESTINATION_STEP')
        rows=self.physical_rows(info)
        require(0<info[1]<=rows==len(p['original']) and len(out) in (info[1],rows) and
                out.untyped_storage().data_ptr()!=p['original'].untyped_storage().data_ptr(),
                'DESTINATION_LIVE_LAYOUT')
        saved=capture(out[:info[1]],info[0],channels=live.channels,width=live.width,
                      heads=live.heads,head_dim=live.dim)
        p.update(source=saved,info=info,producer=producer)

    def combine(self,base,*args,**kw):
        # The Q4 reader may choose an unfused, NZ or segmented NZ call.
        result=base(*args,**kw)
        if self.expected is not None and self.in_step():
            try:
                require(self.received is None and len(args)>=2 and
                        all(same(a,b) for a,b in zip(args[:2],self.expected)),'DESTINATION_HC_ARGUMENT')
                self.received=(base.__name__,result[0] if isinstance(result,tuple) else result)
            except Exception as exc:
                self.failure(exc)
        return result

    def reader(self,base,*args,**kw):
        if not self.active():
            return base(*args,**kw)
        live=self.live
        idx=0 if self.q4 else 1
        try:
            p=live.pending
            require(live.bound() and p is not None and 'source' in p and p['step']==live.steps
                    and len(args)>1 and same(args[idx],p['original']),'DESTINATION_ORIGINAL')
            residual,projection=args[idx],args[1-idx]
            n=len(residual)
            layout=(n,live.channels*live.width) if self.q4 else (n,live.channels,live.width)
            require(residual.shape==layout and projection.shape==(n,live.width)
                    and projection.device==residual.device and projection.dtype==residual.dtype
                    and projection.untyped_storage().data_ptr()!=residual.untyped_storage().data_ptr(),
                    'DESTINATION_PROJECTED')
            info=self.frame(n)
            require(n==len(p['original'])==self.physical_rows(info) and n>=p['info'][1]
                    and info==p['info'],'DESTINATION_OWNER_CHANGED')
            arg,metrics=p['source'].operand(residual,info[0],channel=live.spec.gain-1,sample=info[-1],
                                            physical_rows=n)
            tap=None if self.q4 else PostRead(live.post_op,projection,arg)
        except Exception as exc:
            self.failure(exc)
            return base(*args,**kw)
        live.pending=None
        self.finished=True
        if self.q4:
            self.expected=(arg,projection)
            try:
                result=base(arg,*args[1:],**kw)
                receipt=self.received
            finally:
                self.expected=self.received=None
        else:
            with tap:
                result=base(projection,arg,*args[2:],**kw)
            receipt=(str(live.post_op),tap.output.squeeze(0)) if (
                tap.calls==1 and isinstance(tap.output,torch.Tensor)) else None
        try:
            out=result[0] if self.q4 else result
            require(receipt is not None and not self.refused and same(out,receipt[1])
                    and out.shape==residual.shape and out.dtype==residual.dtype
                    and out.untyped_storage().data_ptr()!=arg.untyped_storage().data_ptr(),
                    'DESTINATION_HC_RESULT')
            if info[-1]:
                require(_hash(residual)==metrics['residual'] and _hash(arg)==metrics['argument'],
                        'DESTINATION_HC_WRITEBACK')
                metrics.update(producer=p['producer'],consumer=receipt[0],index=idx,
                               projection=_hash(projection),layout=list(layout))
            self.routes[receipt[0]]+=1
            self.record_read(info,n,out,metrics,metrics.get('source'))
        except Exception as exc:
            self.failure(exc)
        return result
