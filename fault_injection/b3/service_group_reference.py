"""Observe one real W4A8 step on a dedicated instance with no trial grant.

No operand substitution, no extra model computation and no write to the
tensor being checked. Host samples are reduced to counts and digests here.
"""
from collections import Counter
import hashlib
import json
import threading

import torch

from .quant import same
from .quant_squeeze_v2 import SqueezeV2
from .service_projection_events import require
from .service_qsa_input import _stream


def host(t):
    return t.detach().contiguous().to(device='cpu',copy=True).view(torch.uint8).reshape(-1)


def digest(t):
    return hashlib.sha256(t.numpy().tobytes()).hexdigest()


def diff(old, new):
    require(old.dtype == new.dtype == torch.uint8 and old.shape == new.shape, 'REF_SIZE')
    count = int(torch.count_nonzero(old != new))
    delta = (new.to(torch.int16)-old.to(torch.int16)) % 256
    return dict(bytes=len(new), changed=count, before=digest(old), after=digest(new),
                add128=int(torch.count_nonzero(delta==128)),
                low_nibble_preserved=int(torch.count_nonzero((delta%16)==0)))


def observe(base, args, kw, q, s, current):
    """Compare independent host snapshots with the exact old device predicates."""
    initial=current()
    qc, sc=q.clone(), s.clone()
    before, scale=host(q), host(s)
    require(torch.equal(host(qc),before) and torch.equal(host(sc),scale),'REF_BEFORE')
    result=base(*args,**kw)
    stream_ok=current()==initial
    check_codes=torch.equal(qc,q)
    check_scale=torch.equal(sc.view(torch.int32),s.view(torch.int32))
    after, final=host(q), host(s)
    record=dict(input_shape=list(q.shape),scale_shape=list(s.shape),stream_same=stream_ok,
                device_codes=check_codes,device_scale=check_scale,
                original_codes_held=torch.equal(before,host(qc)),
                original_scale_held=torch.equal(scale,host(sc)),
                codes=diff(before,after),scale=diff(scale,final))
    return result,record


class GroupReference(SqueezeV2):
    """One-shot read-only witness on the first scheduled step after a warmup."""
    def __init__(self, inv, root):
        self.inv, self.root=inv,root
        self.pins=[]
        self.thread=self.pending=self.frame=None
        self.targets={id(site.module.w2_weight):site for site in inv.layers}
        self.rank=inv.identity['rank']
        self.boot=inv.identity['boot']
        self.records=[]
        self.counters=Counter()

    def attach(self):
        require(not self.pins and not self.records and not (self.root/'permit.json').exists(),
                'REF_ALREADY_ATTACHED')
        self._bind(self.inv.runner,'execute_model',self.execute)

    def execute(self,base,scheduler_output,*args,**kw):
        marker=self.root/'observe-next'
        if not marker.exists() or not getattr(scheduler_output,'total_num_scheduled_tokens',0):
            return base(scheduler_output,*args,**kw)
        require(self.thread is None and not (self.root/'permit.json').exists()
                and not (self.root/'isolated').exists(), 'REF_NO_TRIAL')
        self.thread=threading.get_ident()
        try:
            self._bind(self.inv.ops,'npu_grouped_matmul',self.read)
            out=base(scheduler_output,*args,**kw)
        finally:
            self.thread=None
            self.detach()
        report=dict(boot=self.boot,rank=self.rank,scheduled=int(scheduler_output.total_num_scheduled_tokens),
                    reads=self.records,counters=dict(self.counters),pins=len(self.pins),
                    injections=0,qualification_granted=False)
        with (self.root/('gmm-read-'+str(self.rank))).open('x',encoding='utf8') as f:
            json.dump(report,f)
        return out

    def read(self,base,*args,**kw):
        ws=kw.get('weight',())
        site=self.targets.get(id(ws[0])) if self.thread==threading.get_ident() and len(ws)==1 else None
        if site is None:
            return base(*args,**kw)
        self.counters['w2']+=1
        q,=kw['x']
        s,=kw['per_token_scale']
        require(not args and q.dtype==torch.int8 and q.ndim==2 and q.shape[1]==site.local
                and s.dtype==torch.float32 and len(s)==len(q)
                and kw['group_list_type']==1 and same(kw['scale'][0],site.module.w2_weight_scale)
                and same(kw['bias'][0],site.module.w2_scale_bias),'REF_W2')
        result,receipt=observe(base,args,kw,q,s,_stream)
        self.records.append(dict(receipt,layer=site.layer,site=site.path))
        return result
