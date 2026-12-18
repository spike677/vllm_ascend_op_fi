"""D032 read edges for a closed set of separately addressed INT8 QMMs.

Keep the producer packet intact. Reuse the same consumer transform, in-place
restore and call-once protocol as the single-projection path. All evidence
below is local to the current step. No fresh collective or alternate QMM.
"""
import torch

from .quant import same
from .quant_squeeze_join import invoke_qmm, SqueezeCounters
from .service_projection_events import ProductionStep, require, storage, validate_pair


class ReaderStep(ProductionStep):
    units = ('consumer_scale', 'borrowed_input')
    retain_input = True

    def __init__(self, spec, modules, *, measure=False, current_stream):
        super().__init__(spec, modules, measure=measure)
        self.current_stream = current_stream
        self.uncertain = False
        self.stores = {storage(x) for _,w,s in self.targets.values() for x in (w,s)}

    def _transform(self, source, raw, spans):
        validate_pair(source, raw, spans)
        require(not self.stores.intersection(map(storage, (source, *raw))), 'READ_ALIAS')
        q, scale = raw
        for t in (q,scale):
            require(not t.storage_offset() and not t.requires_grad and
                    t.numel()*t.element_size() == t.untyped_storage().nbytes(), 'READ_STORAGE')
        return q,scale,None

    def _fail(self,exc):
        if str(exc)=='PROJECTION_EVENT_PAIR_DRIFT':
            self.uncertain=True
        super()._fail(exc)

    def _deliver(self,p,rows,obj,op,args,kwargs):
        # A partial request prefix would give the wrong final token.
        require(p.source is not None and rows>=p.spans[-1].stop, 'READ_BOUNDARY')
        q,scale=p.codes[:rows],p.scales[:rows]
        codes,scales=p.reference
        require(self.current_stream()==p.stream, 'READ_STREAM')
        evidence=SqueezeCounters()
        changed=[]
        last=self.spec.mode=='previous'
        # The next edge rechecks this exact source even if it consumes a prefix.
        def call(*a,**kw):
            x=a[0] if a else kw.get('x1')
            s=kw['pertoken_scale']
            require(not changed and same(x,q) and self.current_stream()==p.stream,'CALL_ONCE')
            if last:
                require(same(s.reshape(-1),scale.reshape(-1)), 'BORROWED_SCALE')
            else:
                require(storage(s)!=storage(scale) and torch.equal(x,codes[:rows]), 'TRANSFER_PAIR')
            for run in p.spans:
                sl=slice(run.start,run.stop)
                if last:
                    dest=run.stop-1
                    if dest>run.start:
                        require(torch.equal(x[dest],codes[dest-1]), 'BORROW_SOURCE')
                        self.events['eligible_pairs']+=1
                        require(torch.equal(x[run.start:dest],codes[run.start:dest]),'UNRELATED_ROW')
                    changed.append((x[sl]!=codes[sl]).any(dim=1))
                else:
                    actual=s[sl].reshape(-1)
                    expected=scales[sl].reshape(-1)*self.spec.gain
                    require(torch.equal(actual,expected) and bool((actual>0).all().item()),
                            'TRANSFER_VALUE')
                    changed.append(actual!=scales[sl].reshape(-1))
            tail=p.spans[-1].stop
            if tail<rows:
                require(torch.equal(x[tail:],codes[tail:rows]) and
                        torch.equal(s.reshape(-1)[tail:].view(torch.int32),
                                    scales.reshape(-1)[tail:rows].view(torch.int32)), 'PADDING')
            return op(*a,**kw)

        # An exception inside the operator still goes through invoke_qmm's
        # finally. If the stream or bytes cannot be proved, refuse clean.
        try:
            out=invoke_qmm(call,args,kwargs,module=obj,source=p.source[:rows],produced=(q,scale),
                           spans=p.spans,spec=self.spec,stats=evidence)
        finally:
            self.uncertain=True
            require(self.current_stream()==p.stream and torch.equal(p.codes,codes)
                    and torch.equal(p.scales.reshape(-1).view(torch.int32),
                                    scales.reshape(-1).view(torch.int32)), 'READ_RESTORE')
            self.uncertain=False
        count=int(torch.cat(changed).sum().item())
        require(evidence.counts['consumed']==1 and bool(count)==bool(evidence.counts['hits']),
                'READ_ACCOUNTING')
        if last:
            self.events['borrowed_rows']+=count
            self.events['restored_rows']+=count
        else:
            self.events['scaled_rows']+=count
        self.events['intact_pairs']+=1
        return out,changed
