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

    _validate_original = staticmethod(validate_pair)

    def _transform(self, source, raw, spans):
        self._validate_original(source, raw, spans)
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


class PredecessorStep(ReaderStep):
    """Asymmetric scale transfer, one history per producer, including independent linears."""
    units = ('adjacent_scale',)

    def __init__(self, spec, modules, *, measure, current_stream, history):
        super().__init__(spec,modules,measure=measure,current_stream=current_stream)
        require(spec.mode == 'previous_scale' and history is not None
                and set(modules)=={p for pair in history.pairs.items() for p in pair if p is not None},
                'PREDECESSOR_READERS')
        self.history = history
        self.shared = {}
        self.mains = {id(modules[main]):main for main in history.pairs}
        self.owners = {path:main for main,side in history.pairs.items() for path in (main,side) if path is not None}
        self.paths_by_id = {id(modules[p]):main for p,main in self.owners.items()}

    def produce(self, source, raw, spans, readers, stream):
        paths = tuple(e.path for e in readers)
        h = self.history
        owner = self.owners.get(paths[0])
        require(owner is not None and paths in ((owner,), (h.pairs[owner],), (owner,h.pairs[owner]))
                and h.spans == spans and h.stream == stream, 'PREDECESSOR_ROUTE')
        shared = len(paths) == 2
        require(self.shared.setdefault(owner,shared)==shared, 'PREDECESSOR_SWITCH')
        return super().produce(source,raw,spans,readers,stream)

    def _validate_original(self, source, raw, spans):
        from .service_projection_events import _pair_layout
        _pair_layout(source,raw,spans)
        require(bool(torch.isfinite(source[:spans[-1].stop]).all().item()), 'INVALID_ACTIVE_VALUES')

    def _validate_scales(self, scales, spans):
        # This step never supplies a producer scale. The original may be
        # invalid. Such rows are counted and passed through bit for bit.
        require(scales.dtype == torch.float32, 'PREDECESSOR_SCALE')

    def _deliver(self,p,rows,obj,op,args,kwargs):
        require(self.current_stream()==p.stream and rows >= p.spans[-1].stop, 'READ_BOUNDARY')
        q, raw = p.codes[:rows], kwargs['pertoken_scale']
        codes, scales = p.reference
        main = self.mains.get(id(obj))
        shared = self.shared[self.paths_by_id[id(obj)]]
        active = main is not None and (shared or self.history.pairs[main] is None)
        if main is not None and not active:
            self.history.local(main)
        read = self.history.plan(main,raw,p.spans,p.stream) if active else None
        seen = []
        stats = SqueezeCounters()
        def call(*a,**kw):
            x = a[0] if a else kw.get('x1')
            s = kw['pertoken_scale']
            require(not seen and same(x,q) and torch.equal(x,codes[:rows])
                    and self.current_stream()==p.stream,'CALL_ONCE')
            if read is None:
                require(s is raw,'CONTROL_SCALE')
            else:
                require(s is read.operand and storage(s) not in self.stores
                        and storage(s) not in (storage(q),storage(raw),storage(p.source)),
                        'PREDECESSOR_ALIAS')
            seen.append(True)
            return op(*a,**kw)

        try:
            out = invoke_qmm(call,args,kwargs,module=obj,source=p.source[:rows],
                             produced=(q,p.scales[:rows]),spans=p.spans,spec=self.spec,
                             stats=stats,scale_read=read)
        finally:
            self.uncertain=True
            require(self.current_stream()==p.stream and torch.equal(p.codes,codes)
                    and torch.equal(p.scales.view(torch.int32),scales.view(torch.int32)),
                    'READ_RESTORE')
            self.uncertain=False
        require(seen and stats.counts['consumed']==1, 'PREDECESSOR_ACCOUNTING')
        valid = p.spans[-1].stop
        if active:
            self.events.update(read.counts)
            self.events['target_rows'] += valid
            self.events['scaled_rows'] += read.counts['changed_scale']
            changes = read.changes
        else:
            label = 'control_rows' if shared else 'unshared_rows'
            self.events[label] += valid
            changes = tuple(q.new_zeros((s.stop-s.start,),dtype=torch.bool) for s in p.spans)
        self.events['intact_pairs'] += 1
        return out, changes

    def finish(self):
        require(self.consumed == set(self.targets), 'PREDECESSOR_READERS')
        return super().finish()
