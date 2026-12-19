"""V1 shared integer FFN. The first QMM reads codes, SwiGLU reads scales.

The Down projection sees the fused output packet. Only operations defined on
that packet can run there. Never reconstruct an unobserved floating source.
"""
from dataclasses import dataclass
import threading

import torch

from . import service_shared_prebound as shared
from . import service_shared_reference as trace
from .primitives import transfer_scale
from .quant import same
from .service_expert_packets import previous_call
from .service_projection_events import encode, require, storage
from .service_qsa_prebound import producer_report
from .service_shared_prebound import FILTER
from .service_v41_prebound import BATCHED, NAMES
from .service_v41_rows import BatchAxis


@dataclass(frozen=True)
class LocalRows:
    total: int
    slots: range
    previous: tuple

    @classmethod
    def bind(cls,c):
        require(c.physical.mode=='TENSOR_PARALLEL' and c.valid==c.rows==c.total
                and not c.start,'SHARED_PARTIAL_ROWS')
        pairs=tuple((s.stop-1,s.stop-2) for s in c.spans if s.stop-s.start>=2)
        return cls(c.rows,range(c.rows),pairs)


def packet(c, protected, spec, facts):
    """Observe both real operands, require exclusive ownership before any borrow."""
    q,s=c.q,c.s
    borrow=spec.mode=='previous' and bool(c.local.previous)
    require(q.device==s.device and storage(q)!=storage(s),'SHARED_PAIR_ALIAS')
    note=dict(logical=c.role,physical=c.physical.layer,role=c.phase,rows=c.rows,borrow=borrow)
    for name,x in (('code',q),('scale',s)):
        field=dict(offset=x.storage_offset(),bytes=x.numel()*x.element_size(),
                   backing=x.untyped_storage().nbytes(),shape=list(x.shape))
        note[name]=field
        require(storage(x) not in protected,'SHARED_PROTECTED_'+name)
        require(x.is_contiguous() and not x.requires_grad and
                field['offset']*x.element_size()+field['bytes']<=field['backing'],
                'SHARED_SPAN_'+name)
        if field['offset'] or field['bytes']!=field['backing']:
            facts.setdefault('view_'+name,note)
            require(not (name=='code' and borrow),'SHARED_BORROW_VIEW')
    require(bool(torch.isfinite(s).all().item()),'SHARED_NONFINITE_FACTOR')
    require(not bool((s<0).any().item()),'SHARED_NEGATIVE_FACTOR')
    zero=int((s==0).sum().item())
    if zero:
        # A fused zero row has no transfer effect. It cannot be used as
        # a divisor for re-encoding. Floating producers keep validate_pair.
        facts.setdefault('zero_'+c.phase,dict(note,count=zero))
        require(c.phase=='down','SHARED_ZERO_GATE')
    return q.clone(),s.clone()


def exact(c, pair):
    q,s=pair
    require(trace.stream()==c.stream and torch.equal(c.q,q)
            and torch.equal(c.s.view(torch.int32),s.view(torch.int32)),'SHARED_PAIR_DRIFT')


class Session(shared.Session):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.protected={storage(x) for p in self.inv.cache.pins.values() if p.role in shared.ROLES
                        for _,x,_ in p.pointers}
        self.packet_facts={}
        self.batch_axis=BatchAxis() if self.inv.batched else None
        self.affected=self.module.facts['dispatch']['affected']
        self.active_pair=None

    def attach(self):
        require(self.module.scope.name in self.inv.cohort and self.persistent is None and not self.pins,
                'SHARED_TEMPORARY')
        try:
            self._bind(self.runner,'execute_model',self.execute)
            self.stage()
        except Exception:
            self.detach()
            raise

    def detach(self):
        require(not self.dispatch.uncertain and self.active_pair is None,'SHARED_PENDING_UNDO')
        super().detach()

    def execute(self,base,*args,**kwargs):
        try:
            return super().execute(base,*args,**kwargs)
        except Exception as exc:
            self.dispatch.abort(exc)
            raise
        finally:
            self.active_pair=None

    def check_lease(self,module):
        require(id(module) in self.dispatch.paths,'SHARED_UNDECLARED')

    def _live(self):
        return (self.thread==threading.get_ident() and self.failure is None and
                self.dispatch.failure is None and self.pending is not None)

    def prepared(self,base,*args,**kw):
        out=super().prepared(base,*args,**kw)
        if not self._live():
            return out
        c=self.pending
        def arm():
            c.local=LocalRows.bind(c)
            c.changes={}
            c.gate_received=False
            c.scale_received=False
            c.down_received=False
            if self.spec.mode not in ('previous','transfer'):
                q,s,skip=encode(self.spec,args[0],out,c.spans)
                skipped=self.spec.mode=='shared_int8' and len(c.spans)==1
                require(skip==('NOT_CO_SCHEDULED' if skipped else None),'SHARED_GATE_PRODUCER')
                code=(q!=c.q).any(1)
                scales=(s!=c.s).view(-1)
                c.changes['gate']=int((code|scales).sum().item())
                if self.spec.mode=='shared_int8':
                    require(self.batch_axis is not None and (not skipped or (q is c.q and s is c.s)),
                            'SHARED_SINGLE_CHANGED')
                    c.shared_counts=[int(code.sum().item()),int(scales.sum().item())]
                c.q,c.s=q,s
            self.active_pair=packet(c,self.protected,self.spec,self.packet_facts)
            if self.dispatch.observer is not None:
                self.dispatch.observer.observe_gate(args[0],out,c,self.mapping,self.dispatch)
        self.check(arm)
        return (c.q,c.s) if self._live() else out

    def _scale(self,c,kw,key,role):
        # Preserve the original activation codes and scale. Change only the
        # multiplier at the checked reader and attest the actual argument.
        before=self.active_pair
        original=c.s
        require(same(kw[key],original),'SHARED_SCALE_INPUT')
        replacement=transfer_scale(original,gain=self.spec.gain)
        require(storage(replacement)!=storage(original) and replacement.shape==original.shape
                and torch.equal(replacement,before[1]*self.spec.gain)
                and torch.equal(replacement>0,original>0)
                and torch.equal(c.q,before[0]),'SHARED_TRANSFER')
        c.changes[role]=int((replacement!=original).sum().item())
        c.s=kw[key]=replacement
        return original,before[1]

    def matmul(self,base,*args,**kw):
        if not self._live() or len(args)<2:
            return super().matmul(base,*args,**kw)
        c=self.pending
        if not any(same(args[1],m.weight) for m in (c.physical.gate,c.physical.down)):
            return super().matmul(base,*args,**kw)
        role=c.phase
        def verify():
            c.check_matmul(args,kw,trace.stream())
            exact(c,self.active_pair)
        self.check(verify)
        if not self._live():
            return base(*args,**kw)
        before=self.active_pair
        def call():
            return super(Session,self).matmul(base,*args,**kw)
        if self.spec.mode=='previous':
            # The native operation and byte restoration use the same stream.
            self.dispatch.uncertain=True
            if c.local.previous:
                out,delta=previous_call(call,c.local,c.q,before[0],stream=c.stream,current_stream=trace.stream)
            else:
                out,delta=call(),0
            exact(c,before)
            self.dispatch.uncertain=False
            c.changes[role]=delta
        elif self.spec.mode=='transfer' and role=='down':
            original,saved=self._scale(c,kw,'pertoken_scale',role)
            out=call()
            require(torch.equal(original,saved) and torch.equal(c.q,before[0])
                    and same(c.s,kw['pertoken_scale']),'SHARED_DOWN_ORIGINAL')
        else:
            out=call()
            exact(c,before)
        if role=='gate':
            c.gate_received=True
        else:
            c.down_received=True
            self.active_pair=None
        return out

    def activation(self,base,*args,**kw):
        c=self.pending
        if not self._live() or c.phase!='activation' or not same(kw.get('x'),c.submitted):
            return super().activation(base,*args,**kw)
        def verify():
            require(c.gate_received,'SHARED_GATE_REQUIRED')
            c.check_activation(args,kw,trace.stream())
            exact(c,self.active_pair)
        self.check(verify)
        if not self._live():
            return base(*args,**kw)
        original,saved=c.s,self.active_pair[1]
        if self.spec.mode=='transfer':
            original,saved=self._scale(c,kw,'activation_scale','gate')
        out=super().activation(base,*args,**kw)
        def capture():
            require(torch.equal(original,saved) and c.phase=='down','SHARED_GATE_ORIGINAL')
            c.scale_received=True
            self.active_pair=packet(c,self.protected,self.spec,self.packet_facts)
        self.check(capture)
        return out

    def join(self,base,*args,**kw):
        prior=len(self.records)
        out=super().join(base,*args,**kw)
        if self._live() and len(self.records)>prior:
            c=self.pending
            def count():
                require(self.active_pair is None and c.gate_received and c.scale_received and
                        c.down_received and set(c.changes)==set(self.affected),'SHARED_READERS')
                self.records[-1].update(injections=sum(x>0 for x in c.changes.values()),
                                        changed=dict(c.changes),adjacent=len(c.local.previous))
                if self.spec.mode=='shared_int8':
                    self.records[-1]['shared_counts']=c.shared_counts
            self.check(count)
        return out

    def commit_step(self):
        d=self.dispatch
        require(self.pending is None and self.logical is None and self.active_pair is None and
                [r['logical'] for r in self.records]==list(self.pairs),'SHARED_SEQUENCE')
        for r in self.records:
            pair=self.pairs[r['physical']]
            key=f"{r['logical']}/{pair.layer}/{r['mapping']}"
            self.routes[key]+=1
            self.counts[key]+=r['valid']
            self.first.setdefault(key,r)
            require(r['consumed'] and r['valid']==r['executed']==r['rows']>0,'SHARED_ROWS')
            for side,mod in (('gate',pair.gate),('down',pair.down)):
                path=d.paths[id(mod)]
                d.reads[path]+=1
                d.valid[path]+=r['valid']
                d.rows[path]+=r['executed']
                d.events.update(readers=1,valid_rows_read=r['valid'])
                if side not in self.affected:
                    d.events['fused_source_unavailable']+=1
                    continue
                changed=r['changed'][side]
                d.changed[path]+=changed
                d.events.update(target_reads=1,changed_reads=int(changed>0))
                if self.spec.mode=='previous':
                    d.events.update(eligible_pairs=r['adjacent'],borrowed_rows=changed,
                                    restored_rows=changed,intact_pairs=1)
                elif self.spec.mode=='transfer':
                    d.events.update(scaled_rows=changed,zero_multipliers=r['valid']-changed,intact_pairs=1)
            d.events.update(gate_activations=1,joins=1)
        if self.batch_axis is not None:
            # Logical layers can revisit the same physical projection in a single step.
            calls=[[r['logical'],r['physical'],r['mapping'],r['valid'],r['adjacent'],
                    r['changed'],r.get('shared_counts')] for r in self.records]
            self.batch_axis.capture(self.frame,self.rows.mapped,calls)
            if self.spec.mode=='shared_int8' and len(self.frame[0]['request_ids'])==1:
                d.events['NOT_CO_SCHEDULED']+=len(calls)
        if d.observer is not None:
            # Only after QMM, the activation, down, reduction and add all returned.
            d.observer.close_gates(self.records,d.events['steps']+1)
        d.events['steps']+=1

    def report(self):
        data=super().report()
        if self.batch_axis is not None:
            data['batch_axis']=self.batch_axis.evidence()
        data['events']['failed']=int(bool(self.failure or self.dispatch.failure))
        data.update(first_failure=self.failure or self.dispatch.failure,
                    affected=self.affected,packet_facts=dict(self.packet_facts),unobserved_targets=[
                        p for p in data['unobserved'] if any(row[s]==p
                        for row in self.module.facts['dispatch']['readers'] for s in self.affected)])
        return producer_report(data,self.dispatch.uncertain)


class Inventory(shared.Inventory):
    cohort=NAMES
    adapter=Session

    def __init__(self,*args,names,**kwargs):
        self.batched=names==BATCHED
        self.cohort=BATCHED if self.batched else NAMES
        super().__init__(*args,names=names,**kwargs)


class ProducerBinding(shared.ProducerBinding):
    def __init__(self,runner,target,ops):
        super().__init__(runner,target,ops)
        self.adapter=Session


def verify_group(rows,members):
    shared.verify_group(rows,members,inputs=True)
