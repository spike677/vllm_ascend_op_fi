"""One private original scale per request, scoped to one bound physical producer."""
from collections import Counter
from dataclasses import dataclass

import torch

from .quant_squeeze import validate_spans


def require(ok, reason):
    if not ok:
        raise ValueError('SCALE_PREDECESSOR_' + reason)


@dataclass(frozen=True)
class Read:
    original: torch.Tensor
    operand: torch.Tensor
    changes: tuple
    counts: dict


def predecessor(scale, positions, spans, preceding, *, vector=False):
    """Use original p-1 or keep p. The request axis excludes every padding row."""
    validate_spans(spans, len(scale))
    n = spans[-1].stop
    require((scale.ndim==2 and scale.shape[1]>0 if vector else scale.shape in ((len(scale),), (len(scale), 1))) and scale.is_contiguous()
            and scale.dtype == torch.float32 and positions.shape == (n,)
            and positions.dtype in (torch.int32, torch.int64) and positions.device == scale.device
            and spans[0].start == 0 and all(a.stop == b.start for a,b in zip(spans,spans[1:])),
            'AXIS')
    current = (scale if vector else scale.view(-1))[:n]
    # Never shift a whole batch. Each slice begins with either its own prior
    # tail or an invalid position. No device scalar reads inside this loop.
    donor, previous, past = [], [], []
    for span in spans:
        a,b = span.start,span.stop
        tail = preceding.get(span.sequence)
        if tail is None:
            pos, value = positions.new_full((1,), -1), current[a:a+1]
        else:
            pos, value = tail
            require(pos.shape == (1,) and value.shape == current[:1].shape and pos.device == value.device == scale.device
                    and pos.dtype == positions.dtype and value.dtype == scale.dtype, 'TAIL')
        donor.extend((value, current[a:b-1]))
        previous.extend((pos, positions[a:b-1]))
        past.append(a)
    source = torch.cat(donor)
    continuous = (positions > 0) & (torch.cat(previous) == positions - 1)
    valid = torch.isfinite(source) & torch.isfinite(current) & (source > 0) & (current > 0)
    if vector:
        valid = valid.all(1)
    usable = continuous & valid
    changed = usable & ((source != current).any(1) if vector else source != current)
    first = torch.tensor(past, dtype=torch.long, device=scale.device)
    # Count equal-value deliveries separately. Nonpositive or nonfinite
    # scales never become new operands. Keep the original bits on those rows.
    metrics = {'no_donor': ~continuous, 'invalid_scale': continuous & ~valid,
               'same_scale': usable & ~changed, 'changed_scale': changed,
               'cross_step': usable.index_select(0, first),
               'cross_changed': changed.index_select(0, first),
               'bad_position': positions < 0}
    changes = tuple(changed[s.start:s.stop] for s in spans)
    metrics['changed_requests'] = torch.stack([c.any() for c in changes])
    values = torch.stack([m.sum() for m in metrics.values()]).cpu().tolist()
    counts = dict(zip(metrics, values, strict=True))
    require(not counts.pop('bad_position'), 'POSITION')
    private = scale.clone()
    (private if vector else private.view(-1))[:n].copy_(torch.where(usable[:,None] if vector else usable, source, current))
    return Read(scale, private, changes, counts)


class History:
    """Never reuse a tail across sessions, request lifetimes, slots or producers."""
    def __init__(self, pairs, capacity):
        self.pairs = dict(pairs)
        readers = [p for pair in self.pairs.items() for p in pair if p is not None]
        require(self.pairs and len(pairs)==len(self.pairs) and len(readers)==len(set(readers))
                and type(capacity) is int and capacity > 0, 'IDENTITY')
        self.capacity = capacity
        self.totals = {main:Counter() for main in self.pairs}
        self.last = {}
        self.lifetimes = {}
        self.serial = 0
        self._reset()

    def _reset(self):
        self.positions = self.stream = self.spans = self.pending = None
        self.slots = {}
        self.tails = {}

    def clear(self):
        self.last.clear()
        self.lifetimes.clear()
        self._reset()

    def retire(self, scheduler):
        require(self.positions is self.pending is None, 'UNCOMMITTED')
        finished, preempted = scheduler.finished_req_ids, scheduler.preempted_req_ids
        new = scheduler.scheduled_new_reqs
        require(isinstance(finished, (set, frozenset)) and isinstance(new, (list, tuple))
                and (preempted is None or isinstance(preempted, (set, frozenset))), 'LIFECYCLE')
        ids = [r.req_id for r in new]
        retired = set(finished).union(preempted or (), ids)
        require(len(set(ids)) == len(ids) and all(type(k) is str and k for k in retired), 'REGISTRATION')
        for key in retired:
            self._forget(key)

    def _forget(self, key):
        if self.lifetimes.pop(key, None) is not None:
            for main in self.pairs:
                self.last.pop((main,key),None)

    def prepare(self, batch, rows, spans, stream):
        n = spans[-1].stop
        pos = batch.positions
        require(self.positions is None and stream is not None and isinstance(pos, torch.Tensor)
                and pos.ndim == 1 and pos.numel() >= n and pos.dtype in (torch.int32,torch.int64)
                and rows['request_ids'] == [s.sequence for s in spans], 'BATCH')
        slots = dict(rows['request_to_state_slot'])
        require(set(slots) == set(rows['request_ids']) and len(slots) <= self.capacity
                and len(set(slots.values())) == len(slots)
                and all(type(k) is int and k >= 0 for k in slots.values()), 'SLOTS')
        owners = {v:k for k,v in slots.items()}
        for key,(slot,_) in tuple(self.lifetimes.items()):
            if slots.get(key,slot) != slot or owners.get(slot,key) != key:
                self._forget(key)
        for key,slot in slots.items():
            if key not in self.lifetimes:
                self.serial += 1
                self.lifetimes[key] = (slot,self.serial)
        require(len(self.lifetimes) <= self.capacity,'RESIDENCY')
        self.positions = pos[:n].detach().clone()
        self.stream, self.spans, self.slots = stream, tuple(spans), slots

        self.tails = {s.sequence:self.positions[s.stop-1:s.stop].clone() for s in spans}
        self.pending = {}

    def plan(self, main, scale, spans, stream, *, vector=False):
        require(self.positions is not None and main in self.pairs and main not in self.pending
                and self.spans == tuple(spans) and self.stream == stream, 'FRAME')
        before = {}
        for key in self.slots:
            if (main,key) in self.last:
                token,prior_stream,position,value = self.last[main,key]
                require(token == self.lifetimes[key] and stream == prior_stream, 'STALE_TAIL')
                before[key] = position,value
        delivery = predecessor(scale,self.positions,spans,before,vector=vector)
        # Save originals only. Their lifetime is independent of both the DQ
        # packet and the prepared input buffer. Positions are shared read-only.
        tails = {(main,s.sequence):(self.lifetimes[s.sequence],stream,
                 self.tails[s.sequence],(scale.detach() if vector else scale.detach().view(-1))[s.stop-1:s.stop].clone())
                 for s in spans}
        self.pending[main] = (tails, delivery.counts)
        return delivery

    def local(self, main):
        # Two local DQs do not provide a shared packet or a continuous donor.
        require(self.positions is not None and main in self.pairs and main not in self.pending,
                'LOCAL')
        self.pending[main] = None

    def commit(self):
        require(self.positions is not None and self.pending.keys()==self.pairs.keys(), 'UNPREPARED')
        # The outer fence has now checked all producers and both readers.
        for main,item in self.pending.items():
            totals=self.totals[main]
            if item is None:
                for key in self.slots:
                    self.last.pop((main,key),None)
                totals.update(local_steps=1, local_rows=len(self.positions))
            else:
                tails,counts=item
                self.last.update(tails)
                totals.update(counts)
                totals.update({'shared_steps' if self.pairs[main] is not None else 'single_steps':1},
                              target_rows=len(self.positions),changed_steps=int(counts['changed_scale']>0))
        self._reset()

    def report(self):
        return dict(retained=len(self.last), pending=self.pending is not None,
                    prepared=self.positions is not None, live_requests=len(self.lifetimes),
                    registrations=self.serial, producers={main:dict(index=index, **self.totals[main])
                    for main,index in self.pairs.items()})
