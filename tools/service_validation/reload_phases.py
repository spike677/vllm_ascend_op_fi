"""Validate phase boundaries of a sealed no-fault native reload diagnostic."""
from collections import Counter
from hashlib import sha256
import json

from .reload_review import check


class KernelIntervals:
    """Track host submission separately from device completion and restore."""

    def __init__(self):
        self.layer=self.owner=self.pending=self.before=None
        self.next={'before_materialize'}
        self.counts=Counter()
        self.last=self.previous=None

    def start(self,entry,prior):
        phase=entry['phase']
        check(self.pending is None and phase in self.next and entry['prior']==prior,
              'TRACE_KERNEL_ORDER')
        identity=(entry['order'],entry['path'],entry['cls'])
        if phase=='before_materialize':
            check(self.owner is None and entry['replay']==0 and entry['buffered']>0
                  and (self.last is None or entry['order']>self.last['order']),'TRACE_KERNEL_LAYER')
            self.owner=identity
            self.layer=entry
        check(identity==self.owner,'TRACE_KERNEL_OWNER')
        if phase=='after_materialize':
            check(entry['replay']==0,'TRACE_KERNEL_REPLAY')
        elif phase=='replay_progress':
            check(entry['replay']>0 and entry['replay']<self.layer['buffered'] and
                  entry['replay']==self.last['replay']+128,'TRACE_KERNEL_PREFIX')
        elif phase!='before_materialize':
            check(entry['replay']==self.layer['buffered'],'TRACE_KERNEL_REPLAY')
        if phase=='before_restore_copy':
            check(entry['kind'] in ('parameter','buffer') and entry['name']
                  and all(isinstance(entry[k],dict) and not entry[k]['meta']
                          and entry[k]['bytes']>=0 for k in ('src','dst')),'TRACE_RESTORE_METADATA')
        if phase=='after_restore_copy':
            check(self.before and entry['source_event']==self.previous,'TRACE_RESTORE_REFERENCE')
        self.pending=entry

    def done(self,entry):
        check(self.pending and self.pending['seq']==entry['token'],'TRACE_KERNEL_FENCE')
        phase=self.pending['phase']
        self.counts[phase]+=1
        if phase=='before_materialize':
            self.next={'after_materialize','after_replay'}
        elif phase in ('after_materialize','replay_progress'):
            self.next={'replay_progress','after_replay'}
        elif phase=='after_replay':
            self.next={'before_quant','after_postprocess'}
        elif phase=='before_quant':
            self.next={'before_nz','after_postprocess'}
        elif phase=='before_nz':
            self.next={'w13_nz'}
        elif phase=='w13_nz':
            self.next={'w2_nz'}
        elif phase=='w2_nz':
            self.next={'w13_packed','w4_return'}
        elif phase=='w13_packed':
            self.next={'w4_return'}
        elif phase=='w4_return':
            self.next={'after_postprocess'}
        elif phase in ('after_postprocess','after_restore_copy'):
            self.next={'before_restore_copy','before_rebind'}
            self.before=None
        elif phase=='before_restore_copy':
            self.next={'after_restore_copy'}
            self.before=self.pending
        elif phase=='before_rebind':
            self.next={'layer_complete'}
        elif phase=='layer_complete':
            self.next={'before_materialize'}
            self.layer=self.owner=None
        self.previous=entry['seq']
        self.last=self.pending
        self.pending=None

    def summary(self,normal):
        if normal:
            check(self.owner is None and not self.pending and self.counts['layer_complete']
                  and self.counts['after_restore_copy']>0,'TRACE_KERNEL_INCOMPLETE')
        return dict(last_completed=self.last,unfinished_sync=self.pending,
                    restore_submitted_after=self.before,completed=dict(self.counts))


def read_trace(raw, before, sources):
    """Return observed copy intervals. A pending interval does not identify a root cause."""
    rows = [json.loads(line) for line in raw.splitlines()]
    check(rows and rows[0]['event']=='begin' and rows[-1]['event']=='closed','TRACE_INCOMPLETE')
    start, end = rows[0], rows[-1]
    intervals=KernelIntervals() if start['diagnostic']=='kernel-phases-v2' else None
    check((intervals is not None or start['diagnostic']=='copy-phases-v1') and start['sources']==sources and
          start['qualification_granted'] is False and before['phase']=='before' and
          before['writes_by_tester']==0 and before['synchronized'] is True and
          start['service']==before['run'] and
          all(start[k]==before[k] for k in ('rank','boot','operation')),'TRACE_IDENTITY')
    check(end['monitoring_released'] is True,'TRACE_MONITOR')
    active = replay = copy = sync = prior = None
    gate = 'materialize'
    seen = Counter()
    for i,item in enumerate(rows):
        check(item['seq']==i and (not i or item['t']>=rows[i-1]['t']),'TRACE_ORDER')
        if i in (0,len(rows)-1):
            continue
        event=item['event']
        seen[event]+=1
        if event in ('fence_begin','fence_end'):
            check(intervals is not None and sync is None,'TRACE_UNEXPECTED_FENCE')
            if event=='fence_begin':
                intervals.start(item,prior)
            else:
                intervals.done(item)
                prior=i
            continue
        check(not intervals or not intervals.pending,'TRACE_KERNEL_MISSING_END')
        if event=='materialize':
            check(active is None and gate=='materialize' and item['path'] and item['buffered']>0,
                  'TRACE_OWNER')
            active=item
            replay=None
            gate='materialized'
        elif event=='replay':
            check(gate=='body' and active and item['order']==active['order'] and
                  item['path']==active['path'] and item['replay']==active['replay']+1,
                  'TRACE_REPLAY')
            active['replay']+=1
            replay=item
        elif event=='copy':
            check(gate=='body' and replay and (item['order'],item['path'],item['replay'])==
                  (replay['order'],replay['path'],replay['replay']),'TRACE_COPY')
            copy=item
            gate='before_copy'
        elif event=='sync_begin':
            check(sync is None and gate in ('materialized','before_copy','after_copy')
                  and gate==item['stage'] and item['prior']==prior, 'TRACE_BARRIER')
            sync=gate
        elif event=='sync_complete':
            check(sync is not None and sync==item['stage'],'TRACE_SYNCHRONIZATION')
            gate='need_return' if sync=='before_copy' else 'body'
            if sync=='after_copy':
                copy=None
            sync=None
            prior=i
        elif event=='copy_return':
            check(gate=='need_return' and copy and item['slot']==copy['seq'],'TRACE_RETURN')
            gate='after_copy'
        elif event=='layer_return':
            check(gate=='body' and active and item['order']==active['order'] and
                  item['path']==active['path'] and item['replay']==active['replay']==active['buffered']
                  and item.get('processed_inputs') is True,'TRACE_LAYER')
            active=replay=None
            gate='materialize'
        else:
            raise ValueError('TRACE_EVENT')
    check(end['prior']==prior and end['pending']==(None if copy is None else copy['seq']) and
          end['counts'].get('copies_entered',0)==seen['copy'] and
          end['counts'].get('copies_completed',0)==seen['copy']-int(copy is not None),'TRACE_PENDING')
    if end['normal_return']:
        check(active is None and sync is None and seen['layer_return']>0 and seen['copy']>0,
              'TRACE_EMPTY_OR_PENDING')
    result=dict(rank=start['rank'],trace_sha256=sha256(raw).hexdigest(),events=len(rows),
                normal_return=end['normal_return'],counts=end['counts'],observed=dict(seen),
                prior_completed_sync=prior,outstanding_sync=sync,next_event=gate,
                incomplete_layer=active,latest_replay=replay,pending_copy=copy,
                root_cause_confirmed=False,qualification_granted=False)
    if intervals:
        result['kernel_intervals']=intervals.summary(end['normal_return'])
    return result
