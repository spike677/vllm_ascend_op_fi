"""Validate phase boundaries of a sealed no-fault native reload diagnostic."""
from collections import Counter
from hashlib import sha256
import json

from .reload_review import check


def read_trace(raw, before, sources):
    """Return observed copy intervals. A pending interval does not identify a root cause."""
    rows = [json.loads(line) for line in raw.splitlines()]
    check(rows and rows[0]['event']=='begin' and rows[-1]['event']=='closed','TRACE_INCOMPLETE')
    start, end = rows[0], rows[-1]
    check(start['diagnostic']=='copy-phases-v1' and start['sources']==sources and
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
    return dict(rank=start['rank'],trace_sha256=sha256(raw).hexdigest(),events=len(rows),
                normal_return=end['normal_return'],counts=end['counts'],observed=dict(seen),
                prior_completed_sync=prior,outstanding_sync=sync,next_event=gate,
                incomplete_layer=active,latest_replay=replay,pending_copy=copy,
                root_cause_confirmed=False,qualification_granted=False)
