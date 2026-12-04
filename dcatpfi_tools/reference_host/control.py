"""Fixed-size aggregate control state; no per-site tensors or event arrays."""
from collections import deque
from copy import deepcopy
import hashlib,threading
from .evidence import encoded

COUNTERS=('observed','eligible','attempted','applied','changed','consumed','restored','failed')
LIMIT=256*1024

def short(value,limit=512):
    text=str(value)
    return text if len(text)<=limit else text[:limit]+' [truncated; full evidence retained]'

class ControlState:
    def __init__(self,store):
        self.store=store;self.lock=threading.RLock();self.recent=deque(maxlen=32)
        self.ranks={rank:dict(rank=rank,known=False,counters={k:0 for k in COUNTERS},bytes_restored=True)
                    for rank in range(store.metadata['rank_count'])}
        self.completed=0;self.injected=0;self.first_failure=None;self.archive=None
    def known_empty(self,ranks):
        with self.lock:
            for rank in ranks:self.ranks[rank]['known']=True
    def unknown(self,ranks,error):
        with self.lock:
            for rank in ranks:self.ranks[rank]['known']=False
            self.failure('C',error)
    def failure(self,classification,error):
        with self.lock:
            if self.first_failure is None:self.first_failure=dict(classification=classification,message=short(error,1024))
            self.store.protect(classification)
    def append(self,request):
        """Persist before acknowledging the caller's Worker cursor."""
        entries=request['ranks'];seen=set()
        for item in entries:
            rank=item['rank']
            if rank not in self.ranks or rank in seen:raise ValueError('EVIDENCE_RANK_SET_INVALID')
            seen.add(rank);coverage=item['coverage']
            if any(type(coverage.get(k)) is not int or coverage[k]<0 for k in COUNTERS):raise ValueError('EVIDENCE_COUNTER_INVALID')
            self.store.append(rank,dict(request_id=request['request_id'],evidence=item))
        if seen!=set(self.ranks):raise ValueError('EVIDENCE_RANK_MISSING')
        with self.lock:
            totals={k:0 for k in COUNTERS}
            for item in entries:
                state=self.ranks[item['rank']];state['known']=True
                for key in COUNTERS:
                    state['counters'][key]+=item['coverage'][key];totals[key]+=item['coverage'][key]
                state['bytes_restored']=state['bytes_restored'] and item.get('bytes_restored') is True
                safe_skip=(item.get('injection_complete') is False
                    and item.get('status') in ('NOT_INJECTED','PARTIALLY_INJECTED')
                    and item.get('bytes_restored') is True
                    and item['coverage']['applied']==item['coverage']['consumed']==item['coverage']['restored'])
                if item['coverage']['failed'] or item.get('reasons') and not safe_skip:
                    self.failure('UNCLASSIFIED',dict(rank=item['rank'],reasons=item.get('reasons'),failed=item['coverage']['failed']))
            self.completed+=1
            if any(item['coverage']['applied']>0 for item in entries):self.injected+=1
            self.recent.append(dict(request_id=short(request['request_id'],128),coverage=totals,
                skipped_reasons=sorted({short(reason) for item in entries for reason in item.get('reasons',[])})))
    def recovery_rows(self):
        with self.lock:
            return [dict(rank=rank,coverage=deepcopy(row['counters']),
                         bytes_restored=row['known'] and row['bytes_restored'])
                    for rank,row in self.ranks.items()]
    def view(self,*,enabled,mode,environment_status,qualified,recovery=None,model_failure=None):
        with self.lock:
            rows=[dict(rank=rank,state='KNOWN' if r['known'] else 'UNKNOWN',
                       counters=deepcopy(r['counters']) if r['known'] else None) for rank,r in self.ranks.items()]
            known=[r['counters'] for r in self.ranks.values() if r['known']]
            total={k:sum(r[k] for r in known) for k in COUNTERS}
            minima={k:min((r[k] for r in known),default=None) for k in COUNTERS}
            maxima={k:max((r[k] for r in known),default=None) for k in COUNTERS}
            anomalies=[]
            for row in rows:
                c=row['counters']
                reasons=['UNREACHABLE_OR_UNOBSERVED'] if c is None else (
                    ['FAILED_CALLS'] if c['failed'] else [])
                if c is not None and any(minima[k]!=maxima[k] for k in COUNTERS):reasons.append('COUNTERS_DIFFER')
                if reasons:anomalies.append(dict(rank=row['rank'],reasons=reasons))
            result=dict(owner=self.store.metadata['owner'],mechanism=self.store.metadata['mechanism'],
                mode=mode,environment_status=environment_status,product_qualified=qualified,enabled=enabled,
                counts=dict(known_rank_total=total,complete=len(known)==len(rows),minimum=minima,maximum=maxima),
                ranks=rows,anomalous_ranks=anomalies[:64],additional_anomalous_ranks=max(0,len(anomalies)-64),
                completed_requests=self.completed,injected_requests=self.injected,recent_requests=list(self.recent),
                first_failure=deepcopy(self.first_failure),recovery=deepcopy(recovery),
                recovery_state=(model_failure or {}).get('classification') or (
                    'C' if (model_failure or {}).get('recovery_required') else
                    'B' if any(r.get('classification')=='B' for r in (model_failure or {}).get('ranks',[])) else
                    'A' if (model_failure or {}).get('item_status')=='FAILED' else
                    (self.first_failure or {}).get('classification','NORMAL')),
                recovery_required=(model_failure or {}).get('recovery_required',False),
                model_failure=(dict(item_status=model_failure.get('item_status'),recovery_required=model_failure.get('recovery_required'),
                    affected_request_ids=[short(x,256) for x in model_failure.get('affected_request_ids',[])[:32]],
                    error=short(model_failure.get('error',''),1024),ranks=[dict(rank=r.get('rank'),classification=r.get('classification')) for r in model_failure.get('ranks',[])[:64]]) if model_failure else None),
                readiness=dict(ready=not (model_failure or {}).get('recovery_required',False),http_status=503 if (model_failure or {}).get('recovery_required') else 200),
                evidence=dict(session=str(self.store.path),records=self.store.records,archive=self.archive),
                control_limit_bytes=LIMIT)
            if len(encoded(result))>=LIMIT:raise ValueError('REFERENCE_CONTROL_BOUND_EXCEEDED')
            return result

class EvidenceRequests:
    """ProductClient's append sink and exact cumulative recovery proof.

    The parent client's existing restore gate iterates this aggregate, so older
    requests never disappear from the bytes-restored/failed checks.
    """
    def __init__(self,state):self.state=state
    def append(self,value):self.state.append(value)
    def __iter__(self):return iter([dict(request_id='CUMULATIVE_ALL_REQUESTS',ranks=self.state.recovery_rows())])
    def __deepcopy__(self,memo):return list(self)
    def __len__(self):return self.state.completed
