"""JSON-safe observation, never replacing a tensor or inventing probabilities."""
import math

class NonfiniteResponse(RuntimeError):
    def __init__(self,status,body,seconds):
        self.status=status;self.body=body;self.seconds=seconds
        super().__init__('KV_NONFINITE_RESPONSE:'+body)

def json_observation(value):
    fields=[]
    def visit(x,path):
        if isinstance(x,float) and not math.isfinite(x):
            fields.append(dict(path=path,kind='nan' if math.isnan(x) else 'positive_inf' if x>0 else 'negative_inf'))
            return None
        if isinstance(x,dict):return {k:visit(v,path+'/'+str(k)) for k,v in x.items()}
        if isinstance(x,list):return [visit(v,path+'/'+str(i)) for i,v in enumerate(x)]
        return x
    result=visit(value,'')
    if fields:result['nonfinite_numeric_fields']=fields
    return result

def completion_snapshot(worker,owner):
    provider=worker._v2_active_kv_provider;notice=worker._v2_kv_notice
    leases=[lease for lease in worker._demoncat_worker_fault_runtime._leases.values() if lease.provider is provider]
    if len(leases)!=1 or leases[0].owner!=owner:raise RuntimeError('KV_COMPLETION_PUBLIC_OWNER_MISMATCH')
    lease=leases[0]
    if provider._ticket!=(lease.native_owner,lease.generation):raise RuntimeError('KV_COMPLETION_PROVIDER_OWNER_MISMATCH')
    if provider.current_request!=notice['request_id']:raise RuntimeError('KV_COMPLETION_CURRENT_REQUEST_MISMATCH')
    return dict(rank=worker.rank,owner=lease.owner,provider_owner_join=True,lease_generation=lease.generation,
        request_generation=notice['request_generation'],request_id=notice['request_id'],request_status=notice['request_status'],before_free=notice['before_free'],tickets=len(worker._v2_page_tickets),leases=provider.regions.leases.count(),inflight=provider.inside,bytes_restored=not provider.regions.entries)

def completed_fault_request(proofs,traces,owner):
    if {p.get('rank') for p in proofs}!={0,1} or len(proofs)!=2:raise RuntimeError('KV_COMPLETION_RANKS')
    ids={p.get('request_id') for p in proofs}
    if len(ids)!=1 or not next(iter(ids)):raise RuntimeError('KV_COMPLETION_REQUEST_JOIN')
    if not owner or any(p.get('owner')!=owner for p in proofs) or len({p.get('request_generation') for p in proofs})!=1 or not proofs[0].get('request_generation'):raise RuntimeError('KV_COMPLETION_OWNER_GENERATION')
    for p in proofs:
        if not (p.get('provider_owner_join') is True and p.get('before_free') is True and p.get('request_status') in ('FINISHED_LENGTH_CAPPED','FINISHED_STOPPED') and p.get('tickets')==p.get('leases')==p.get('inflight')==0 and p.get('bytes_restored') is True):raise RuntimeError('KV_COMPLETION_NOT_PROVEN')
    if len(traces)!=2 or {r.get('rank') for r in traces}!={0,1}:raise RuntimeError('KV_TRACE_RANKS')
    for r in traces:
        if any(len(r.get(k,[]))!=16 for k in ['hidden','logits']):raise RuntimeError('KV_SIXTEEN_STEPS_NOT_PROVEN')
    if not any(v.get('finite') is False for r in traces for step in r['logits'] for v in step):raise RuntimeError('KV_NONFINITE_LOGITS_NOT_OBSERVED')
    return next(iter(ids))
