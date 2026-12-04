"""Worker-owned records for requests outside a single-request injection frame.

No tensor access, new inference, collective or qualification grant. A previously
injected prefix retains its original counters; the remaining request is skipped.
"""
from copy import deepcopy
from .continuous_binding import digest
from fault_injection.product_contract import summarize_request

def unsupported_frame(facts,*,visual=False):
    reasons=[]
    for name,value in (('request_count',1),('single_chunk',True),('fresh_cache',True)):
        if type(facts.get(name))is not type(value) or facts[name]!=value:
            reasons.append('BUSINESS_FRAME_'+name.upper()+'_NOT_SUPPORTED')
    if visual and (facts.get('image_count')!=1 or facts.get('image_size')!=[64,64]):
        reasons.append('BUSINESS_FRAME_VISUAL_INPUT_NOT_SUPPORTED')
    return reasons

class SkippedRequests:
    def __init__(self,rank):
        self.rank=rank;self.pending={}

    def add(self,rid,reason,request=None,prefix=None):
        if rid in self.pending:
            row=self.pending[rid]
            if reason not in row['reasons']:row['reasons'].append(reason)
            return
        row=deepcopy(prefix) if prefix is not None else summarize_request(rid,self.rank,[],skipped=[reason],completed=True)
        row.update(completed=False,injection_complete=False,skip_after_prefix=prefix is not None)
        row['reasons']=list(dict.fromkeys([*row.get('reasons',[]),reason]))
        row['status']='PARTIALLY_INJECTED' if row['coverage']['applied'] else 'NOT_INJECTED'
        prompt=getattr(request,'prompt_token_ids',None)
        valid=type(prompt)is list and all(type(x)is int and x>=0 for x in prompt)
        row.setdefault('prompt_sha256',digest(prompt) if valid else None)
        row.setdefault('external_request_id',getattr(request,'external_req_id',None))
        row.setdefault('external_request_id_status','OBSERVED' if row['external_request_id'] else 'UNKNOWN')
        row.setdefault('observed_model_steps',0)
        row.setdefault('range_facts',dict(max_tokens=getattr(getattr(request,'sampling_params',None),'max_tokens',None)))
        row.setdefault('resources',dict(leases=0,hooks=0,inflight=0))
        row['skipped_model_steps']=0;self.pending[rid]=row

    def sampled(self,ids):
        finished=[]
        if type(ids)is not list or len(ids)!=len(set(ids)):return finished
        for rid in ids:
            row=self.pending.get(rid)
            if row is None:continue
            row['observed_model_steps']+=1;row['skipped_model_steps']+=1
            limit=row.get('range_facts',{}).get('max_tokens')
            if type(limit)is int and row['observed_model_steps']==limit:finished.append(rid)
        return self.finish(finished,'ACTUAL_SAMPLES_REACHED_REQUEST_MAX_TOKENS')

    def finish(self,ids,reason,*,completed=True):
        rows=[]
        for rid in sorted(set(ids)):
            row=self.pending.pop(rid,None)
            if row is None:continue
            row.update(completed=completed,completion_source=reason)
            rows.append(row)
        return rows
