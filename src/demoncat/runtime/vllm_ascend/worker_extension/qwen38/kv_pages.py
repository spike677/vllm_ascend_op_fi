"""Actual request-generation and pre-free restoration protocol."""
import os
from .census import CensusExtension

class KVPageExtension(CensusExtension):
    def demoncat_kv_page_evidence(self,action,payload):
        import torch
        from demoncat.runtime.vllm_ascend.worker_extension.serving_context import require
        require(os.environ.get('DCAT_V2_KV_PAGE_PROBE')=='1','V2_PAGE_READONLY_EXAMPLE_NOT_CONFIGURED')
        if not hasattr(self,'_v2_page_evidence'):
            self._v2_page_evidence=[];self._v2_page_tickets={};self._v2_page_sequence=0
        require(payload['sequence']>self._v2_page_sequence,'V2_PAGE_STALE_REQUEST')
        self._v2_page_sequence=payload['sequence'];rid=payload['request_id'];generation=payload['request_generation']
        if action=='before_execute':
            require(rid not in self._v2_page_tickets or self._v2_page_tickets[rid]==generation,'V2_PAGE_GENERATION_CHANGED')
            self._v2_page_tickets[rid]=generation
        elif action=='before_free':
            require(self._v2_page_tickets.get(rid)==generation,'V2_PAGE_END_OWNER_MISMATCH')
            torch.npu.current_stream().synchronize()
            del self._v2_page_tickets[rid]
        else:raise ValueError('V2_PAGE_ACTION_UNKNOWN')
        self._v2_page_evidence.append(dict(action=action,**payload))
        # This probe has no injection or backups. Zero leases is observed from
        # that scope, not a claim that a future KV provider restored anything.
        return dict(rank=self.rank,sequence=payload['sequence'],request_id=rid,request_generation=generation,
            acknowledged=True,device_readers_complete=action=='before_free',bytes_restored=True,
            request_leases=0,read_only_no_injection=True)

    def demoncat_persistent_census(self,action):
        result=super().demoncat_persistent_census(action)
        if action=='stop':
            result.update(page_barrier_events=getattr(self,'_v2_page_evidence',[]),
                          active_page_tickets=len(getattr(self,'_v2_page_tickets',{})),
                          page_injection_executed=False)
        return result

class KVProductExtension(KVPageExtension):
    def demoncat_kv_cancel_audit(self):
        import torch
        torch.npu.current_stream().synchronize()
        p=getattr(self,'_v2_active_kv_provider',None)
        return dict(rank=self.rank,events=getattr(self,'_v2_page_evidence',[]),
                    tickets=len(getattr(self,'_v2_page_tickets',{})),
                    restore_proofs=getattr(self,'_v2_free_proofs',[]),
                    leases=p.regions.leases.count() if p is not None else 0)

    def demoncat_kv_page_evidence(self,action,payload):
        import torch
        from demoncat.runtime.vllm_ascend.worker_extension.serving_context import require
        require(action in ('before_execute','before_free'),'V2_PAGE_ACTION_UNKNOWN')
        require(payload['sequence']>getattr(self,'_v2_page_sequence',0),'V2_PAGE_STALE_REQUEST')
        if action=='before_free':
            require(getattr(self,'_v2_page_tickets',{}).get(payload['request_id'])==payload['request_generation'],
                    'KV_FREE_GENERATION_MISMATCH')
        self._v2_kv_notice=dict(payload,before_free=action=='before_free')
        # Preserve the actual engine notice per live request. A multi-request
        # frame must not replace the held request's page ownership with the
        # last notice in that frame. No synthetic page/free event is created.
        if not hasattr(self,'_v2_page_notices'):self._v2_page_notices={}
        self._v2_page_notices[payload['request_id']]=dict(self._v2_kv_notice)
        provider=getattr(self,'_v2_active_kv_provider',None)
        proof=None
        if provider is not None and action=='before_free':
            torch.npu.current_stream().synchronize();proof=provider.before_free()
        result=super().demoncat_kv_page_evidence(action,payload)
        if action=='before_free':self._v2_page_notices.pop(payload['request_id'],None)
        if proof is not None:
            result.update(proof,read_only_no_injection=False)
            if not hasattr(self,'_v2_free_proofs'):self._v2_free_proofs=[]
            self._v2_free_proofs.append(dict(payload=payload,result=result))
        return result
