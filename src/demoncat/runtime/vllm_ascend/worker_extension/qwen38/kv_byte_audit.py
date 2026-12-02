"""Same-device exact non-target byte proof, including audit memory in the cap."""
import torch
from fault_injection.sites.mla28 import require


class KVByteAudit:
    def __init__(self,key,value,key_intervals,value_intervals,*,held_bytes,new_bytes,maximum_bytes):
        self.caches=(key,value);self.intervals=(key_intervals,value_intervals)
        self.bytes=sum(t.numel()*t.element_size() for t in self.caches)
        self.total_reserved=held_bytes+new_bytes+self.bytes
        require(0<self.total_reserved<=maximum_bytes,'KV_AUDIT_AND_LEASE_BUDGET_EXCEEDED')
        self.before=tuple(t.detach().clone() for t in self.caches)

    def finish(self):
        compared=[]
        for cache,old,intervals in zip(self.caches,self.before,self.intervals):
            width=cache.shape[-2]*cache.shape[-1]*cache.element_size();block=cache.shape[1]
            current=cache.reshape(-1).view(torch.uint8);saved=old.reshape(-1).view(torch.uint8)
            spans=sorted(((p*block+a)*width,(p*block+b)*width) for p,a,b in intervals)
            cursor=0;count=0
            for start,end in spans+[(current.numel(),current.numel())]:
                require(cursor<=start<=end<=current.numel(),'KV_AUDIT_INTERVAL_INVALID')
                require(torch.equal(current[cursor:start],saved[cursor:start]),'KV_NON_TARGET_BYTE_MISMATCH')
                count+=start-cursor;cursor=end
            compared.append(count)
        self.before=()
        return dict(method='SAME_STREAM_DEVICE_UINT8_EXACT',key_non_target_exact=True,value_non_target_exact=True,
            compared_bytes=compared,audit_snapshot_bytes=self.bytes,total_reserved_bytes=self.total_reserved,
            key_excluded_intervals=self.intervals[0],value_excluded_intervals=self.intervals[1])
