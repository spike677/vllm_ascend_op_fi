"""One immutable private activation packet, joined to each declared consumer.

The producer runs once. Consumers must read the exact full packet or its
declared leading-row view; completion means the real numeric reader returned.
"""
from dataclasses import dataclass, replace
import torch
from .prepared_linear import pair, tensor_identity


@dataclass
class SharedRecord:
    packet: object
    original: object
    source: torch.Tensor
    context: tuple
    consumers: dict
    snapshots: tuple
    identities: tuple
    active: set
    completed: dict
    bytes: int


class SharedPreparedLedger:
    def __init__(self, limit=64, byte_limit=64*1024*1024):
        if type(limit) is not int or not 1<=limit<=256:raise ValueError('SHARED_PREPARED_LIMIT')
        if type(byte_limit) is not int or not 1<=byte_limit<=64*1024*1024:raise ValueError('SHARED_PREPARED_BUDGET')
        self.limit,self.byte_limit=limit,byte_limit
        self.records={};self.bytes=0;self.sequence=0

    def produce(self, value, source, *, declared_type, producer, consumers, owner, generation, frame, request_ids, transform):
        q,s,dtype=pair(value,declared_type)
        ids=tuple(request_ids)
        if (not owner or type(generation) is not int or generation<1 or type(frame) is not int or frame<1
                or not ids or len(ids)!=len(set(ids)) or any(type(i) is not str or not i for i in ids)):
            raise ValueError('SHARED_PREPARED_CONTEXT')
        if (not isinstance(source,torch.Tensor) or source.shape!=q.shape or source.dtype!=dtype
                or source.device!=q.device or not source.is_contiguous()):raise ValueError('SHARED_PREPARED_SOURCE')
        if (type(consumers) is not dict or not 2<=len(consumers)<=8 or producer not in consumers
                or consumers[producer]!='full' or any(type(k) is not str or not k or v not in ('full','prefix') for k,v in consumers.items())):
            raise ValueError('SHARED_PREPARED_CONSUMERS')
        context=(producer,owner,generation,frame,ids)
        if context in self.records or len(self.records)>=self.limit:raise ValueError('SHARED_PREPARED_DUPLICATE_OR_CAPACITY')
        # Include original input snapshots and the private packet before allocation.
        if not q.is_contiguous() or not s.is_contiguous():raise ValueError('SHARED_PREPARED_CONTIGUOUS_REQUIRED')
        required=3*(q.numel()*q.element_size()+s.numel()*s.element_size())+source.numel()*source.element_size()
        if self.bytes+required>self.byte_limit:raise ValueError('SHARED_PREPARED_BYTE_BUDGET')
        changed_q,changed_s=transform(source,q,s)
        if (not isinstance(changed_q,torch.Tensor) or not isinstance(changed_s,torch.Tensor)
                or changed_q.shape!=q.shape or changed_q.dtype!=q.dtype or changed_q.device!=q.device
                or changed_s.shape!=s.shape or changed_s.dtype!=s.dtype or changed_s.device!=s.device):
            raise ValueError('SHARED_PREPARED_TRANSFORM_LAYOUT')
        # Never modify the framework packet in place, even for scale-only faults.
        packet=replace(value,quantized=changed_q.contiguous().clone(),scale=changed_s.contiguous().clone())
        pq,ps,_=pair(packet,declared_type)
        self.records[context]=SharedRecord(packet,value,source,context,dict(consumers),
            (q.clone(),s.clone(),source.clone(),pq.clone(),ps.clone()),
            tuple(tensor_identity(t) for t in (q,s,source,pq,ps)),set(),{},required)
        self.bytes+=required;self.sequence+=1
        return packet

    def begin(self, value, *, declared_type, consumer, owner, generation, frame, request_ids):
        q,s,_=pair(value,declared_type)
        matches=[]
        for key,record in self.records.items():
            pq,ps,_=pair(record.packet,declared_type)
            if consumer in record.consumers and q.data_ptr()==pq.data_ptr() and s.data_ptr()==ps.data_ptr():matches.append((key,record))
        if len(matches)!=1:raise ValueError('SHARED_PREPARED_PRODUCER_JOIN')
        key,record=matches[0]
        if record.context[1:]!=(owner,generation,frame,tuple(request_ids)):raise ValueError('SHARED_PREPARED_CONTEXT_CHANGED')
        if consumer in record.active or consumer in record.completed:raise ValueError('SHARED_PREPARED_DUPLICATE_CONSUMER')
        pq,ps,_=pair(record.packet,declared_type);oq,os,_=pair(record.original,declared_type)
        tensors=(oq,os,record.source,pq,ps)
        if record.identities!=tuple(tensor_identity(t) for t in tensors):raise ValueError('SHARED_PREPARED_STORAGE_CHANGED')
        if any(not torch.equal(t.view(torch.uint8),old.view(torch.uint8)) for t,old in zip(tensors,record.snapshots)):
            raise ValueError('SHARED_PREPARED_BYTES_CHANGED')
        rows=q.shape[0]
        if record.consumers[consumer]=='full' and rows!=pq.shape[0]:raise ValueError('SHARED_PREPARED_FULL_ROWS_REQUIRED')
        if not 0<rows<=pq.shape[0] or tensor_identity(q)!=tensor_identity(pq[:rows]) or tensor_identity(s)!=tensor_identity(ps[:rows]):
            raise ValueError('SHARED_PREPARED_PREFIX_UNPROVEN')
        record.active.add(consumer)
        return key,record.snapshots[2][:rows],q,s

    def complete(self, key, consumer, *, numeric_calls):
        record=self.records.get(key)
        if record is None or consumer not in record.active:raise ValueError('SHARED_PREPARED_CONSUMER_NOT_ACTIVE')
        if type(numeric_calls) is not int or numeric_calls!=1:raise ValueError('SHARED_PREPARED_ONE_REAL_QMM_REQUIRED')
        record.active.remove(consumer);record.completed[consumer]=numeric_calls
        result=dict(producer=record.context[0],consumers=dict(record.completed),complete=len(record.completed)==len(record.consumers))
        if result['complete']:
            self.bytes-=record.bytes;del self.records[key]
        return result

    def assert_empty(self):
        if self.records:raise ValueError('SHARED_PREPARED_CONSUMER_INCOMPLETE')

    def abort(self,key,consumer):
        record=self.records.get(key)
        if record is not None:record.active.discard(consumer)

    def clear_after_recovery(self):
        if any(r.active for r in self.records.values()):raise ValueError('SHARED_PREPARED_READER_INFLIGHT')
        self.records.clear();self.bytes=0
