"""Bounded, single-host source receipts for a dedicated DP AllGather.

Two alternating slots per participant. Publish *before* the ordinary score
gather. After that gather, verify both frames and their acknowledgments of
the preceding pair. No wait, new collective or data-plane retry. No raw
ids, scores, weights or token content in the page.
"""
from contextvars import ContextVar
import hashlib
import json
import os
import stat
import struct

from fault_injection.b3.environment import fingerprint
from fault_injection.b3.readonly_v2_rows import request_rows
from fault_injection.b3.service_expert_join import roster
from fault_injection.b3.service_expert_ownership import natural
from fault_injection.b3.service_projection import require


RUNNER='vllm.v1.worker.gpu.model_runner'
# Keep the previous 384 KiB per-writer ceiling, independent of uptime.
# Reserve room for one digest, state slot and count per scheduled request.
# The actual serialized step still has to fit, even for a sparse deployment.
PAGE_BUDGET=384*1024
HEADER=struct.Struct('!32sI')


def checked_capacity(capacity):
    require(natural(capacity) and capacity>0, 'EP_SOURCE_CAPACITY')
    return capacity


def check_slots(slots,count,capacity):
    require(len(slots)==count==len(set(slots))<=checked_capacity(capacity)
            and all(natural(i) and i<capacity for i in slots), 'EP_SOURCE_SLOTS')


# An axis belongs to one synchronous forward, one thread and one session.
# Only the CPU batch metadata is reusable. Positions and real operator
# shapes are rechecked at each call and the cache never owns a device tensor.
STEP_AXIS=ContextVar('expert_step_axis',default=None)


def _axis_key(runner,batch,schedule,capacity):
    import numpy as np
    ids=tuple(batch.req_ids)
    fields=(batch.idx_mapping_np,batch.num_scheduled_tokens,batch.query_start_loc_np)
    inverse=runner.req_states.req_id_to_index
    require(type(batch.req_ids) is list and type(inverse) is dict and
            all(type(x) is np.ndarray and x.ndim==1 and x.dtype.kind in 'iu'
                for x in fields),'EP_INPUT_BATCH')
    slots=tuple(inverse.get(key) for key in ids)
    require(all(type(x) is int for x in (*slots,batch.num_reqs,batch.num_tokens,batch.num_draft_tokens)),
            'EP_INPUT_BATCH')
    return (id(runner),id(batch),capacity,ids,batch.num_reqs,batch.num_tokens,batch.num_draft_tokens,
            slots,tuple((x.dtype.str,x.tobytes()) for x in fields),
            tuple(schedule.num_scheduled_tokens.items()),schedule.total_num_scheduled_tokens)


def ordered(runner,batch,schedule,*,capacity,axis=None):
    cache=STEP_AXIS.get()
    if cache is not None:
        key=_axis_key(runner,batch,schedule,capacity)
        if cache.get('key')==key:
            if axis is not None:
                axis.append(cache['rows'])
            return cache['order']
    observed=request_rows(runner,batch)
    require(observed.get('token_row_status')=='OBSERVED' and observed['status']=='OBSERVED',
            'EP_INPUT_BATCH')
    order=observed['request_ids']
    ranges=observed['token_row_ranges']
    widths=[ranges[key][1]-ranges[key][0] for key in order]
    slots=[observed['request_to_state_slot'][key] for key in order]
    check_slots(slots,len(order),capacity)
    require(dict(zip(order,widths,strict=True))==schedule.num_scheduled_tokens
            and sum(widths)==schedule.total_num_scheduled_tokens,'EP_SOURCE_ORDER')
    result=dict(counts=widths,requests=[hashlib.sha256(rid.encode()).hexdigest() for rid in order],
                slots=slots)
    if cache is not None:
        cache.update(key=key,rows=observed,order=result)
    if axis is not None:
        axis.append(observed)
    return result


def frame_for(frame,runner,*,capacity,axis=None,tp_width=None):
    while frame is not None:
        if (frame.f_code.co_name=='execute_model' and frame.f_globals.get('__name__')==RUNNER
                and frame.f_locals.get('self') is runner):
            local=frame.f_locals
            require(local['is_profile'] is False and type(local['dummy_run']) is bool,'EP_PROFILE')
            schedule=local['scheduler_output']
            n=schedule.total_num_scheduled_tokens
            require(natural(n) and n>0,'EP_SCHEDULE')
            dummy=local['dummy_run']
            batch=local.get('input_batch')
            order=(dict(counts=[n],requests=[hashlib.sha256(b'placeholder').hexdigest()],slots=[])
                   if dummy else ordered(runner,batch,schedule,capacity=capacity,axis=axis))
            result=dict(dummy=dummy,runner=RUNNER,profile=False,total=n,**order)
            physical=getattr(batch,'num_tokens_after_padding',n)
            require(natural(physical) and physical>=n,'EP_RUNNER_PADDING')
            if physical>n:
                from fault_injection.b3.service_q4_row_extent import row_extent
                config=getattr(getattr(runner,'vllm_config',None),'parallel_config',None)
                width=getattr(config,'tensor_parallel_size',None)
                require(natural(width) and width>1 and hasattr(batch,'is_padding') and
                        (tp_width is None or natural(tp_width) and tp_width==width),'EP_RUNNER_PADDING')
                # The cached CPU ordering cannot prove the current mask. Check
                # its source on each padded call, retaining no device tensor.
                proof=row_extent(batch,n,width)
                result.update(total=proof['physical'],
                              runner_extent=dict(proof,tp_width=width,mask='valid_prefix'))
            return result
        frame=frame.f_back
    raise ValueError('EP_MISSING_BATCH')


def available(frames,group,extent,*,capacity):
    """Only a real, ordered local batch can contribute effective rows."""
    require(len(frames)==len(group)==2 and len(set(group))==2 and natural(extent)
            and extent>0 and max(f['total'] for f in frames)==extent,'EP_SOURCE_WIDTH')
    for f in frames:
        check_slots(f['slots'],0 if f['dummy'] else len(f['counts']),capacity)
        require((not f['dummy'] or len(f['counts'])==1) and
                all(isinstance(key,str) and len(key)==64 and
                    all(digit in '0123456789abcdef' for digit in key) for key in f['requests']),
                'EP_SOURCE_SLOTS')
    rows=[dict(frame=f,returned=f['total']) for f in frames]
    return roster(rows,group,extent)


class FrameLog:
    """Per-generation, single-writer metadata. Files live only in host shared memory."""
    def __init__(self,root,epoch,group,rank,limit=None,*,capacity):
        self.capacity=checked_capacity(capacity)
        # Prior callers supplied their sampling limit here. It never bounds a
        # service's step counter or the amount of shared memory we reserve.
        require(natural(rank) and rank in group and len(group)==len(set(group))==2 and all(map(natural,group))
                and (limit is None or (natural(limit) and limit>0))
                and isinstance(epoch,str) and len(epoch)==64,'EP_LOG_SCOPE')
        self.group=tuple(group)
        self.rank=rank
        self.epoch=epoch
        self.slot=min(PAGE_BUDGET//2,max(4096,512+96*capacity))
        self.lengths=[0,0]
        self.receipt=None
        self.acknowledged=0
        self.sent=self.seen=0
        self.paths={r:root/('dcat-ep-'+fingerprint([epoch,self.group,r])) for r in group}
        fd=os.open(self.paths[rank],os.O_RDWR|os.O_EXCL|os.O_CREAT,0o600)
        self.file=os.fdopen(fd,'r+b',buffering=0)
        try:
            self.file.truncate(2*self.slot)
            self.inode=self.check(self.file)
            self.owners={rank:self.inode}
        except BaseException:
            self.file.close()
            self.paths[rank].unlink()
            raise

    def check(self,handle):
        s=os.fstat(handle.fileno())
        require(stat.S_ISREG(s.st_mode) and s.st_nlink==1 and s.st_size==2*self.slot
                and (os.name=='nt' or (s.st_uid==os.geteuid() and not s.st_mode&0o077)),
                'EP_LOG_IDENTITY')
        return s.st_dev,s.st_ino

    def publish(self,step,frame):
        require(not self.file.closed and natural(step) and step==self.sent+1==self.seen+1,'EP_LOG_SEQUENCE')
        # Reuse n-2 only after *both* participants attested to reading it
        # in n-1. A fast writer must leave n-1 intact for the slower reader.
        require(self.acknowledged>=step-2,'EP_LOG_UNREAD')
        require(self.check(self.file)==self.inode,'EP_LOG_REPLACED')
        payload=json.dumps([self.epoch,self.group,self.rank,step,self.capacity,self.receipt,frame],
                           sort_keys=True,separators=(',',':')).encode()
        require(HEADER.size+len(payload)<=self.slot,'EP_LOG_SIZE')
        block=HEADER.pack(hashlib.sha256(payload).digest(),len(payload))+payload
        index=(step-1)%2
        self.file.seek(index*self.slot)
        # Erase the obsolete suffix as well. Readers hash only the explicit length.
        length=len(block)
        block=block.ljust(self.lengths[index],b'\0')
        require(self.file.write(block)==len(block),'EP_LOG_SHORT')
        self.lengths[index]=length
        self.sent=step

    def consume(self,step,local,extent):
        require(not self.file.closed and natural(step) and self.seen+1==step==self.sent,'EP_GATHER_SEQUENCE')
        frames=[]
        digests=[]
        for rank in self.group:
            fd=os.open(self.paths[rank],os.O_RDONLY|getattr(os,'O_NOFOLLOW',0))
            with os.fdopen(fd,'rb',buffering=0) as page:
                owner=self.check(page)
                require(owner==self.owners.setdefault(rank,owner),'EP_LOG_REPLACED')
                page.seek((step-1)%2*self.slot)
                header=page.read(HEADER.size)
                require(len(header)==HEADER.size,'EP_LOG_SHORT')
                digest,size=HEADER.unpack(header)
                require(0<size<=self.slot-HEADER.size,'EP_LOG_DIGEST')
                buf=page.read(size)
            require(len(buf)==size and digest==hashlib.sha256(buf).digest(),'EP_LOG_DIGEST')
            epoch,group,r,n,capacity,receipt,frame=json.loads(buf)
            require(checked_capacity(capacity)==self.capacity,'EP_SOURCE_CAPACITY_DRIFT')
            require((epoch,tuple(group),r,n)==(self.epoch,self.group,rank,step)
                    and (r!=self.rank or frame==local),'EP_LOG_STALE')
            require(receipt==self.receipt,'EP_LOG_ACK')
            digests.append(digest)
            frames.append(frame)
        origins,spans=available(frames,self.group,extent,capacity=self.capacity)
        self.receipt=hashlib.sha256(b''.join(digests)).hexdigest()
        self.acknowledged=step-1
        self.seen=step
        return frames,origins,spans

    def close(self):
        if not self.file.closed:
            path=self.paths[self.rank]
            s=path.lstat()
            require(self.check(self.file)==self.inode==(s.st_dev,s.st_ino),'EP_LOG_REPLACED')
            self.file.close()
            path.unlink()
