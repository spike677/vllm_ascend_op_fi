"""Bounded, single-host source receipts for a dedicated DP AllGather.

One private metadata page per participant per enable. Publish each slot
once *before* the ordinary score gather. Read both only after that same
gather has completed. No wait, new collective or data-plane retry. The
ordinary gather supplies the corresponding per-source bytes. No raw ids,
scores, weights or token content in the page.
"""
import hashlib
import json
import os
import stat

from fault_injection.b3.environment import fingerprint
from fault_injection.b3.readonly_v2_rows import request_rows
from fault_injection.b3.service_expert_join import roster
from fault_injection.b3.service_expert_ownership import natural
from fault_injection.b3.service_projection import require


RUNNER='vllm.v1.worker.gpu.model_runner'
# Bound host metadata per call. Each item carries one SHA-256 hex string,
# not the prompt. State slots and token counts are integer metadata.
SLOT=4096
MAX_REQUESTS=(SLOT-512)//96


def checked_capacity(capacity):
    require(natural(capacity) and 0<capacity<=MAX_REQUESTS, 'EP_SOURCE_CAPACITY')
    return capacity


def check_slots(slots,count,capacity):
    require(len(slots)==count==len(set(slots))<=checked_capacity(capacity)
            and all(natural(i) and i<capacity for i in slots), 'EP_SOURCE_SLOTS')


def ordered(runner,batch,schedule,*,capacity):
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
    return dict(counts=widths,requests=[hashlib.sha256(key.encode()).hexdigest() for key in order],
                slots=slots)


def frame_for(frame,runner,*,capacity):
    while frame is not None:
        if (frame.f_code.co_name=='execute_model' and frame.f_globals.get('__name__')==RUNNER
                and frame.f_locals.get('self') is runner):
            local=frame.f_locals
            require(local['is_profile'] is False and type(local['dummy_run']) is bool,'EP_PROFILE')
            schedule=local['scheduler_output']
            n=int(schedule.total_num_scheduled_tokens)
            dummy=local['dummy_run']
            order=(dict(counts=[n],requests=[hashlib.sha256(b'placeholder').hexdigest()],slots=[])
                   if dummy else ordered(runner,local['input_batch'],schedule,capacity=capacity))
            return dict(dummy=dummy,runner=RUNNER,profile=False,total=n,**order)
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
    def __init__(self,root,epoch,group,rank,limit,*,capacity):
        self.capacity=checked_capacity(capacity)
        require(rank in group and len(group)==len(set(group))==2 and natural(limit)
                and 0<limit<=96 and isinstance(epoch,str) and len(epoch)==64,'EP_LOG_SCOPE')
        self.group=tuple(group)
        self.rank=rank
        self.epoch=epoch
        self.limit=limit
        self.sent=self.seen=0
        self.paths={r:root/('dcat-ep-'+fingerprint([epoch,self.group,r])) for r in group}
        fd=os.open(self.paths[rank],os.O_RDWR|os.O_EXCL|os.O_CREAT,0o600)
        self.file=os.fdopen(fd,'r+b',buffering=0)
        try:
            self.file.truncate(SLOT*limit)
            self.inode=self.check(self.file)
        except BaseException:
            self.file.close()
            self.paths[rank].unlink()
            raise

    def check(self,handle):
        s=os.fstat(handle.fileno())
        require(stat.S_ISREG(s.st_mode) and s.st_nlink==1 and s.st_size==SLOT*self.limit
                and (os.name=='nt' or (s.st_uid==os.geteuid() and not s.st_mode&0o077)),
                'EP_LOG_IDENTITY')
        return s.st_dev,s.st_ino

    def publish(self,step,frame):
        require(not self.file.closed and step==self.sent+1==self.seen+1<=self.limit,'EP_LOG_SEQUENCE')
        payload=json.dumps([self.epoch,self.rank,step,self.capacity,frame],sort_keys=True,separators=(',',':')).encode()
        block=hashlib.sha256(payload).digest()+payload
        require(len(block)<=SLOT,'EP_LOG_SIZE')
        self.file.seek((step-1)*SLOT)
        require(self.file.write(block)==len(block),'EP_LOG_SHORT')
        self.sent=step

    def consume(self,step,local,extent):
        require(not self.file.closed and self.seen+1==step==self.sent,'EP_GATHER_SEQUENCE')
        frames=[]
        for rank in self.group:
            fd=os.open(self.paths[rank],os.O_RDONLY|getattr(os,'O_NOFOLLOW',0))
            with os.fdopen(fd,'rb',buffering=0) as page:
                self.check(page)
                page.seek((step-1)*SLOT)
                block=page.read(SLOT)
            buf=block[32:].rstrip(b'\x00')
            require(len(block)==SLOT and buf and block[:32]==hashlib.sha256(buf).digest(),'EP_LOG_DIGEST')
            epoch,r,n,capacity,frame=json.loads(buf)
            require(checked_capacity(capacity)==self.capacity,'EP_SOURCE_CAPACITY_DRIFT')
            require((epoch,r,n)==(self.epoch,rank,step) and (r!=self.rank or frame==local),'EP_LOG_STALE')
            frames.append(frame)
        origins,spans=available(frames,self.group,extent,capacity=self.capacity)
        self.seen=step
        return frames,origins,spans

    def close(self):
        if not self.file.closed:
            path=self.paths[self.rank]
            s=path.lstat()
            require(self.check(self.file)==self.inode==(s.st_dev,s.st_ino),'EP_LOG_REPLACED')
            self.file.close()
            path.unlink()
