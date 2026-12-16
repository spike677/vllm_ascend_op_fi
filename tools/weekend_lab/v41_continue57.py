"""PC-only supervisor for one bounded ARM64 image transfer at a time."""
import argparse
import contextlib
import ctypes
import hashlib
import http.client
import json
import os
from pathlib import Path
import shutil
import statistics
import time
import urllib.error
import urllib.request

import v41_parts54 as p
from v41_parts54 import require

HOSTS=('quay.io','quay.nju.edu.cn')
BUDGET=7200
PROBE=1024**2
NETWORK='TEMPORARY_NETWORK'


def read(file):
    return json.loads(file.read_bytes())


def write(root,name,doc):
    temp=root/(name+'.tmp')
    temp.write_text(json.dumps(doc,sort_keys=True)+'\n')
    temp.replace(root/name)


def log(root,**data):
    with (root/'transfers.jsonl').open('a',encoding='ascii') as f:
        f.write(json.dumps(dict(at=time.time(),pid=os.getpid(),manifest=p.DIGEST,**data))+'\n')


@contextlib.contextmanager
def lock(path):
    owner=str(os.getpid())
    with path.open('x') as f:
        f.write(owner)
    try:
        yield
    finally:
        require(path.read_text()==owner,'OWNER_CHANGED')
        path.unlink()


def budget(deadline,stop):
    require(not stop.exists(),'MANUAL_PAUSE')
    require(time.monotonic()<deadline,'DOWNLOAD_BUDGET')


def request(host,layer,a,b,end,stop,opener=None):
    req=urllib.request.Request('https://'+host+'/v2/ascend/vllm-ascend/blobs/'+layer['digest'],
             headers={'Range':'bytes=%d-%d'%(a,b-1),'Accept-Encoding':'identity'})
    access=opener.open if opener is not None else urllib.request.urlopen
    with access(req,timeout=min(55,max(1,end-time.monotonic()))) as response:
        require(response.geturl().startswith('https://'),'REDIRECT')
        content=response.headers.get('Content-Range')
        require((response.status==206 and content=='bytes %d-%d/%d'%(a,b-1,layer['size']))
                or (response.status==200 and a==0 and b==layer['size']),'BAD_RANGE')
        require(response.headers.get('Content-Encoding','identity')=='identity','ENCODING')
        buf=bytearray()
        while len(buf)<b-a:
            budget(end,stop)
            piece=response.read(min(256*1024,b-a-len(buf)))
            if not piece:
                raise ConnectionError('SHORT_READ')
            buf.extend(piece)
        require(not response.read(1),'EXCESS_DATA')
        return bytes(buf)


def choose(rates):
    # Compare two valid pairs on the same ranges. Do not optimise on a single outlier.
    a,b=HOSTS
    if len(rates[b])>=2 and (not rates[a] or
        (len(rates[a])>=2 and min(rates[b])>1.25*max(rates[a]))):
        return b
    return a


class Transfer:
    def __init__(self,root,transport=request):
        self.root=root
        self.stop=root/'pause'
        self.transport=transport
        self.host=None
        self.rates={h:[] for h in HOSTS}
        self.consecutive_slow=0

    def attempt(self,host,layer,a,b,end,kind):
        budget(end,self.stop)
        t=time.monotonic()
        result='INTERRUPTED'
        code=None
        data=None
        try:
            data=self.transport(host,layer,a,b,end,self.stop)
            require(len(data)==b-a,'INCOMPLETE_RANGE')
            result='OK'
        except (OSError,http.client.HTTPException) as e:
            code=getattr(e,'code',None)
            result=type(e).__name__
        except ValueError as e:
            result=str(e) if str(e) in ('MANUAL_PAUSE','DOWNLOAD_BUDGET','REDIRECT','BAD_RANGE',
                                         'ENCODING','EXCESS_DATA','INCOMPLETE_RANGE') else 'INVALID'
            raise
        finally:
            elapsed=max(1e-6,time.monotonic()-t)
            speed=(b-a)/elapsed if result=='OK' else 0
            log(self.root,event=kind,host=host,layer=layer['digest'],lo=a,end=b,
                seconds=round(elapsed,3),bps=round(speed),status=result,http=code,
                sha256=p.sha(data) if result=='OK' else None)
        if data is not None:
            time.sleep(max(0,len(data)/p.RATE-elapsed))
            budget(end,self.stop)
        return data,speed

    def compare(self,layer,a,b,end):
        rates={h:[] for h in HOSTS}
        n=min(PROBE,(b-a)//2)
        require(n>0,'PROBE_SIZE')
        for i in range(2):
            hashes=set()
            for host in HOSTS[::1 if not i else -1]:
                data,speed=self.attempt(host,layer,a+i*n,a+(i+1)*n,end,'probe')
                if data is not None:
                    rates[host].append(speed)
                    hashes.add(p.sha(data))
            require(len(hashes)<=1,'MIRROR_MISMATCH')
        require(any(rates.values()),NETWORK)
        self.host=choose(rates)
        self.rates=rates
        log(self.root,event='selection',layer=layer['digest'],host=self.host,rates=rates,
            paired=all(len(x)==2 for x in rates.values()),probe_bytes=n)

    def __call__(self,layer,a,b,end):
        if not self.host and b-a>=2*PROBE:
            self.compare(layer,a,b,end)
        primary=self.host or HOSTS[0]
        other=next(h for h in HOSTS if h!=primary)
        for host in (primary,other):
            data,speed=self.attempt(host,layer,a,b,end,'part')
            if data is None:
                continue
            if host!=primary:
                self.host=host
                self.consecutive_slow=0
            if b-a>=2*PROBE:
                rates=self.rates[host]
                slow=speed<max(128*1024,statistics.median(rates)*0.4 if rates else 0)
                self.consecutive_slow=self.consecutive_slow+1 if slow else 0
                if self.consecutive_slow>=2:
                    self.host=None
                    self.consecutive_slow=0
            return data
        raise ValueError(NETWORK)

def classify(state,stop,*,legacy=False,elapsed=0):
    if stop.exists() or state.get('reason')=='MANUAL_PAUSE':
        return 'MANUAL_PAUSE'
    phase=state.get('phase')
    err=state.get('error','')
    if phase=='verified':
        return 'VERIFIED'
    if phase=='paused':
        if state.get('reason')=='DOWNLOAD_BUDGET' or (legacy and elapsed>=BUDGET):
            return 'DOWNLOAD_BUDGET'
        return 'MANUAL_PAUSE'
    if phase=='failed':
        if err in ('DOWNLOAD_BUDGET','MANUAL_PAUSE',NETWORK,'SPACE'):
            return err
        if legacy and err.startswith('RANGE_TRANSPORT ') and 'ValueError' not in err:
            return NETWORK
    return 'CHECK_FAILED'


def identity(pid,creation):
    from ctypes import wintypes as c
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    def func(name,results,*args):
        f=getattr(kernel,name)
        f.restype=results
        f.argtypes=list(args)
        return f
    proc=func('OpenProcess',c.HANDLE,c.DWORD,c.BOOL,c.DWORD)(0x100000|0x1000,False,pid)
    require(bool(proc),'OWNER_NOT_FOUND')
    close=func('CloseHandle',c.BOOL,c.HANDLE)
    try:
        vals=[ctypes.c_ulonglong() for i in range(4)]
        times=func('GetProcessTimes',c.BOOL,c.HANDLE,*([ctypes.c_void_p]*4))
        require(times(proc,*(ctypes.byref(x) for x in vals)) and vals[0].value==creation,
                'OWNER_CREATION')
        wait=func('WaitForSingleObject',c.DWORD,c.HANDLE,c.DWORD)
        while True:
            result=wait(proc,5000)
            if result==0:
                return
            require(result==258,'OWNER_WAIT')
            yield
    finally:
        close(proc)


def old_finished(root,pid,creation,notify,watcher=identity):
    ticket=root/'active.pid'
    require(ticket.read_text()==str(pid),'UNEXPECTED_OWNER')
    state=read(root/'ranges.json')
    require(state['manifest']==p.DIGEST and state['pid']==pid,'UNEXPECTED_MANIFEST')
    start=creation/1e7-11644473600
    for _ in watcher(pid,creation):
        if (root/'pause').exists():
            return 'MANUAL_PAUSE'
        notify('watching',owner=pid,started=start)
    require(not ticket.exists(),'UNCLEARED_LOCK')
    state=read(root/'ranges.json')
    require(state['manifest']==p.DIGEST and state['pid']==pid,'CHANGED_OWNER')
    return classify(state,root/'pause',legacy=True,elapsed=state['updated']-start)


def complete(root,layers):
    state=read(root/'ranges.json')
    expected={name:hi-lo for layer in layers for name,lo,hi in p.parts(layer)}
    require(state['phase']=='verified' and state['manifest']==p.DIGEST and
            state['config']==p.CONFIG and state['index']==p.INDEX and
            state['verified_layers']==[v['digest'] for v in layers] and
            state['finished']==state['total']==len(expected) and
            state['bytes']==sum(expected.values()) and set(expected)==state['parts'].keys(),'FINAL_INDEX')
    for name,size in expected.items():
        p.previous(root,name,state['parts'],size)


def renew(root,duration,layers,notify,reason,*,transfer=None,sleep=time.sleep):
    stop=root/'pause'
    rounds=0
    failures=0
    while reason in ('HANDOVER','DOWNLOAD_BUDGET',NETWORK):
        if reason==NETWORK:
            delay=min(600,15*2**min(6,failures))
            failures+=1
            notify('backoff',seconds=delay,rounds=rounds)
            for _ in range(delay):
                if stop.exists():
                    return 'MANUAL_PAUSE'
                sleep(1)
        if stop.exists():
            return 'MANUAL_PAUSE'
        with lock(root/'active.pid'):
            p.original_stopped(root)
            before=read(root/'ranges.json')
            require(before['manifest']==p.DIGEST,'RESUME_MANIFEST')
            if shutil.disk_usage(root).free<p.RESERVE+2*p.SIZE-before['bytes']:
                return 'SPACE'
            rounds+=1
            notify('transferring',rounds=rounds,from_parts=len(before['parts']),cause=reason,
                   deadline=time.time()+duration)
            log(root,event='start',rounds=rounds,from_parts=len(before['parts']),cause=reason)
            try:
                p.acquire(root,layers,duration,stop,transfer=transfer or Transfer(root))
            except ValueError as e:
                if str(e) not in ('DOWNLOAD_BUDGET',NETWORK,'SPACE','MANUAL_PAUSE'):
                    raise
            current=read(root/'ranges.json')
            require(current.get('pid')==os.getpid() and current.get('manifest')==p.DIGEST and
                    before['parts'].items()<=current['parts'].items(),'RESUME_REGRESSION')
            reason=classify(current,stop)
            if len(current['parts'])>len(before['parts']):
                failures=0
            log(root,event='stop',rounds=rounds,reason=reason,finished=current['finished'])
    if reason=='VERIFIED':
        complete(root,layers)
    return reason

def start(pid,creation):
    root=p.STORE
    with lock(root/'monitor.pid'):
        def notify(phase,**kwargs):
            state=read(root/'ranges.json')
            write(root,'monitor.json',dict(phase=phase,pid=os.getpid(),observed=time.time(),
                  manifest=p.DIGEST,initial_pid=pid,finished=state.get('finished'),budget=BUDGET,
                  total=state.get('total'),devices_used=False,**kwargs))
        try:
            p.original_stopped(root)
            layers=p.catalogue(p.META)
            reason=old_finished(root,pid,creation,notify)
            final=renew(root,BUDGET,layers,notify,reason)
            notify('complete' if final=='VERIFIED' else 'halted',reason=final)
            return 0 if final in ('VERIFIED','MANUAL_PAUSE') else 2
        except Exception as exc:
            code=str(exc) if isinstance(exc,ValueError) and str(exc).isidentifier() else type(exc).__name__
            log(root,event='halted',reason=code)
            notify('halted',reason=code)
            return 2


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--owner',required=True,type=int)
    parser.add_argument('--created',required=True,type=int)
    args=parser.parse_args()
    require(os.name=='nt','WINDOWS_SUPERVISOR')
    from ctypes import wintypes
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.SetPriorityClass.argtypes=[wintypes.HANDLE,wintypes.DWORD]
    kernel.GetCurrentProcess.restype=wintypes.HANDLE
    require(kernel.SetPriorityClass(kernel.GetCurrentProcess(),0x00100000),'BACKGROUND_MODE')
    raise SystemExit(start(args.owner,args.created))
