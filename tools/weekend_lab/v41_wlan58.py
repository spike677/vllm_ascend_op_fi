"""Optional per-connection Windows WLAN trial for the verified V4.1 cold store."""
import ctypes
from ctypes import wintypes
import http.client
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import time
import urllib.parse
import urllib.request

import v41_continue57 as m
import v41_parts54 as p
from v41_parts54 import require

QUERY=r"""$wifi=@(Get-NetAdapter -Physical | Where-Object {$_.Status -eq 'Up' -and $_.InterfaceType -eq 71}); foreach($n in $wifi) {Get-NetIPAddress -InterfaceIndex $n.InterfaceIndex -AddressFamily IPv4 | Where-Object { $_.AddressState -eq 'Preferred' -and -not $_.SkipAsSource } | ForEach-Object { [PSCustomObject]@{Index=$n.InterfaceIndex;Name=$n.Name;Address=$_.IPAddress;Type=$n.InterfaceType} | ConvertTo-Json -Compress }}"""
IP_UNICAST_IF=31  # Windows ws2ipdef.h, ULONG in network byte order


def wlan():
    result=subprocess.run(['powershell.exe','-NonInteractive','-Command',
            '[Console]::OutputEncoding=[Text.Encoding]::UTF8;'+QUERY],
            capture_output=True,timeout=20,check=True,creationflags=subprocess.CREATE_NO_WINDOW)
    answers=[json.loads(line) for line in result.stdout.decode('utf-8-sig').splitlines() if line.strip()]
    if len(answers)!=1:
        raise OSError('AMBIGUOUS_LINK')
    link=answers[0]
    if link['Type']!=71 or link['Index']<1:
        raise OSError('NO_WLAN')
    socket.inet_pton(socket.AF_INET,link['Address'])
    return link


class SecureRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        url=urllib.parse.urlparse(newurl)
        require(url.scheme=='https' and url.port in (None,443) and not url.username,'REDIRECT')
        return super().redirect_request(req,fp,code,msg,headers,newurl)


class Wireless(urllib.request.HTTPSHandler):
    def __init__(self,link,seen):
        super().__init__()
        self.link=link
        self.seen=seen

    def connect(self,address,timeout,source_address=None):
        host,port=address
        require(port==443 and not source_address,'CONNECTION_SCOPE')
        # Windows takes a network-order ULONG but returns a host-order index.
        expected=struct.pack('!I',self.link['Index'])
        start=time.monotonic()
        for family,kind,proto,_,remote in socket.getaddrinfo(host,port,socket.AF_INET,socket.SOCK_STREAM):
            sock=socket.socket(family,kind,proto)
            try:
                left=timeout-(time.monotonic()-start)
                if left<=0:
                    raise TimeoutError()
                sock.settimeout(left)
                sock.setsockopt(socket.IPPROTO_IP,IP_UNICAST_IF,expected)
                sock.bind((self.link['Address'],0))
                sock.connect(remote)
                if (sock.getsockname()[0]!=self.link['Address'] or
                        sock.getsockopt(socket.IPPROTO_IP,IP_UNICAST_IF)!=self.link['Index']):
                    raise OSError('WLAN_MISMATCH')
                self.seen.append(dict(host=host,index=self.link['Index'],local=sock.getsockname()[0]))
                return sock
            except OSError:
                sock.close()
        raise OSError('WLAN_UNAVAILABLE')

    def connection(self,*args,**kw):
        conn=http.client.HTTPSConnection(*args,**kw)
        conn._create_connection=self.connect
        return conn

    def https_open(self,req):
        return self.do_open(self.connection,req,context=self._context)


def reference(root,state):
    ordered=sorted((root/name for name in state['parts']),key=lambda x:x.stat().st_mtime_ns)
    files=ordered[-11:]
    require(len(files)==11 and all(x.stat().st_size==p.STEP for x in files[1:]),'HISTORY_SIZE')
    duration=files[-1].stat().st_mtime-files[0].stat().st_mtime
    require(duration>0,'HISTORY_TIME')
    return dict(count=10,seconds=duration,bps=10*p.STEP/duration,first=files[1].name,last=files[-1].name)


def preferred(trials,prior):
    return (len(trials)==3 and all(t['host']==m.HOSTS[0] and t['size']==p.STEP and
            t['verified'] and t['bps']>prior*1.15 for t in trials)
            and 3*p.STEP/sum(t['seconds'] for t in trials)>prior*1.25)

class Route(m.Transfer):
    def __init__(self,root,history):
        super().__init__(root,self.routed)
        self.trials=[]
        self.history=history
        self.wire=None
        self.seen=[]
        self.trial=None
        self.decision='undecided'
        self.measured=False
        self.slow=0
        try:
            self.wire=wlan()
        except (OSError,ValueError,subprocess.SubprocessError):
            self.fallback('INTERFACE_UNAVAILABLE')
        self.publish()

    def publish(self):
        m.write(self.root,'routing.json',dict(prior=self.history,link=self.wire,
                choice=self.decision,samples=self.trials,at=time.time(),pid=os.getpid()))

    def fallback(self,code):
        self.decision='default'
        self.wire=None
        self.trial=None
        m.log(self.root,event='default_route',reason=code)
        self.publish()

    def routed(self,host,layer,a,b,end,stop):
        if self.wire is None:
            return m.request(host,layer,a,b,end,stop)
        self.seen=[]
        client=urllib.request.build_opener(urllib.request.ProxyHandler({}),
                        Wireless(self.wire,self.seen),SecureRedirect())
        t=time.monotonic()
        try:
            result=m.request(host,layer,a,b,end,stop,opener=client)
            require(self.seen and self.seen[0]['host']==host,'INTERFACE_CHECK')
            return result
        finally:
            m.log(self.root,event='connection',interface=self.wire['Name'],route=self.seen,
                seconds=time.monotonic()-t,host=host,lo=a,end=b)

    def __call__(self,layer,a,b,end):
        self.trial=None
        if not self.measured and b-a==p.STEP:
            # Use two distinct equal ranges of the real target layer. All requests are serial.
            try:
                self.compare(layer,a,b,end)
            except ValueError as e:
                if str(e)!=m.NETWORK or not self.wire:
                    raise
                self.fallback('PROBE_OFFLINE')
                self.compare(layer,a,b,end)
            self.measured=True
        t=time.monotonic()
        data,_=self.attempt(m.HOSTS[0],layer,a,b,end,'part')
        if data is None and self.wire is not None:
            self.fallback('OFFLINE_OR_TIMEOUT')
            data,_=self.attempt(m.HOSTS[0],layer,a,b,end,'default')
        if data is None:
            data,_=self.attempt(m.HOSTS[1],layer,a,b,end,'backup')
        require(data is not None,m.NETWORK)
        if self.wire is not None and b-a==p.STEP:
            self.trial=dict(start=t,host=m.HOSTS[0],lo=a,size=b-a,layer=layer['digest'],
                            route=self.seen,sha256=p.sha(data))
        return data

    def saved(self,name,ledger,size):
        item=self.trial
        if not item:
            return
        hashes=m.read(ledger)['parts']
        require(hashes[name]==item['sha256'] and
                p.previous(self.root,name,hashes,size) is not None,'WRITE_CHECK')
        elapsed=max(time.monotonic()-item.pop('start'),1e-6)
        item.update(seconds=elapsed,bps=size/elapsed,verified=True)
        m.log(self.root,event='persisted_wlan',**item)
        if len(self.trials)<3:
            self.trials.append(item)
            if len(self.trials)==3:
                if preferred(self.trials,self.history['bps']):
                    self.decision='WLAN'
                else:
                    self.fallback('NO_STABLE_SPEEDUP')
            self.publish()
        else:
            self.slow=self.slow+1 if item['bps']<self.history['bps'] else 0
            if self.slow>=2:
                self.fallback('SLOW_LINK')
        self.trial=None

def wait_for_pair(root,old,manager,notify):
    # The existing code checks pause at a part boundary. Own this one marker
    # only, and never clear a replaced or touched operator stop.
    current=root/'pause'
    token=os.urandom(16).hex()
    a=m.identity(*old)
    b=m.identity(*manager)
    try:
        require(next(a,False) is None and next(b,False) is None,'NO_LIVE_OWNERS')
        require((root/'monitor.pid').read_text()==str(manager[0]) and
                (root/'active.pid').read_text()==str(old[0]),'UNEXPECTED_OWNER')
        prior=m.read(root/'ranges.json')
        record=m.read(root/'monitor.json')
        require(prior['manifest']==p.DIGEST and prior['pid']==old[0] and
                record['pid']==manager[0],'NOT_WATCHING')
        if old==manager:
            require(record['phase']=='transferring' and
                    not current.exists(),'NO_ACTIVE_TRANSFER')
            notify('finishing_part',initial=prior['finished'])
            # The current supervisor also checks its pause marker during reads.
            # Wait for the *next* durable checkpoint before signalling it.
            limit=time.monotonic()+900
            while time.monotonic()<limit:
                require(not current.exists() and (root/'active.pid').read_text()==str(old[0])
                        and (root/'monitor.pid').read_text()==str(manager[0]),'OWNER_CHANGED')
                mark_data=m.read(root/'ranges.json')
                if mark_data['finished']>prior['finished']:
                    require(mark_data['pid']==old[0] and mark_data['manifest']==p.DIGEST and
                            mark_data['phase'] in ('downloading','verifying'),'HANDOVER_BOUNDARY')
                    break
                time.sleep(0.25)
            else:
                raise ValueError('NO_NEW_PART')
        else:
            require(record['owner']==old[0] and record['phase']=='watching','NOT_WATCHING')
        with current.open('x') as f:
            f.write(token)
        mark=current.stat()
        notify('finishing_part',initial=prior['finished'])
        for task in (b,a):
            for _ in task:
                notify('finishing_part',initial=prior['finished'])
        done=m.read(root/'ranges.json')
        require(done['manifest']==p.DIGEST and done['pid']==old[0] and
                prior['parts'].items()<=done['parts'].items(),'OLD_MANIFEST')
        require(not (root/'monitor.pid').exists() and not (root/'active.pid').exists()
                and m.read(root/'monitor.json').get('reason')=='MANUAL_PAUSE','UNCLEARED_LOCK')
        require(done['phase']=='paused' or (old==manager and done.get('error')=='MANUAL_PAUSE') or
                m.classify(done,root/'not-a-stop',legacy=True) in ('VERIFIED',m.NETWORK,'DOWNLOAD_BUDGET'),
                'PRIOR_INTEGRITY')
        with m.lock(root/'monitor.pid'):
            require(current.read_text()==token and current.stat().st_mtime_ns==mark.st_mtime_ns and
                    os.path.samestat(current.stat(),mark),'PAUSE_CHANGED')
            current.unlink()
            m.log(root,event='handover',from_pid=old[0],from_monitor=manager[0],
                  initial=prior['finished'],completed=done['finished'])
            yield done
    finally:
        a.close()
        b.close()


def main():
    parser=m.argparse.ArgumentParser()
    parser.add_argument('--owner',type=int,nargs=2,required=True)
    parser.add_argument('--watcher',type=int,nargs=2,required=True)
    args=parser.parse_args()
    require(os.name=='nt','WINDOWS_SUPERVISOR')
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.SetPriorityClass.argtypes=[wintypes.HANDLE,wintypes.DWORD]
    kernel.GetCurrentProcess.restype=wintypes.HANDLE
    require(kernel.SetPriorityClass(kernel.GetCurrentProcess(),0x00100000),'BACKGROUND_MODE')
    root=p.STORE
    with m.lock(root/('switch.pid' if args.owner==args.watcher else 'handover.pid')):
        def notify(phase,**fields):
            name='handover.json' if phase=='finishing_part' else 'monitor.json'
            state=m.read(root/'ranges.json')
            m.write(root,name,dict(phase=phase,pid=os.getpid(),observed=time.time(),
                  manifest=p.DIGEST,initial_pid=args.owner[0],finished=state.get('finished'),
                  budget=m.BUDGET,total=state.get('total'),devices_used=False,**fields))
        try:
            p.original_stopped(root)
            layers=p.catalogue(p.META)
            with m.contextlib.contextmanager(wait_for_pair)(root,args.owner,args.watcher,notify) as state:
                m.write(root,'handover.json',dict(phase='acquired',pid=os.getpid(),
                        finished=state['finished'],previous=args.owner[0],prior_monitor=args.watcher[0],
                        at=time.time(),manifest=p.DIGEST))
                if state['phase']=='verified':
                    m.complete(root,layers)
                    reason='VERIFIED'
                else:
                    notify('checking',owner=os.getpid(),from_parts=state['finished'])
                    history=reference(root,state)
                    route=Route(root,history)
                    reason=m.renew(root,m.BUDGET,layers,notify,'HANDOVER',transfer=route)
                notify('complete' if reason=='VERIFIED' else 'halted',reason=reason)
                return 0 if reason in ('VERIFIED','MANUAL_PAUSE') else 2
        except Exception as exc:
            code=str(exc) if isinstance(exc,ValueError) and str(exc).isidentifier() else type(exc).__name__
            m.log(root,event='halted',reason=code)
            if not (root/'monitor.pid').exists():
                notify('halted',reason=code)
            else:
                m.write(root,'handover.json',dict(phase='halted',pid=os.getpid(),reason=code))
            return 2


if __name__=='__main__':
    raise SystemExit(main())
