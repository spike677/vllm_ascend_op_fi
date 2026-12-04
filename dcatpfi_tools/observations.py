"""Host-only observations; does not authorize, write tensors, or restore state."""
import contextlib,contextvars,json,threading,time
from pathlib import Path

class Observations:
    def __init__(self,root):
        self.root=Path(root);self.path=self.root/'vllm-host.log';self.lock=threading.RLock()
        self.mechanism=contextvars.ContextVar('display_mechanism',default=None)
        self.origin=contextvars.ContextVar('display_origin',default='business');self.counts={};self.enable_clock={}
    def event(self,stage,**fields):
        origin=self.origin.get()
        row=dict(time=time.time(),stage=stage,mechanism=self.mechanism.get(),origin=origin,
                 display_label='内部检查' if origin in ('canary','measurement') else '业务请求',**fields)
        with self.lock:
            with self.path.open('a',encoding='utf8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    @contextlib.contextmanager
    def scope(self,*,mechanism=None,origin=None):
        tokens=[]
        if mechanism is not None:tokens.append((self.mechanism,self.mechanism.set(mechanism)))
        if origin is not None:tokens.append((self.origin,self.origin.set(origin)))
        try:yield
        finally:
            for var,token in reversed(tokens):var.reset(token)
    def reset(self,name):
        with self.lock:
            self.counts[name]=dict(business=0,measurement=0,canary=0)
            self.enable_clock.pop(name,None)
    def enabled(self,name,owner):
        with self.lock:self.enable_clock[name]=(owner,time.monotonic())
    def completed(self,response):
        name=self.mechanism.get();kind=self.origin.get()
        with self.lock:
            if name in self.counts:self.counts[name][kind]+=len(response.get('choices',[]))
    def view(self,name,client):
        with self.lock:
            counts=dict(self.counts[name]) if name in self.counts else None
            clock=self.enable_clock.get(name)
        value=dict(request_counts=counts,request_count_basis='completed choices by host origin in current enable cycle',
                    owner=client.identity.owner,generation=getattr(client.identity,'generation',None))
        if clock is not None and clock[0]==client.identity.owner:
            value.update(enabled_elapsed_seconds=max(0,time.monotonic()-clock[1]),elapsed_basis='SAME_ENABLE_CYCLE_MONOTONIC')
        return value

    def archive_audit(self,value):
        import hashlib,uuid,os
        path=self.root/('audit-'+uuid.uuid4().hex+'.json')
        raw=(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
        with path.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
        ranks=[{k:r.get(k) for k in ('rank','leases','owners','bindings','wrappers')} for r in value.get('ranks',[])]
        return dict(ranks=ranks,original=dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw)))
