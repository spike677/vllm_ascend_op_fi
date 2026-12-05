"""Instance-scoped display capabilities; never used for enable admission."""
from contextlib import contextmanager
from copy import deepcopy
import hashlib,json,threading,uuid
from pathlib import Path


class DisplayExecutor:
    """Share the expensive whole-directory RPC only within a static read batch."""
    def __init__(self,executor):
        self.executor=executor;self.local=threading.local()
    def __getattr__(self,name):return getattr(self.executor,name)
    @contextmanager
    def static_reads(self):
        if getattr(self.local,'memo',None) is not None:raise ValueError('CAPABILITY_READ_SCOPE_NESTED')
        self.local.memo={}
        try:yield
        finally:self.local.memo=None
    def collective_rpc(self,method,*,args=(),kwargs=None,timeout=120):
        memo=getattr(self.local,'memo',None)
        if memo is None or method!='demoncat_capabilities' or args or kwargs:
            return self.executor.collective_rpc(method,args=args,kwargs=kwargs,timeout=timeout)
        if method not in memo:
            value=self.executor.collective_rpc(method,args=args,kwargs=kwargs,timeout=timeout)
            if not isinstance(value,list) or not value or any(r.get('status')!='CAPABILITIES' or r.get('quarantined') is not False for r in value):
                raise ValueError('CAPABILITY_DIRECTORY_NOT_READY')
            memo[method]=deepcopy(value)
        return deepcopy(memo[method])


class CapabilityCache:
    def __init__(self,executor,identity):
        self.executor=executor;self.identity=identity;self.instance=uuid.uuid4().hex
        self.key=None;self.rows={};self.lock=threading.RLock()
        self.hits=0;self.misses=0;self.invalidations=0
    def clear(self):
        if self.rows:self.invalidations+=1
        self.key=None;self.rows={}
    def _key(self):
        try:return (self.instance,json.dumps(self.identity(),sort_keys=True,separators=(',',':')))
        except BaseException:self.clear();raise
    def warm(self,clients):
        with self.lock:
            before=self._key();self.clear()
            with self.executor.static_reads():values={n:c.capabilities() for n,c in clients.items()}
            if self._key()!=before:raise ValueError('CAPABILITY_IDENTITY_CHANGED_DURING_CHECK')
            self.rows=deepcopy(values);self.key=before;self.misses+=len(values)
            return deepcopy(values)
    def get(self,name,load):
        with self.lock:
            key=self._key()
            if self.key!=key:self.clear()
            if name not in self.rows:
                try:
                    with self.executor.static_reads():value=load()
                    if self._key()!=key:raise ValueError('CAPABILITY_IDENTITY_CHANGED_DURING_CHECK')
                except BaseException:self.clear();raise
                self.key=key;self.rows[name]=deepcopy(value);self.misses+=1
            else:self.hits+=1
            return deepcopy(self.rows[name])


def live_identity(executor,registry_path,operator,tp):
    """Existing read-only RPCs: real Worker epoch, model/software and registry SHA."""
    workers=executor.collective_rpc('demoncat_worker_identity',timeout=120)
    if (not isinstance(workers,list) or len(workers)!=tp
        or sorted(r.get('worker',{}).get('rank',-1) for r in workers)!=list(range(tp))
        or any(r.get('status')!='WORKER_IDENTIFIED' or r.get('quarantined') is not False for r in workers)):
        raise ValueError('CAPABILITY_WORKER_IDENTITY_UNAVAILABLE')
    for row in workers:
        if any(not row['worker'].get(k) for k in ('process_start_identity','worker_start_identity','model_instance_id')):
            raise ValueError('CAPABILITY_WORKER_EPOCH_REQUIRED')
    formal=executor.collective_rpc('demoncat_deployment_control',args=('formal_audit',{},operator),timeout=120)
    actual=executor.collective_rpc('demoncat_inspect_readonly',args=(0,1),timeout=120)
    for rows in (formal,actual):
        if not isinstance(rows,list) or len(rows)!=tp or sorted(r.get('rank',-1) for r in rows)!=list(range(tp)):
            raise ValueError('CAPABILITY_IDENTITY_ALL_RANKS_REQUIRED')
    if any(r.get('status')!='READ_ONLY_INSPECTION' or not r.get('actual') for r in actual):
        raise ValueError('CAPABILITY_DEPLOYMENT_IDENTITY_UNAVAILABLE')
    digest=hashlib.sha256(Path(registry_path).read_bytes()).hexdigest()
    if any(r.get('mode')=='PRODUCT_REGISTERED' and r.get('registry_sha256')!=digest for r in formal):
        raise ValueError('CAPABILITY_REGISTRY_CHANGED_RESTART_REQUIRED')
    return dict(workers=sorted(workers,key=lambda r:r['worker']['rank']),
        formal=sorted(formal,key=lambda r:r['rank']),registry_sha256=digest,
        deployment=[dict(rank=r['rank'],actual=r['actual']) for r in sorted(actual,key=lambda r:r['rank'])])
