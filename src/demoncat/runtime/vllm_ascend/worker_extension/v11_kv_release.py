"""Authenticated observations around the existing Engine KV release protocol."""
import copy
import hashlib
import inspect
from pathlib import Path
import uuid

from .persistent_kv_release import KVReleaseBarrier
from fault_injection.b3.foundation_binding import require
from fault_injection.b3.kv_release_contract_monitor import envelope
from fault_injection.b3.kv_release_contract_protocol import validate_acks


class ContractBarrier(KVReleaseBarrier):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.engine_id=uuid.uuid4().hex;self.ordinal=0;self.sent={};self.free_receipts={}
        self.attested_sources=dict(self.sources,adapter=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            legacy_adapter=hashlib.sha256(Path(inspect.getsourcefile(KVReleaseBarrier)).read_bytes()).hexdigest())
        self.live_functions=[]
        for fn in (self.engine.step,self.engine.scheduler._free_request_blocks,self.engine.scheduler.kv_cache_manager.free):
            original=inspect.unwrap(fn);target=getattr(original,'__func__',original)
            self.live_functions.append((target,target.__code__,Path(inspect.getsourcefile(target))))
        self.live_sources={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for _,_,path in self.live_functions}

    def packet(self,action,payload):
        require(all(vars(obj).get(name) is fn for obj,name,fn in self.patches),'KV_RELEASE_WRAPPER_OWNER_CHANGED')
        require(all(fn.__code__ is code for fn,code,_ in self.live_functions)
            and all(hashlib.sha256(Path(path).read_bytes()).hexdigest()==sha for path,sha in self.live_sources.items()),
            'KV_RELEASE_LIVE_SOURCE_CHANGED')
        self.ordinal+=1
        self.sent[(action,payload['request_id'])]=copy.deepcopy(payload)
        return envelope(self.engine_id,self.ordinal,action,payload,self.attested_sources,self.members)

    def before_execute(self,output):
        self.step_counts=dict(output.num_scheduled_tokens)
        return super().before_execute(output)

    def _rpc(self,action,ticket,pages):
        self.sequence+=1
        payload=dict(sequence=self.sequence,request_id=ticket['request_id'],request_generation=ticket['generation'],
            pages=pages,world_size=self.world_size,
            request_status=getattr(getattr(ticket['request'],'status',None),'name',None))
        replies=self.notify(action,payload)
        validate_acks(self.members,action,payload,replies)
        require(all(type(r.get('boot_id')) is str and r['boot_id'] for r in replies),'KV_RELEASE_WORKER_BOOT_REQUIRED')
        if action=='before_free':
            self.free_receipts[ticket['request_id']]=dict(free_payload=self.sent[(action,ticket['request_id'])],acks=replies)
        self.events[:]=[dict(action=action,**payload,ranks=replies)]

    def install(self):
        super().install()
        # The original wrapper runs restoration before the actual allocator.
        # This extra receipt is emitted only after that wrapper has returned.
        updated=[]
        for obj,name,method in self.patches:
            if name not in ('free','pop_blocks_for_free'):
                updated.append((obj,name,method));continue
            def release(request,*args,_original=method,**kwargs):
                rid=request.request_id;observed=rid in self.tickets
                result=_original(request,*args,**kwargs)
                if observed:
                    record=self.free_receipts.pop(rid)
                    payload=dict(request_id=rid,request_generation=record['free_payload']['request_generation'],
                        allocator_returned=True,**record)
                    rows=self.notify('after_free',payload)
                    require(len(rows)==len(self.members) and {r.get('rank') for r in rows}==set(self.members)
                        and all(r.get('observed') is True and r.get('engine_ordinal')==self.ordinal for r in rows),
                        'KV_RELEASE_ALLOCATOR_RECEIPT_ALL_RANK')
                    for key in [k for k in self.sent if k[1]==rid]:del self.sent[key]
                return result
            setattr(obj,name,release);updated.append((obj,name,release))
        self.patches=updated


def verify_worker_sources(sources):
    from .persistent_kv_release import SOURCE_SHA
    require(type(sources) is dict and set(sources)==set(SOURCE_SHA)|{'adapter','legacy_adapter'},'KV_ENGINE_SOURCE_FIELDS')
    import vllm
    root=Path(vllm.__file__).parent
    expected=dict(step='v1/engine/core.py',free_request='v1/core/sched/scheduler.py',free='v1/core/kv_cache_manager.py')
    actual={name:hashlib.sha256((root/path).read_bytes()).hexdigest() for name,path in expected.items()}
    require(actual==SOURCE_SHA and all(sources[k]==v for k,v in actual.items()),'KV_ENGINE_FRAMEWORK_SOURCE_CHANGED')
    require(sources['adapter']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        and sources['legacy_adapter']==hashlib.sha256(Path(inspect.getsourcefile(KVReleaseBarrier)).read_bytes()).hexdigest(),
        'KV_ENGINE_ADAPTER_SOURCE_CHANGED')
