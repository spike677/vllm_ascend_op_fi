"""One observed TP reduction at the original INT8 HCCL boundary, in a private trial."""
import ctypes as c
import hashlib,json,os,time
from pathlib import Path
import torch
from routing_probe import digest

def reference(x):
    assert x.dtype==torch.bfloat16 and x.device.type=='cpu' and torch.isfinite(x).all()
    scale=x.float().abs().amax()/127
    assert scale.item()>0
    return ((x.float()/scale).round().clamp(-128,127)*scale).bfloat16(),scale.item()

def check(rows,pid,ptr,size,live):
    phases=['quantized_before_real_hccl','entry','real_completed'] if live else ['entry']
    assert [r['phase'] for r in rows]==phases
    assert len({r['order'] for r in rows})==1
    for r in rows:
        assert r['symbol']=='HcclAllReduce' and r['result']==0 and r['order']>0
        assert r['pid']==pid and r['count']==size and int(r['send'],16)==ptr
        assert r['state']==(2 if live else 0)

def load():
    cfg=json.loads(Path('/evidence/abi.json').read_bytes())
    for key,h in [('native','sha256'),('hccl','hccl_sha256')]:
        assert hashlib.sha256(Path(cfg[key]).read_bytes()).hexdigest()==cfg[h]
    hook=c.CDLL(cfg['native'],mode=os.RTLD_NOLOAD|os.RTLD_LOCAL)
    real=c.CDLL(cfg['hccl'],mode=os.RTLD_NOLOAD|os.RTLD_LOCAL)
    addr=lambda l:c.cast(l.HcclAllReduce,c.c_void_p).value
    assert addr(c.CDLL(None))==addr(hook)!=addr(real)
    assert all(hasattr(hook,k) for k in cfg['symbols'])
    hook.blue_hccl_arm.argtypes=[c.c_void_p,c.c_uint64]
    hook.blue_hccl_scale.restype=c.c_float
    for k in ('buffer_bytes','changed','copy_quantized'):
        getattr(hook,'blue_hccl_'+k).restype=c.c_uint64
    hook.blue_hccl_copy_quantized.argtypes=[c.c_void_p,c.c_uint64]
    idle(hook)
    return hook

def idle(h):
    assert h.blue_hccl_state()==0 and h.blue_hccl_buffer_bytes()==0

def install(group,ev,pins,live):
    h=load()
    path=Path('/evidence')/('hccl-%d.jsonl'%os.getpid())
    retained=[]
    def reduce(base,value):
        if ev['calls']:return base(value)
        ev['calls']+=1
        assert value.is_contiguous() and value.dtype==torch.bfloat16 and 0<value.numel()<=32*1024*1024
        copy=value.clone()
        retained.append(copy)
        saved=value.detach().cpu()
        before=digest(saved)
        assert digest(copy)==before and copy.data_ptr()!=value.data_ptr()
        torch.npu.synchronize()
        offset=path.stat().st_size if path.exists() else 0
        n=copy.numel()
        if live:
            assert h.blue_hccl_arm(copy.data_ptr(),n)==0
            ev['pending']=True
        out=base(copy)
        torch.npu.synchronize()
        record=dict(shape=list(value.shape),before=before,output=digest(out),caller_preserved=digest(value)==before)
        if live:
            until=time.monotonic()+30
            while h.blue_hccl_state() in (1,2) and time.monotonic()<until:time.sleep(.001)
            assert h.blue_hccl_state()==3 and h.blue_hccl_error()==0
            observed=torch.empty_like(saved)
            size=n*saved.element_size()
            assert h.blue_hccl_copy_quantized(observed.data_ptr(),size)==size
            expected,scale=reference(saved)
            record.update(quantized=digest(observed),reference=digest(expected),scale=h.blue_hccl_scale(),
                          expected_scale=scale,changed=h.blue_hccl_changed())
            assert h.blue_hccl_disarm()==0
            idle(h)
            ev['pending']=False
        with path.open('rb') as f:
            f.seek(offset)
            raw=f.read(65537)
        assert len(raw)<65537
        rows=[json.loads(line) for line in raw.splitlines()]
        ev['steps'].append(record)
        record.update(log=rows,send=hex(copy.data_ptr()),log_sha256=hashlib.sha256(raw).hexdigest())
        try:check(rows,os.getpid(),copy.data_ptr(),n,live)
        except (ValueError,KeyError,AssertionError):
            ev['rejected']='HCCL_SEND_IDENTITY_OR_PHASE'
            return out
        assert record['caller_preserved'] and out.shape==value.shape and out.dtype==value.dtype
        if live:
            assert record['quantized']==record['reference'] and record['scale']==scale and record['changed']>0
            ev.update(changed=record['changed'],writes=1)
        idle(h)
        ev['reads']+=1
        retained.clear()
        return out
    pins.bind(group,'all_reduce',reduce)
