"""Development-only input substitution at a live RMSNorm boundary."""
import hashlib,os,traceback
from pathlib import Path
import torch
from vllm.distributed.parallel_state import get_tp_group,get_ep_group

def digest(t):
    return hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()

def transfer(ev,base,x,live,sync):
    if ev['calls'] or x.ndim!=2 or x.shape[0]!=64 or not x.is_contiguous() or x.stride(1)!=1:
        return base()
    ev.update(calls=1,shape=list(x.shape),dtype=str(x.dtype),pointer=x.data_ptr())
    donor=x[62].clone()
    snap=x[63].clone()
    if not torch.isfinite(x).all().item() or torch.equal(snap,donor):return base()
    before=digest(x)
    ev.update(before=before,donor=digest(donor),original=digest(snap))
    try:
        if live:
            ev['lease']=1
            x[63].copy_(donor)
            sync()
            ev['writes']=1
            ev['changed']=int((x[63]!=snap).sum().item())
        ev['input_sha']=digest(x)
        ev['reader_sha']=digest(x[63])
        y=base()
        sync()
        t=y[0] if isinstance(y,tuple) else y
        if (isinstance(t,torch.Tensor) and x.shape==t.shape and x.data_ptr()!=t.data_ptr()
                and torch.isfinite(t).all().item() and digest(x)==ev['input_sha']):
            ev.update(output=digest(t[63]),ref=digest(t[62]),reads=1)
        return y
    finally:
        if live:
            x[63].copy_(snap)
            sync()
        ev['restored_sha']=digest(x)
        assert ev['restored_sha']==before
        ev['lease']=0

class Buffer:
    @torch.inference_mode()
    def buffer17(self,mode,action,plan,owner):
        r=dict(rank=int(self.rank),pid=os.getpid())
        try:
            assert __debug__ and os.environ.get('DCAT_POSITION_ADMIN')=='projection23'
            assert hashlib.sha256(Path('/evidence/buffer17.py').read_bytes()).hexdigest()==plan
            cfg=self.model_runner.vllm_config
            assert str(cfg.load_config.load_format)=='dummy' and cfg.scheduler_config.max_num_seqs==1
            assert cfg.model_config.enforce_eager and not cfg.cache_config.enable_prefix_caching
            r.update(tp=list(get_tp_group().ranks),ep=list(get_ep_group().ranks))
            assert mode==20 and r['tp']==r['ep']==[0,1]
            if action=='audit':r['idle']=not hasattr(self,'_buffer17')
            elif action=='close':
                ev,mod,old,fn,owned=self._buffer17
                assert ev['owner']==owner and mod.forward is fn
                torch.npu.synchronize()
                if owned:mod.forward=old
                else:delattr(mod,'forward')
                assert mod.forward==old and not ev['lease']
                del self._buffer17
                r.update(ev,restored=True,bytes_check=[])
            else:
                assert action in ('observe','inject') and not hasattr(self,'_buffer17')
                modules=dict(self.model_runner.model.named_modules())
                rows=[(n,m) for n,m in modules.items() if n.endswith('layers.0.input_layernorm') and 'vision' not in n]
                assert len(rows)==1,[n for n in modules if n.endswith('input_layernorm')]
                site,mod=rows[0]
                assert 'rmsnorm' in type(mod).__name__.lower(),type(mod)
                r['components']={n:[type(m).__name__,type(getattr(m,'quant_method',None)).__name__]
                    for n,m in modules.items() if '.layers.' in n and 'vision' not in n and '.experts.' not in n and n.count('.')<=7}
                ev=dict(site=site,consumer=type(mod).__name__,calls=0,writes=0,reads=0,changed=0,owner=owner,lease=0)
                old=mod.forward
                owned='forward' in vars(mod)
                def fn(*a,**kw):
                    x=a[0] if a else kw.get('x')
                    if not isinstance(x,torch.Tensor):return old(*a,**kw)
                    ev.setdefault('seen',list(x.shape))
                    if len(a)>1 and a[1] is not None or kw.get('residual') is not None:return old(*a,**kw)
                    try:return transfer(ev,lambda:old(*a,**kw),x,action=='inject',torch.npu.synchronize)
                    except BaseException:
                        Path('/evidence/buffer-first-'+str(self.rank)+'.txt').write_text(traceback.format_exc())
                        raise
                mod.forward=fn
                self._buffer17=ev,mod,old,fn,owned
                r.update(ev)
        except Exception as exc:
            r['error']=traceback.format_exc()
            frame=traceback.extract_tb(exc.__traceback__)[-1]
            r['first_operation']=[frame.filename,frame.lineno,frame.name,frame.line]
        return r
