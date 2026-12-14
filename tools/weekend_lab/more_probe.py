"""Fixed additional development sites. Only a dedicated dummy, one request, all ranks."""
import torch,torch_npu,os,hashlib,traceback
from pathlib import Path
from torch.utils._python_dispatch import TorchDispatchMode
from projection_probe import Projection,same,get_tp_group,get_ep_group

class Noise(TorchDispatchMode):
    def __init__(self,prob,record,write):
        super().__init__()
        self.p,self.r,self.write=prob,record,write
        self.q=None

    def __torch_dispatch__(self,f,types,args=(),kwargs=None):
        kw=kwargs or {}
        op=f._schema.name
        if op=='aten::exponential_':
            self.q=f(*args,**kw)
            return self.q
        if op=='aten::div_' and len(args)>1 and same(args[0],self.p):
            q=args[1]
            if (q.dtype==torch.float32 and q.shape==self.p.shape and q.shape[0]==1
                    and self.q is not None and same(q.flatten(),self.q.flatten())):
                self.r['calls']+=1
                if self.write:
                    new=q.clone()
                    new[:,1::2]*=65536
                    self.r['changed']+=int(torch.count_nonzero(new!=q).item())
                    self.r['writes']+=1
                    out=f(args[0],new,**kw)
                else:out=f(*args,**kw)
                self.r['reads']+=1
                self.r['consumers'].append(op)
                return out
        return f(*args,**kw)


def nz_requant(snapshot,op,*,shape=(1280,4096)):
    """Only permutation-invariant, elementwise int8 on a full, padding-free NZ allocation."""
    import ctypes
    w=snapshot.tensor
    witness=snapshot.witness
    assert shape in ((1280,4096),(2048,4608))
    assert w.dtype==torch.int8 and tuple(w.shape)==shape and w.storage_offset()==0
    assert witness.format==29 and snapshot.size==w.numel()==len(snapshot.saved)
    assert witness.read()==snapshot.saved
    src=torch.frombuffer(bytearray(snapshot.saved),dtype=torch.int8)
    new=op(src)
    assert new.dtype==src.dtype and new.shape==src.shape
    assert torch.equal(new,(src.int()+96).clamp(-128,127).to(torch.int8))
    changed=int((new!=src).sum())
    assert changed>0
    raw=new.numpy().tobytes()
    assert witness.read()==snapshot.saved
    payload=ctypes.create_string_buffer(raw)
    rc=witness.copy(snapshot.storage.data_ptr(),snapshot.size,payload,snapshot.size,1)
    if rc:raise RuntimeError('NZ_WRITE_FAILED:'+str(rc))
    witness.stream.synchronize()
    assert witness.read()==raw
    return changed,hashlib.sha256(raw).hexdigest()


class More(Projection):
    @torch.inference_mode()
    def more14(self,mode,action,plan,owner):
        r=dict(rank=int(self.rank),pid=os.getpid())
        try:
            assert __debug__ and os.environ.get('DCAT_POSITION_ADMIN')=='projection23'
            assert hashlib.sha256(Path('/evidence/more_probe.py').read_bytes()).hexdigest()==plan
            runner=self.model_runner
            cfg=runner.vllm_config
            assert str(cfg.load_config.load_format)=='dummy' and cfg.scheduler_config.max_num_seqs==1
            assert cfg.model_config.enforce_eager and not cfg.cache_config.enable_prefix_caching
            r.update(tp=list(get_tp_group().ranks),ep=list(get_ep_group().ranks))
            assert r['tp']==r['ep']==[0,1]
            if action=='audit':
                r['idle']=not hasattr(self,'_more14') and not hasattr(self,'_projection23')
            elif action=='close':
                ev,target,attr,wrapper,base,snapshots=self._more14
                assert ev['owner']==owner and ev['mode']==mode
                torch.npu.synchronize()
                assert getattr(target,attr) is wrapper
                setattr(target,attr,base)
                restored=[s.restore() for s in snapshots]
                torch.npu.synchronize()
                assert getattr(target,attr) is base
                del self._more14
                r.update(ev,restored=True,bytes_check=restored)
            else:
                assert action in ('observe','inject') and not hasattr(self,'_more14') and not hasattr(self,'_projection23')
                assert mode in (24,2,21)
                ev=dict(owner=owner,mode=mode,calls=0,reads=0,changed=0,writes=0,consumers=[],phase=action)
                live=action=='inject'
                snapshots=[]
                updates=[]
                if mode==24:
                    import vllm_ascend.sample.sampler as target
                    attr='random_sample'
                    base=getattr(target,attr)
                    ev.update(site='random_sample.exponential_noise')
                    def wrapper(probs,generators):
                        with Noise(probs,ev,live):return base(probs,generators)
                else:
                    from fault_injection.b3.storage import Snapshot,DenseRegionSnapshot
                    from fault_injection.b3.primitives import weight_requant
                    modules=dict(runner.model.named_modules())
                    suffix='.layers.2.self_attn.wo_b'
                    names=[k for k,m in modules.items() if k.endswith(suffix) and m.weight.dtype==torch.int8]
                    if not names:
                        suffix='.layers.2.self_attn.indexer.wq_b'
                        names=[k for k,m in modules.items() if k.endswith(suffix) and m.weight.dtype==torch.int8]
                    site,=names
                    m=modules[site]
                    w,s=m.weight,m.weight_scale
                    assert w.dtype==torch.int8 and s.dtype==torch.bfloat16 and not w.requires_grad
                    assert w.ndim==2 and s.numel()==w.shape[-1] and s.is_contiguous()
                    assert all(p is w for p in runner.model.parameters() if p.data_ptr()==w.data_ptr())
                    assert all(p is s for p in runner.model.parameters() if p.data_ptr()==s.data_ptr())
                    ev.update(site=site+('.weight' if mode==2 else '.weight_scale'),weight=list(w.shape),scale=list(s.shape))
                    if live:
                        if mode==2:
                            snapshots=[Snapshot(w,1<<28)]
                            if suffix.endswith('.indexer.wq_b'):
                                assert snapshots[0].size==w.numel()
                                updates=[(w,None)]
                            else:updates=[(w,weight_requant(w))]
                        else:
                            derived=m.weight_scale_fp32
                            assert torch.equal(s.float(),derived) and derived.is_contiguous()
                            limit=s.float().abs().amax()
                            assert bool(torch.isfinite(limit)) and float(limit)>0
                            new=(torch.ones_like(s,dtype=torch.float32)*limit*64).to(s.dtype)
                            assert bool(torch.isfinite(new).all())
                            updates=[(s,new),(derived,new.float())]
                            snapshots=[DenseRegionSnapshot(t,1<<24) for t,v in updates]
                    target=torch_npu
                    attr='npu_quant_matmul'
                    base=getattr(target,attr)
                    def wrapper(*args,**kw):
                        result=base(*args,**kw)
                        if len(args)>=2 and same(args[1],w) and same(args[2] if len(args)>2 else kw.get('scale'),s):
                            ev['calls']+=1
                            ev['reads']+=1
                            ev['consumers'].append('npu_quant_matmul')
                        return result
                self._more14=(ev,target,attr,wrapper,base,snapshots)
                setattr(target,attr,wrapper)
                for t,y in updates:
                    if y is None:
                        ev['changed'],ev['changed_sha256']=nz_requant(snapshots[0],weight_requant)
                        ev['layout']='NZ_INT8_FULL_NO_PADDING'
                        continue
                    count=int(torch.count_nonzero(t!=y).item())
                    assert count>0
                    t.copy_(y)
                    assert torch.equal(t,y)
                    ev['changed']+=count
                if updates:ev['writes']=1
                torch.npu.synchronize()
                r.update(ev)
        except Exception:
            trace=traceback.format_exc()
            r['error']=trace
            frame=traceback.extract_tb(__import__('sys').exc_info()[2])[-1]
            r['first_operation']=[frame.filename,frame.lineno,frame.name,frame.line]
        return r
