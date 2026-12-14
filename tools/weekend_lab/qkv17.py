"""Local isolated real-weight QKV trials. No installation into a serving process."""
import hashlib,json,os,traceback
from pathlib import Path
import torch,torch_npu
from more_probe import nz_requant,same,get_tp_group
from routing_probe import Pins,digest
from fault_injection.b3.storage import Snapshot,DenseRegionSnapshot
from fault_injection.b3.primitives import weight_requant,activation_quant
HANDLERS={9:'saturation',11:'requant',37:'floor'}

def unique_parameter(module,tensor):
    address=tensor.untyped_storage().data_ptr()
    names=[name for name,p in module.named_parameters(remove_duplicate=False)
           if p.untyped_storage().data_ptr()==address]
    if len(names)!=1:raise ValueError(('EXPECTED_ONE_STORAGE_BINDING',names))
    return names[0]

def install(ev,pins,snaps,m,mode,live):
    w,s=m.weight,m.weight_scale
    if live and mode==2:
        snap=Snapshot(w,1<<25)
        snaps.append(snap)
        ev['changed'],ev['written']=nz_requant(snap,weight_requant,shape=(2048,4608))
    elif live and mode==21:
        d=getattr(m,'weight_scale_fp32',None)
        if d is not None:assert d.dtype==torch.float32 and torch.equal(d,s.float())
        value=(s.float().abs().amax()*64).expand_as(s).to(s.dtype).contiguous()
        assert torch.isfinite(value).all().item() and (value>0).all().item()
        changes=[(s,value)] if d is None else [(s,value),(d,value.float())]
        snaps.extend(DenseRegionSnapshot(t,1<<20) for t,v in changes)
        for t,v in changes:
            ev['changed']+=int((t!=v).sum().item())
            t.copy_(v)
            assert torch.equal(t,v)
        ev['written']=digest(s)
    if snaps:
        assert ev['changed']>0
        ev['writes']=1
    cache={}
    def dq(base,x,*args,**kw):
        pair=base(x,*args,**kw)
        if isinstance(x,torch.Tensor) and x.ndim==2 and x.shape[-1]==2048 and isinstance(pair,(list,tuple)) and len(pair)==2:
            cache.update(source=x,pair=pair)
        return pair
    def qmm(base,*a,**kw):
        weight=a[1] if len(a)>1 else kw.get('x2')
        if not same(weight,w):return base(*a,**kw)
        args=list(a)
        q=a[0] if a else kw.get('x1')
        scale=a[2] if len(a)>2 else kw.get('scale')
        ps=kw.get('pertoken_scale')
        record=dict(shape=list(q.shape),scale=same(scale,s),dynamic='pair' in cache and
            same(q,cache['pair'][0]) and same(ps,cache['pair'][1]))
        ev['calls']+=1
        ev['steps'].append(record)
        if not record['scale']:return base(*a,**kw)
        if mode in (*HANDLERS,31,20):
            if not record['dynamic']:return base(*a,**kw)
            if live:
                if mode==31:nq,ns=q,ps/256
                elif mode==20:
                    if q.shape[0]<2:return base(*a,**kw)
                    nq,ns=q.clone(),ps
                    nq[-1].copy_(q[-2])
                else:nq,ns=activation_quant(cache['source'],ps,HANDLERS[mode])
                change=int((q!=nq).sum().item())+int((ps!=ns).sum().item())
                if not change:return base(*a,**kw)
                ev['writes']+=1
                ev['changed']+=change
                if mode==20:
                    # Physical input bytes, at the read boundary.
                    saved=q[-1].clone()
                    record.update(before=digest(q),donor=digest(q[-2]))
                else:
                    if args:args[0]=nq
                    else:kw['x1']=nq
                    kw['pertoken_scale']=ns
        if mode==2 and live and not ev['reads']:
            assert snaps[0].digest()==ev['written']
        if mode==21 and live:assert digest(scale)==ev['written']
        try:
            if live and mode==20:
                q[-1].copy_(nq[-1])
                assert digest(q[-1])==record['donor']
            out=base(*args,**kw)
            record['output']=digest(out[-1])
            ev['reads']+=1
        finally:
            if live and mode==20:
                q[-1].copy_(saved)
                record['restored']=digest(q)
                assert record['restored']==record['before']
        cache.clear()
        return out
    pins.bind(torch_npu,'npu_dynamic_quant',dq)
    pins.bind(torch_npu,'npu_quant_matmul',qmm)

class QKV:
    @torch.inference_mode()
    def qkv17(self,action,mode,owner,plan):
        r=dict(rank=int(self.rank),pid=os.getpid())
        try:
            assert __debug__ and os.environ.get('DCAT_POSITION_ADMIN')=='qkv17'
            assert hashlib.sha256(Path('/evidence/qkv17.py').read_bytes()).hexdigest()==plan
            cfg=self.model_runner.vllm_config
            assert cfg.scheduler_config.max_num_seqs==(8 if mode==10 else 1) and cfg.model_config.enforce_eager
            assert not cfg.cache_config.enable_prefix_caching and str(cfg.model_config.model)=='/model'
            tp=get_tp_group()
            r.update(tp=list(tp.ranks),tp_rank=int(tp.rank_in_group),ep_enabled=bool(cfg.parallel_config.enable_expert_parallel))
            assert r['tp']==[0,1] and r['tp_rank']==int(self.rank) and not r['ep_enabled']
            r['ep']=[int(self.rank)]
            r['idle']=not hasattr(self,'_qkv17')
            if action=='audit':return r
            if action=='close':
                if r['idle']:return dict(r,unchanged=True)
                ev,pins,snaps=self._qkv17
                assert ev['owner']==owner and ev['mode']==mode and not ev.get('pending')
                torch.npu.synchronize()
                pins.remove()
                proof=[s.restore() for s in snaps]
                torch.npu.synchronize()
                del self._qkv17
                return dict(r,**ev,proof=proof,restored=True)
            recipe=json.loads(Path('/evidence/qkv-site.json').read_bytes())
            assert r['idle'] and mode in recipe['rows']
            site=recipe['site']
            m=dict(self.model_runner.model.named_modules())[site]
            w,s=m.weight,m.weight_scale
            assert type(m).__name__=='AscendQKVParallelLinear'
            assert type(m.quant_method.quant_method).__name__=='AscendW8A8DynamicLinearMethod'
            assert w.dtype==torch.int8 and list(w.shape)==[2048,4608] and torch_npu.get_npu_format(w)==29
            assert list(s.shape)==[4608] and s.dtype==torch.bfloat16 and torch.isfinite(s).all().item()
            for t in (w,s):
                assert t.is_contiguous() and not t.requires_grad and not t.storage_offset()
                assert t.untyped_storage().nbytes()==t.numel()*t.element_size()
                unique_parameter(self.model_runner.model,t)
            role_mode=mode in (3,6,12,18,19,22,30,39)
            if mode in (15,26):
                site='language_model.model.layers.0.linear_attn' if mode==15 else 'language_model.model.layers.3'
            if mode==13:
                import qflow17
                site=qflow17.SITE
            if mode in (14,40,41):
                site=site.rsplit('.',1)[0]
            if role_mode:
                import qroles17
                site=qroles17.role(self.model_runner.model,site,mode)
                assert self.model_runner.model.get_submodule(site) is not None
            r.update(site=site,weight=list(w.shape),dtype=str(w.dtype),scale=list(s.shape))
            if action=='preflight':return r
            assert action in ('observe','inject')
            ev=dict(owner=owner,site=site,mode=mode,reads=0,writes=0,calls=0,changed=0,steps=[])
            pins,snaps=Pins(),[]
            self._qkv17=ev,pins,snaps
            if mode==10:
                import qbatch17
                qbatch17.install(self.model_runner,m,ev,pins,action=='inject')
            elif mode in (15,26):
                import qstorage17
                fn=qstorage17.detach if mode==15 else qstorage17.destination
                fn(self.model_runner.model.get_submodule(site),ev,pins,action=='inject')
            elif mode==13:
                qflow17.router(self.model_runner.model.get_submodule(site),ev,pins,action=='inject')
            elif mode in (14,40,41):
                import qcache17
                qcache17.install(self.model_runner.model.get_submodule(site),ev,pins,mode,action=='inject')
            elif role_mode:
                token=int(json.loads(Path('/evidence/base0.json').read_bytes())['choices'][0]['token_ids'][0])
                qroles17.install(self.model_runner.model,ev,pins,snaps,mode,action=='inject',token)
            else:
                assert mode in (2,21,9,11,31,37,20)
                install(ev,pins,snaps,m,mode,action=='inject')
            torch.npu.synchronize()
            r.update(ev)
        except Exception as exc:
            frame=traceback.extract_tb(exc.__traceback__)[-1]
            r.update(error=traceback.format_exc(),first_operation=[frame.filename,frame.lineno,frame.name,frame.line])
        return r
