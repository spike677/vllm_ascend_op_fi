"""Transient computation trials on a single dedicated TP2/EP2 dummy prefill."""
import hashlib,os,traceback
from pathlib import Path
import torch,torch_npu
from projection_probe import same,get_tp_group,get_ep_group

def digest(t):
    return hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()

def router_noise(scores):
    step=scores.abs().amax(dim=-1,keepdim=True).clamp_min(1.e-7)/3
    return torch.round(scores/step)*step

def clipped_codes(q,scale):
    from fault_injection.b3.primitives import mantissa
    s=scale.float().view(-1,1)
    safe=torch.where(s>0,s,torch.ones_like(s))
    x=q.float()*s
    y=mantissa(x,0)
    return torch.where(s>0,torch.round(y/safe).clamp(-128,127),q.float()).to(q.dtype)

def wrong(t):
    return torch.cat((t[:-1],t[-2:-1]),dim=0)

class Pins:
    def __init__(self):
        self.items=[]
    def bind(self,obj,key,fn):
        base=getattr(obj,key)
        owned=key in vars(obj)
        if not owned:
            assert base.__self__ is obj and base.__func__ is getattr(type(obj),key)
        def hook(*args,**kw):
            return fn(base,*args,**kw)
        self.items.append((obj,key,base,hook,owned))
        setattr(obj,key,hook)
    def remove(self):
        assert all(getattr(o,k) is h for o,k,b,h,own in self.items)
        for o,k,b,h,own in reversed(self.items):
            if own:
                setattr(o,k,b)
                assert getattr(o,k) is b
            else:
                delattr(o,k)
                assert getattr(o,k).__self__ is o and getattr(o,k).__func__ is b.__func__

def install(ev,pins,model,cfg,mode,live):
    cache={}
    def replace(t,new):
        ev['before']=digest(t)
        if not live:return t
        if not torch.isfinite(new.float()).all().item():return t
        ev['changed']=int((t!=new).sum().item())
        if not ev['changed']:return t
        ev['writes']+=1
        ev['written']=digest(new)
        return new
    def hit(reader):
        ev['reads']+=1
        ev['consumers'].append(reader)
    if mode==22:
        ev.update(site='first_attn.rotary.query',donor=62,destination=63,shapes=[])
        def rotary(base,x,cos,sin,*a,**kw):
            if len(ev['shapes'])<6:ev['shapes'].append([list(x.shape),list(cos.shape),list(sin.shape)])
            if (ev['calls'] or x.ndim!=4 or x.shape[0]!=64 or x.shape[2] not in (32,64)
                    or x.shape[-1]!=512 or cos.shape!=sin.shape or cos.shape[0]!=64
                    or kw.get('negate_sin') or kw.get('rotary_mode')!='interleave'):
                return base(x,cos,sin,*a,**kw)
            ev['calls']+=1
            pair=torch.stack([cos,sin],dim=1)
            new=replace(pair,wrong(pair))
            before=x[-1].clone()
            if live:
                cos,sin=new[:,0].contiguous(),new[:,1].contiguous()
            ev['reader_input']=digest(torch.stack([cos,sin],dim=1))
            result=base(x,cos,sin,*a,**kw)
            ev['rotated']=int((before!=x[-1]).sum().item())
            ev['input_nonzero']=int(torch.count_nonzero(before).item())
            ev['output_sha']=digest(x[-1])
            ev['input_sha']=digest(before)
            if ev['rotated'] and ev['reader_input']==ev.get('written',ev['before']):
                hit('inplace_partial_rotary_mul')
            return result
        pins.bind(torch.ops._C_ascend,'inplace_partial_rotary_mul',rotary)
        return
    choices=[(k,m) for k,m in model.named_modules() if k.endswith('.mlp') and '.layers.' in k
             and getattr(m,'hash',None) is False and m.gate.tid2eid is None and m.shared_experts is not None]
    site,layer=max(choices,key=lambda km:int(km[0].split('.layers.')[1].split('.')[0]))
    ev.update(site=site,hash_routing=layer.hash,candidates=[k for k,m in choices])
    if mode==3:
        shared=layer.shared_experts
        ev.update(site=site+'.shared_experts.act_fn',paths=[])
        def fused(base,*a,**kw):
            result=base(*a,**kw)
            if same(kw.get('weight_scale'),shared.gate_up_proj.weight_scale_fp32):
                ev['paths'].append('fused')
                ev['source_nonzero']=int(torch.count_nonzero(result[0]).item())
                q,s=result
                if q.ndim==2 and q.dtype==torch.int8 and q.shape[0]==s.numel() and torch.isfinite(s).all().item():
                    ev['calls']+=1
                    cache['codes']=replace(q,clipped_codes(q,s))
                    cache['scale']=s
                    return cache['codes'],s
            return result
        def product(base,*a,**kw):
            y=base(*a,**kw)
            if len(a)>=2 and same(a[1],shared.down_proj.weight):
                ev['paths'].append('down')
                if ('codes' in cache and same(a[0],cache['codes']) and
                    same(kw.get('pertoken_scale'),cache['scale'])):
                    hit('npu_quant_matmul')
            return y
        def act(base,*a,**kw):
            from fault_injection.b3.primitives import mantissa
            x=base(*a,**kw)
            ev['paths'].append('unfused')
            ev['source_nonzero']=int(torch.count_nonzero(x).item())
            ev['dtype']=str(x.dtype)
            if x.dtype in (torch.bfloat16,torch.float16,torch.float32):
                ev['calls']+=1
                cache['x']=replace(x,mantissa(x,0))
                return cache['x']
            return x
        def down(base,*a,**kw):
            y=base(*a,**kw)
            if a and 'x' in cache and same(a[0],cache['x']):hit('down_proj.forward')
            return y
        if isinstance(getattr(shared.gate_up_proj,'weight_scale_fp32',None),torch.Tensor):
            pins.bind(torch.ops._C_ascend,'npu_dequant_swiglu_quant',fused)
            pins.bind(torch_npu,'npu_quant_matmul',product)
        pins.bind(shared.act_fn,'forward',act)
        pins.bind(shared.down_proj,'forward',down)
        return
    assert mode==13
    runner=layer.experts
    expert=runner.routed_experts
    n=cfg.n_routed_experts
    ev.update(site=site+'.gate',internal_router=runner.is_internal_router,experts=n,topk=cfg.num_experts_per_tok)
    def score(x):
        ev['score_shape']=list(x.shape)
        if x.ndim==2 and x.shape[-1]==n and x.dtype==torch.float32 and torch.isfinite(x).all().item():
            cache['scores']=x
            ev['producer']=digest(x)
        return x
    def produce(base,*a,**kw):
        return score(base(*a,**kw))
    def linear(base,*a,**kw):
        weight=a[1] if len(a)>1 else kw.get("weight")
        y=base(*a,**kw)
        return score(y) if same(weight,layer.gate.weight) else y
    def select(base,*a,**kw):
        x=kw['router_logits']
        ev.update(selected_shape=list(x.shape),selected_input=digest(x))
        if 'scores' in cache and ev['producer']==ev['selected_input'] and x.shape==cache['scores'].shape:
            ev['calls']+=1
            kw['router_logits']=replace(x,router_noise(x))
            cache['picked']=base(*a,**kw)
            w,i=cache['picked']
            ev.update(ids=digest(i),weights=digest(w),selection=list(i.shape))
            return w,i
        return base(*a,**kw)
    def dispatch(base,*a,**kw):
        i,w=kw['topk_ids'],kw['topk_weights']
        matches=('picked' in cache and kw['layer'] is expert and same(i,cache['picked'][1])
            and same(w,cache['picked'][0]) and digest(i)==ev['ids'] and digest(w)==ev['weights']
            and list(i.shape)==[ev['score_shape'][0],ev['topk']] and torch.isfinite(w).all().item()
            and bool(((i>=0)&(i<n)).all().item()))
        y=base(*a,**kw)
        if matches:hit('_select_experts -> quant_method.apply')
        return y
    if runner.is_internal_router:pins.bind(runner,'_apply_router_linear',produce)
    else:pins.bind(torch.nn.functional,'linear',linear)
    pins.bind(expert,'_select_experts',select)
    pins.bind(expert.quant_method,'apply',dispatch)

class Paths:
    @torch.inference_mode()
    def paths14(self,mode,action,plan,owner):
        r=dict(rank=int(self.rank),pid=os.getpid())
        try:
            assert __debug__ and os.environ.get('DCAT_POSITION_ADMIN')=='projection23'
            assert hashlib.sha256(Path('/evidence/routing_probe.py').read_bytes()).hexdigest()==plan
            cfg=self.model_runner.vllm_config
            assert str(cfg.load_config.load_format)=='dummy' and cfg.scheduler_config.max_num_seqs==1
            assert cfg.model_config.enforce_eager and not cfg.cache_config.enable_prefix_caching
            r.update(tp=list(get_tp_group().ranks),ep=list(get_ep_group().ranks))
            assert r['tp']==r['ep']==[0,1]
            if action=='audit':r['idle']=not hasattr(self,'_routes14')
            elif action=='close':
                ev,pins=self._routes14
                assert ev['owner']==owner and ev['mode']==mode
                torch.npu.synchronize()
                pins.remove()
                del self._routes14
                r.update(ev,restored=True,bytes_check=[])
            else:
                assert mode in (22,3,13) and action in ('observe','inject') and not hasattr(self,'_routes14')
                ev=dict(owner=owner,mode=mode,calls=0,reads=0,changed=0,writes=0,consumers=[],phase=action)
                pins=Pins()
                self._routes14=ev,pins
                install(ev,pins,self.model_runner.model,cfg.model_config.hf_text_config,mode,action=='inject')
                r.update(ev)
        except Exception as exc:
            r['error']=traceback.format_exc()
            frame=traceback.extract_tb(exc.__traceback__)[-1]
            r['first_operation']=[frame.filename,frame.lineno,frame.name,frame.line]
        return r
