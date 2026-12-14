"""Quantized dummy-only tests. No installed weights, hooks or page data are modified in place."""
import hashlib
from pathlib import Path
import torch,torch_npu
from torch.utils._python_dispatch import TorchDispatchMode
from routing_probe import same,digest,clipped_codes

def weights_like(w,seed):
    assert w.ndim==2 and w.dtype==torch.int8 and w.numel()<=64*1024**2
    rng=torch.Generator(device='cpu').manual_seed(seed)
    cpu=torch.randint(-7,8,w.shape,generator=rng,dtype=torch.int8)
    fmt=torch_npu.get_npu_format(w)
    assert fmt in (2,29)
    v=cpu.to(w.device)
    if fmt==29:v=torch_npu.npu_format_cast(v,29)
    assert v.shape==w.shape and torch_npu.get_npu_format(v)==fmt and w.data_ptr()!=v.data_ptr()
    return v

def shared(ev,pins,model,live):
    choices=[(name,m) for name,m in model.named_modules() if name.endswith('.mlp') and '.layers.' in name
             and getattr(m,'hash',None) is False and m.gate.tid2eid is None and m.shared_experts is not None]
    name,mlp=max(choices,key=lambda kv:int(kv[0].split('.layers.')[1].split('.')[0]))
    g,d=mlp.shared_experts.gate_up_proj,mlp.shared_experts.down_proj
    assert g.weight.shape[1]==2*d.weight.shape[0] and d.weight.shape[1]==g.weight.shape[0]
    gate,down=weights_like(g.weight,173),weights_like(d.weight,179)
    gs=torch.full_like(g.weight_scale_fp32,1/128)
    ds=torch.full_like(d.weight_scale,1/128)
    ev.update(site=name+'.shared_experts',fixture='int8-private-173-179',gate_shape=list(gate.shape),
              gate_hash=digest(gate),down_hash=digest(down),gate_before=digest(g.weight),down_before=digest(d.weight),
              gate_scale=digest(gs),down_scale=digest(ds),gate_calls=0,down_calls=0)
    seen={}
    def qmm(base,*args,**kw):
        if len(args)>=3 and same(args[1],g.weight):
            ev['gate_calls']+=1
            if args[0].shape[0]!=64 or kw.get('output_dtype')!=torch.int32:
                ev['gap']='GATE_ABI'
                return base(*args,**kw)
            y=base(args[0],gate,args[2],*args[3:],**kw)
            ev.update(x=digest(args[0]),gate_out=digest(y),gate_nonzero=int(torch.count_nonzero(y).item()))
            seen['gate']=y
            return y
        if len(args)>=3 and same(args[1],d.weight):
            ev['down_calls']+=1
            if 'codes' in seen and same(args[0],seen['codes']) and same(kw.get('pertoken_scale'),seen['scale']):
                ev.update(operand=digest(args[0]),operand_scale=digest(kw['pertoken_scale']))
                y=base(args[0],down,ds,*args[3:],**kw)
                ev.update(output=digest(y),finite=bool(torch.isfinite(y).all().item()),
                          gate_after=digest(g.weight),down_after=digest(d.weight))
                ev['reads']+=1
                ev['consumers'].append('npu_quant_matmul')
                return y
        return base(*args,**kw)
    def fused(base,*args,**kw):
        if not same(kw.get('weight_scale'),g.weight_scale_fp32):return base(*args,**kw)
        if 'gate' not in seen or not same(kw.get('x'),seen['gate']):
            ev['gap']='GATE_JOIN'
            return base(*args,**kw)
        ev['calls']+=1
        ev.update(activation_scale=digest(kw['activation_scale']),gate_used=digest(kw['x']))
        q,s=base(*args,**dict(kw,weight_scale=gs))
        ev.update(before=digest(q),scale=digest(s),shape=list(q.shape),nz=int(torch.count_nonzero(q).item()))
        if q.ndim!=2 or q.dtype!=torch.int8 or s.numel()!=64 or not torch.isfinite(s).all().item():
            ev['gap']='OUT_ABI'
            return q,s
        other=clipped_codes(q,s)
        delta=int((other!=q).sum().item())
        ev.update(oracle=digest(other),delta=delta)
        use=other if live and delta else q
        if live and delta:ev.update(writes=1,changed=delta)
        ev.update(used=digest(use))
        seen.update(codes=use,scale=s)
        return use,s
    pins.bind(torch_npu,'npu_quant_matmul',qmm)
    pins.bind(torch.ops._C_ascend,'npu_dequant_swiglu_quant',fused)

def inventory(ev,pins,model):
    from vllm_ascend.attention import dsa_v41 as ds
    h=hashlib.sha256(Path(ds.__file__).read_bytes()).hexdigest()
    assert h=='9ac07cd6f9643efb032c414df6a06fdd8763942e6a73f44907101a303fd17579'
    ev.update(site='sparse_flash_mla',dsa_sha256=h,steps=[],ops={},qmm=[])
    def sizes(x):return list(x.shape) if isinstance(x,torch.Tensor) else None
    def view(x):return x.flatten()[:32].cpu().tolist() if isinstance(x,torch.Tensor) else None
    def mla(base,q,*args,**kw):
        out=base(q,*args,**kw)
        ev['calls']+=1
        ev['steps'].append(dict(q=sizes(q),k=sizes(kw.get('ori_kv')),cmp=sizes(kw.get('cmp_kv')),
            ratio=kw.get('cmp_ratio'),layout=kw.get('layout_kv'),mask=kw.get('ori_mask_mode'),
            left=kw.get('ori_win_left'),right=kw.get('ori_win_right'),used=view(kw.get('seqused_ori_kv')),
            table=view(kw.get('ori_block_table')),cu_q=view(kw.get('cu_seqlens_q')),
            cmp_used=view(kw.get('seqused_cmp_kv')),cmp_table=view(kw.get('cmp_block_table')),
            inputs=sorted(kw),result=sizes(out[0])))
        ev['reads']+=1
        return out
    def qmm(base,*args,**kw):
        y=base(*args,**kw)
        item=dict(input=sizes(args[0]),weight=sizes(args[1]),bias=sizes(kw.get('bias')),output=sizes(y),
                  positional=len(args),kwargs=sorted(kw))
        if item not in ev['qmm'] and len(ev['qmm'])<80:ev['qmm'].append(item)
        return y
    class Watch(TorchDispatchMode):
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            y=func(*args,**(kwargs or {}))
            k=func._schema.name
            if any(x in k.lower() for x in ('addmm','::mm','matmul','linear','gemm')):
                pair=[sizes(x) for x in args[:3]]
                used=ev['ops'].setdefault(k,[])
                if pair not in used and len(used)<10:used.append(pair)
            return y
    def forward(base,*a,**kw):
        with Watch():return base(*a,**kw)
    pins.bind(torch.ops._C_ascend,'npu_sparse_flash_mla',mla)
    pins.bind(torch_npu,'npu_quant_matmul',qmm)
    pins.bind(model,'compute_logits',forward)

def install(ev,pins,model,cfg,mode,live):
    assert mode in (3,33)
    if mode==3:shared(ev,pins,model,live)
    else:
        assert not live
        inventory(ev,pins,model)
