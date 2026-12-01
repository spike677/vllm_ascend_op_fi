"""Capture actual FIA arguments at the first full-attention impl; no model writes.

Replay uses private, repaged copies with an identical valid-token sequence.
"""
import hashlib,json,math,traceback
from pathlib import Path
import torch
from torch.utils._python_dispatch import TorchDispatchMode,_disable_current_modes


def digest(t):
    return hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def tensor(value):
    if isinstance(value,torch.Tensor):return value
    assert isinstance(value,(tuple,list)) and len(value)==1 and isinstance(value[0],torch.Tensor)
    return value[0]


def replace_tensor(original,value):
    return [value] if isinstance(original,list) else (value,) if isinstance(original,tuple) else value


def cpu(value):
    if isinstance(value,torch.Tensor):return value.detach().cpu().clone()
    if isinstance(value,list):return [cpu(v) for v in value]
    if isinstance(value,tuple):return tuple(cpu(v) for v in value)
    if isinstance(value,dict):return {k:cpu(v) for k,v in value.items()}
    assert value is None or isinstance(value,(int,float,str,bool)),type(value)
    return value


def device(value,where):
    if isinstance(value,torch.Tensor):return value.to(where)
    if isinstance(value,list):return [device(v,where) for v in value]
    if isinstance(value,tuple):return tuple(device(v,where) for v in value)
    if isinstance(value,dict):return {k:device(v,where) for k,v in value.items()}
    return value


def logical_kv(values):
    k=tensor(values['key']);v=tensor(values['value']);bt=values.get('block_table')
    lengths=values['actual_seq_lengths_kv']
    lengths=lengths.tolist() if isinstance(lengths,torch.Tensor) else list(lengths)
    assert len(lengths)==1,'SINGLE_REQUEST_CAPTURE_REQUIRED'
    length=int(lengths[0]);bs=int(values['block_size']);n=int(values['num_key_value_heads'])
    if bt is None:
        assert k.ndim==3 and k.shape[1]==n
        return k[:length].clone(),v[:length].clone(),'DENSE_TND'
    assert bt.shape[0]==1
    ids=bt[0,:math.ceil(length/bs)].long()
    assert bool((ids>=0).all()) and bool((ids<k.shape[0]).all())
    def unpack(x):
        used=x.index_select(0,ids)
        if x.ndim==3:
            assert x.shape[1]==bs and x.shape[2]%n==0
            return used.reshape(-1,n,x.shape[2]//n)[:length].clone()
        assert x.ndim==4
        if x.shape[1]==bs and x.shape[2]==n:return used.reshape(-1,n,x.shape[3])[:length].clone()
        assert x.shape[1]==n and x.shape[2]==bs
        return used.permute(0,2,1,3).reshape(-1,n,x.shape[3])[:length].clone()
    return unpack(k),unpack(v),'PAGED'


def repage(k,v,bs,*,table_dtype=torch.int32):
    assert k.shape==v.shape and k.ndim==3 and bs>0
    length,n,d=k.shape;pages=math.ceil(length/bs)
    out=[]
    for x in (k,v):
        y=torch.zeros((pages,bs,n*d),dtype=x.dtype,device=x.device)
        y.view(-1,n,d)[:length].copy_(x)
        assert digest(y.view(-1,n,d)[:length])==digest(x),'LOGICAL_KV_CHANGED'
        out.append(y)
    table=torch.arange(pages,device=k.device,dtype=table_dtype).reshape(1,-1)
    return *out,table


def difference(actual,reference):
    assert actual.shape==reference.shape and actual.dtype==reference.dtype
    same=actual.contiguous().view(torch.uint8).reshape(-1,actual.element_size())==reference.contiguous().view(torch.uint8).reshape(-1,reference.element_size())
    delta=(actual.float()-reference.float()).abs()
    return dict(changed_elements=int((~same.all(-1)).sum()),max_abs=float(delta.max()),
                max_rel=float((delta/reference.float().abs().clamp_min(1e-30)).max()))


class CaptureMode(TorchDispatchMode):
    def __init__(self,owner):super().__init__();self.owner=owner
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        kw=kwargs or {};schema=func._schema
        self.owner.observed[schema.name]=self.owner.observed.get(schema.name,0)+1
        if schema.name!='npu::npu_fused_infer_attention_score':return func(*args,**kw)
        values={a.name:args[i] if i<len(args) else kw.get(a.name,a.default_value) for i,a in enumerate(schema.arguments)}
        query=values['query'];phase='decode' if query.shape[0]==1 else 'prefill'
        if phase in self.owner.saved:return func(*args,**kw)
        with _disable_current_modes():
            assert values['input_layout']=='TND' and values['sparse_mode']==3
            assert query.dtype==torch.bfloat16 and query.shape[-2:]==(12,256)
            k,v,layout=logical_kv(values)
            snapshot={key:cpu(value) for key,value in values.items() if key not in ('key','value','workspace','out')}
            # Only valid logical tokens plus actual referenced pages are retained.
            bt=values.get('block_table')
            if bt is None:
                snapshot['key']=cpu(values['key']);snapshot['value']=cpu(values['value'])
            else:
                bs=values['block_size'];ids=bt[0,:math.ceil(k.shape[0]/bs)].long()
                snapshot['original_block_ids']=cpu(ids)
                snapshot['original_block_table_shape']=list(bt.shape)
                snapshot['key']=replace_tensor(values['key'],cpu(tensor(values['key']).index_select(0,ids)))
                snapshot['value']=replace_tensor(values['value'],cpu(tensor(values['value']).index_select(0,ids)))
                snapshot['block_table']=torch.arange(len(ids),dtype=bt.dtype).reshape(1,-1)
            snapshot.update(logical_key=cpu(k),logical_value=cpu(v),original_layout=layout,
                            operator_schema=str(schema),phase=phase,site=self.owner.site)
        result=func(*args,**kw)
        with _disable_current_modes():
            snapshot['native_output']=cpu(result[0]);path=Path('/evidence')/f'fia-{phase}-rank{self.owner.rank}.pt'
            torch.save(snapshot,path);self.owner.saved[phase]=dict(file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                bytes=path.stat().st_size,query_shape=list(query.shape),logical_kv_shape=list(k.shape),
                logical_key_sha256=digest(k),logical_value_sha256=digest(v),original_layout=layout)
        return result


class Capture:
    def __init__(self,worker):
        self.worker=worker;self.rank=worker.rank;self.saved={};self.observed={};self.impl_calls=0
        candidates=[(name,m) for name,m in worker.model_runner.model.named_modules()
                    if getattr(m,'impl',None) is not None and type(m.impl).__name__=='AscendAttentionBackendImpl']
        assert candidates
        candidates.sort(key=lambda pair:int(pair[0].split('.layers.')[1].split('.')[0]))
        self.site,module=candidates[0];self.impl=module.impl
        assert 'forward' not in vars(self.impl),'FIA_IMPL_ALREADY_WRAPPED'
        original=self.impl.forward
        def forward(*args,**kwargs):
            self.impl_calls+=1
            with CaptureMode(self):return original(*args,**kwargs)
        self.wrapper=forward;self.impl.forward=forward
    def stop(self):
        assert self.impl.forward is self.wrapper
        del self.impl.forward
        return dict(rank=self.rank,site=self.site,captures=self.saved,methods_restored=True,
                    impl_calls=self.impl_calls,observed_operator_counts=self.observed)


def replay(rank):
    import torch_npu
    results=[]
    # Documented prefill multiples plus a bounded decode-alignment survey.
    candidates=[128,64,256,384,512]+[n for n in range(16,513,16) if n not in (64,128,256,384,512)]
    for phase in ('prefill','decode'):
        p=Path('/evidence')/f'fia-{phase}-rank{rank}.pt'
        data=torch.load(p,weights_only=False,map_location='cpu')
        original={k:v for k,v in data.items() if k not in ('original_block_ids','original_block_table_shape',
                  'logical_key','logical_value','original_layout','operator_schema','phase','site','native_output')}
        original.pop('workspace',None);original.pop('out',None)
        where=torch.device('npu',torch.npu.current_device())
        control=dict(rank=rank,phase=phase,kind='captured_native_layout_replay',original_layout=data['original_layout'])
        try:
            options=device(original,where)
            options['key']=tensor(options['key']);options['value']=tensor(options['value'])
            control_values=[]
            for _ in range(3):
                result=torch_npu.npu_fused_infer_attention_score(**options)[0]
                torch.npu.synchronize();control_values.append(result.detach().cpu().clone())
            hashes=[digest(t) for t in control_values]
            control.update(accepted=True,repeat_sha256=hashes,repeat_exact=len(set(hashes))==1,
                           versus_captured=difference(control_values[0],data['native_output']))
        except Exception as error:
            control.update(accepted=False,error=str(error),traceback=traceback.format_exc())
        results.append(control)
        ref=None
        for bs in candidates:
            row=dict(rank=rank,phase=phase,block_size=bs,tiling=None)
            try:
                k,v,bt=repage(data['logical_key'],data['logical_value'],bs)
                options=dict(original,key=k,value=v,block_table=bt,block_size=bs)
                options=device(options,torch.device('npu',torch.npu.current_device()))
                values=[]
                for _ in range(3):
                    out=torch_npu.npu_fused_infer_attention_score(**options)[0]
                    torch.npu.synchronize();values.append(out.detach().cpu().clone())
                hashes=[digest(t) for t in values];row.update(accepted=True,repeat_sha256=hashes,repeat_exact=len(set(hashes))==1)
                if bs==128:ref=values[0]
                assert ref is not None,'REFERENCE128_FAILED'
                row.update(**difference(values[0],ref),versus_captured=difference(values[0],data['native_output']),
                           logical_key_sha256=digest(data['logical_key']),logical_value_sha256=digest(data['logical_value']))
            except Exception as error:row.update(accepted=False,error=str(error),traceback=traceback.format_exc())
            results.append(row)
            (Path('/evidence')/f'fia-replay-rank{rank}.json').write_text(json.dumps(results,indent=2)+'\n')
    return results
