"""Small dedicated V41 fixture. Only the private host row is changed and restored."""
import traceback,torch
from trial_worker41 import Probe,inspect_shards
from packed_1214 import nibble,tests

def desc(t):
    return [str(t.dtype),list(t.shape),str(t.device)]

def packed(m,geo):
    a,b=geo['experts']
    ans={}
    with torch.no_grad():
        for k in ('w13_weight','w2_weight'):
            w=getattr(m,k)
            assert w.size(0)==b-a and w.dtype in (torch.int32,torch.int8)
            # A2 NZ-packed int32 weights cannot be sliced as ND tensors.
            # Inspect the first physical word through a bounded, read-only storage view.
            storage=w.untyped_storage()
            assert w.storage_offset()==0 and storage.nbytes()>=32
            prefix=torch.empty(0,dtype=torch.uint8,device=w.device).set_(storage,0,(32,),(1,))
            raw=prefix.cpu().clone()
            src=bytes(raw.tolist())
            word=nibble(src,0,(src[0]&15)^1,owner=a,start=a,end=b)
            target=raw.to(w.device,copy=True)
            target.copy_(torch.tensor(list(word),dtype=torch.uint8))
            assert bytes(target.cpu().tolist())==word
            target.copy_(raw)
            assert torch.equal(target.cpu(),raw) and torch.equal(prefix.cpu(),raw)
            ans[k]=dict(layout=desc(w),scale=desc(getattr(m,k+'_scale')),restored=True,private_only=True)
    return ans

def engram(m):
    assert m.cpu_offload and m._codes_uva is not None and m._scales_uva is not None
    codes=m._codes_uva.tensor
    scales=m._scales_uva.tensor
    assert codes.device.type=='cpu' and codes.dtype==torch.int8
    i=m.vocab_start_idx
    ids=torch.full((4,m.n_hash_cols),i,device='npu',dtype=torch.int32)
    def read():
        out=torch.zeros((4,m.part_n_hash_cols,m.dim),device='npu',dtype=torch.bfloat16)
        m.lookup(ids,out)
        torch.npu.synchronize()
        return out.detach().cpu().clone()
    with torch.inference_mode():
        torch.npu.synchronize()
        old=codes[0].clone(),scales[0].clone()
        base=read()
        try:
            codes[0].fill_(3)
            scales[0].fill_(1)
            after=read()
        finally:
            torch.npu.synchronize()
            codes[0].copy_(old[0])
            scales[0].copy_(old[1])
        assert torch.equal(old[0],codes[0]) and torch.equal(old[1],scales[0])
        assert torch.equal(base,read())
        return dict(table=desc(codes),scale=desc(scales),range=[i,m.vocab_end_idx],restored=True,
                    changed=int((base!=after).sum()),sample=float(after[0,0,0]))

class ComponentProbe(Probe):
    def component_trial(self):
        res=dict(rank=self.rank,errors={},cache=[],layers=[],weights=[],embedding=[])
        try:
            assert tests() and self.model_runner.vllm_config.load_config.load_format=='dummy'
            family,g=inspect_shards(self.model_runner,int(self.rank))
            assert family=='v41' and len(g['tp'])==2
            from vllm_ascend.models.deepseek_v41.cache_config import uses_a5_packed_cache
            res['packed_cache']=uses_a5_packed_cache()
            for name,m in sorted(self.model_runner.model.named_modules(),key=lambda item:hasattr(item[1],'w13_weight')):
                try:
                    if hasattr(m,'w13_weight') and hasattr(m,'w2_weight'):
                        res['weights'].append([name,packed(m,g)])
                    if hasattr(m,'role') and hasattr(m.role,'compress_ratio'):
                        r=m.role
                        res['layers'].append([name,r.layer_idx,r.compress_ratio,r.kv_source_layer,r.index_source_layer])
                    if name.endswith('long_kv_cache'):
                        t=m.kv_cache
                        res['cache'].append([name,[desc(x) for x in t] if isinstance(t,(list,tuple)) else desc(t)])
                    if type(m).__name__=='AscendParallelEngramEmbedding':
                        res['embedding'].append([name,engram(m)])
                except Exception:res['errors'][name]=traceback.format_exc()[:750]
        except Exception:res['errors']['model']=traceback.format_exc()[-600:]
        return res
