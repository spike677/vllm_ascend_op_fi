"""Read only V2 batch rows; alter DQ output only when the QMM accepts the actual pair."""
import torch,torch_npu
from routing_probe import digest
from more_probe import same
from fault_injection.b3.readonly_v2_rows import request_rows
from fault_injection.b3.primitives import activation_quant

def schedule(rows,scheduled):
    if rows.get('status')!='OBSERVED' or rows.get('token_row_status')!='OBSERVED':return
    ids=rows['request_ids']
    if not 2<=len(ids)<=8 or len(set(ids))!=len(ids) or set(ids)!=set(scheduled):return
    start=0
    for key in ids:
        lo,hi=rows['token_row_ranges'][key]
        if lo!=start or hi-lo!=scheduled[key] or hi<=lo:return
        start=hi
    return dict(ids=ids,ranges=rows['token_row_ranges'],count=start)

def install(runner,proj,ev,pins,live):
    cache={}
    ev['frames']=[]
    def prepare(base,scheduler_output,*a,**kw):
        cache.clear()
        batch=base(scheduler_output,*a,**kw)
        rows=request_rows(runner,batch)
        frame=schedule(rows,scheduler_output.num_scheduled_tokens)
        ev['frames'].append(dict(scheduled=dict(scheduler_output.num_scheduled_tokens),joined=frame))
        if frame:cache['frame']=frame
        return batch
    def dynamic(base,x,*a,**kw):
        pair=base(x,*a,**kw)
        if 'frame' in cache and isinstance(x,torch.Tensor) and x.shape==(cache['frame']['count'],2048):
            cache.update(source=x,pair=pair)
        return pair
    def qmm(base,*a,**kw):
        w=a[1] if len(a)>1 else kw.get('x2')
        if not same(w,proj.weight) or not cache.get('frame') or 'pair' not in cache:return base(*a,**kw)
        q=a[0] if a else kw.get('x1')
        s=a[2] if len(a)>2 else kw.get('scale')
        ps=kw.get('pertoken_scale')
        if not (same(s,proj.weight_scale) and same(q,cache['pair'][0]) and same(ps,cache['pair'][1])):return base(*a,**kw)
        x,frame=cache['source'],cache['frame']
        if q.shape!=x.shape or ps.numel()!=frame['count']:return base(*a,**kw)
        detail=dict(frame=frame,source=digest(x),scale_before=digest(ps),q_before=digest(q))
        ev['calls']+=1
        args=list(a)
        if live:
            nq,ns=activation_quant(x,ps,'batch')
            assert torch.isfinite(ns).all().item() and (ns>0).all().item()
            assert (ns==ns.flatten()[0]).all().item()
            if args:args[0]=nq
            else:kw['x1']=nq
            kw['pertoken_scale']=ns
            detail['scale']=float(ns.flatten()[0])
            detail['per_request']=[dict(id=k,delta=int((q[i:j]!=nq[i:j]).sum().item()),
                max_abs=float(x[i:j].float().abs().amax().item()),shared_scale_changed=int((ps.reshape(-1)[i:j]!=ns.reshape(-1)[i:j]).sum().item()))
                for k,(i,j) in frame['ranges'].items()]
            delta=sum(t['delta']+t['shared_scale_changed'] for t in detail['per_request'])
            ev['writes']+=int(delta>0)
            ev['changed']+=delta
            q,ps=nq,ns
        detail.update(scale_used=digest(ps),q_used=digest(q))
        result=base(*args,**kw)
        assert result.shape==(frame['count'],4608)
        detail['output']=[digest(result[i:j]) for i,j in frame['ranges'].values()]
        ev['steps'].append(detail)
        ev['reads']+=1
        cache.clear()
        return result
    pins.bind(runner,'prepare_inputs',prepare)
    pins.bind(torch_npu,'npu_dynamic_quant',dynamic)
    pins.bind(torch_npu,'npu_quant_matmul',qmm)
