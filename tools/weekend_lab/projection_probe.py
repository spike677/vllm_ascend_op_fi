"""Dedicated TP2 dummy only. Last shared-expert down projection, prefill B1."""
import hashlib,os,traceback
from pathlib import Path
import torch,torch_npu
from vllm.distributed.parallel_state import get_tp_group,get_ep_group
from address_ranges import overlap

def same(x,y):
    return (isinstance(x,torch.Tensor) and x.device==y.device and x.dtype==y.dtype and x.shape==y.shape
            and x.stride()==y.stride() and x.data_ptr()==y.data_ptr() and overlap(x,y) is True)


class Projection:
    def projection23(self,action,owner,plan):
        r=dict(rank=int(self.rank),pid=os.getpid())
        try:
            assert __debug__ and os.environ.get('DCAT_POSITION_ADMIN')=='projection23'
            assert hashlib.sha256(Path('/evidence/projection_probe.py').read_bytes()).hexdigest()==plan
            runner=self.model_runner
            cfg=runner.vllm_config
            assert str(cfg.load_config.load_format)=='dummy' and cfg.scheduler_config.max_num_seqs==1
            assert cfg.model_config.enforce_eager and not cfg.cache_config.enable_prefix_caching
            r.update(tp=list(get_tp_group().ranks),ep=list(get_ep_group().ranks))
            assert r['tp']==r['ep']==[0,1]
            if action in ('observe','inject'):
                assert not hasattr(self,'_projection23')
                layers=[(name,m) for name,m in runner.model.named_modules()
                         if name.endswith('.mlp.shared_experts.down_proj') and '.layers.' in name]
                site,m=max(layers,key=lambda item:int(item[0].split('.layers.')[1].split('.')[0]))
                idx=int(site.split('.layers.')[1].split('.')[0])
                assert idx==cfg.model_config.hf_text_config.num_hidden_layers-1
                parent=runner.model.get_submodule(site.rsplit('.shared_experts.',1)[0])
                ns=parent.forward.__func__.__globals__
                orig=ns['muls_add_triton']
                qmm=torch_npu.npu_quant_matmul
                weight=m.weight
                scale=m.weight_scale
                assert weight.dtype==torch.int8 and weight.ndim==2 and scale.numel()==weight.shape[-1]
                assert orig.__module__.endswith('.mul_add')
                ev=dict(site=site,name='b3.row23.nonfinite_projection',weight=list(weight.shape),
                        scale=list(scale.shape),writes=0,reads=0,failed=0,owner=owner,action=action,
                        calls=0,matched=0,consumers=[],shapes=[],opened=True)
                saved={}
                def product(*args,**kw):
                    z=qmm(*args,**kw)
                    if len(args)<2 or not same(args[1],weight):return z
                    ev['calls']+=1
                    ev['shapes'].append(list(z.shape))
                    operand=args[2] if len(args)>2 else kw.get('scale')
                    if (not same(operand,scale) or z.shape!=(64,weight.shape[-1]) or
                            z.dtype!=torch.bfloat16 or ev['calls']!=1):
                        ev['failed']+=1
                        return z
                    saved['original']=z
                    if action=='inject':
                        z=z.clone()
                        z[63,0]=float('inf')
                        ev['writes']+=1
                    saved['output']=z
                    return z
                def join(x,y,*a,**kw):
                    result=orig(x,y,*a,**kw)
                    if 'output' in saved and same(y,saved['output']):
                        ev['matched']+=1
                        saved['result']=result
                        ev['consumers'].append(orig.__module__+'.'+orig.__name__)
                        if action=='inject':ev['reads']+=1
                    return result
                from torch.utils._python_dispatch import TorchDispatchMode
                class Read(TorchDispatchMode):
                    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
                        result=func(*args,**(kwargs or {}))
                        if 'output' not in saved or 'result' in saved:return result
                        values=[t for a in args for t in (a if isinstance(a,(tuple,list)) else [a])]
                        if any(same(v,saved['output']) for v in values):
                            op=func._schema.name
                            ev.setdefault('observed',[]).append(op)
                            if op in ('aten::add','aten::_foreach_add','aten::add_'):
                                target=result[0] if isinstance(result,(tuple,list)) else result
                                if target.shape==saved['output'].shape:
                                    ev['matched']+=1
                                    saved['result']=target
                                    ev['consumers'].append(op)
                                    if action=='inject':ev['reads']+=1
                        return result
                bound=parent.forward
                assert 'forward' not in vars(parent) and bound.__self__ is parent
                def wrap(*args,**kwargs):
                    with Read():return bound(*args,**kwargs)
                self._projection23=(owner,ns,orig,qmm,join,product,saved,ev,parent,bound,wrap)
                parent.forward=wrap
                ns['muls_add_triton']=join
                torch_npu.npu_quant_matmul=product
                r.update(ev)
            elif action=='close':
                key,ns,orig,qmm,join,product,saved,ev,parent,bound,wrap=self._projection23
                assert key==owner
                torch.npu.synchronize()
                assert ns['muls_add_triton'] is join and torch_npu.npu_quant_matmul is product
                assert parent.forward is wrap
                del parent.forward
                assert parent.forward.__func__ is bound.__func__ and parent.forward.__self__ is parent
                ns['muls_add_triton']=orig
                torch_npu.npu_quant_matmul=qmm
                del self._projection23
                r.update(ev,restored=ns['muls_add_triton'] is orig and torch_npu.npu_quant_matmul is qmm)
                if 'output' in saved:
                    x,y=saved['original'],saved['output']
                    r.update(changed=int((x.view(torch.int16)!=y.view(torch.int16)).sum().item()),
                       original_finite=bool(torch.isfinite(x[63,0]).item()),written_inf=bool(torch.isposinf(y[63,0]).item()))
                if 'result' in saved:
                    r['consumer_inf']=bool(torch.isposinf(saved['result'][63,0]).item())
                    r['consumer_finite']=bool(torch.isfinite(saved['result'][63,0]).item())
            else:
                assert action=='audit'
                r['idle']=not hasattr(self,'_projection23')
        except Exception as exc:
            r['error']=traceback.format_exc()
            frame=traceback.extract_tb(exc.__traceback__)[-1]
            r['first_operation']=[frame.filename,frame.lineno,frame.name,frame.line]
        return r
