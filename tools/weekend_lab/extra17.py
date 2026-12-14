"""Dedicated V4.1 test extension. No instance defaults are exported to other architectures."""
import torch,torch_npu
from routing_probe import Pins,install as router
from ds_cache17 import install as cache_trial
from rules17 import require

def discover_extra(runner,case):
    i=case['row']
    model=runner.model
    modules=dict(model.named_modules())
    if i==13:
        names=[k for k,m in modules.items() if k.endswith('.mlp') and '.layers.' in k
               and getattr(m,'hash',None) is False and m.gate.tid2eid is None and m.shared_experts is not None]
        require(bool(names),'NO_NONHASH_ROUTER')
        name=max(names,key=lambda k:int(k.split('.layers.')[1].split('.')[0]))
        module=modules[name]
        target=name+'.gate'
        require(hasattr(module.experts.routed_experts,'_select_experts'),'NO_REAL_SELECTOR')
    elif i in (20,37):
        matches=[(n,m) for n,m in modules.items() if n.endswith('.layers.1.self_attn.indexer.wq_b')]
        require(len(matches)==1,'INDEXER_COUNT')
        target,module=matches[0]
        require(module.weight.dtype==torch.int8 and torch_npu.get_npu_format(module.weight)==29 and
                list(module.weight.shape)==[1280,4096],'INDEXER_LAYOUT')
    else:
        require(i in (14,40,41),'ROW')
        matches=[(n,m) for n,m in modules.items() if n.endswith('.layers.0.self_attn')]
        require(len(matches)==1,'ATTENTION_COUNT')
        name,module=matches[0]
        plane=module.dsa_attn.swa_cache_layer.kv_cache[0]
        require(plane.dtype==torch.bfloat16 and tuple(plane.shape[1:])==(128,1,512),'SWA_LAYOUT')
        target=name+'.swa_cache_layer'
    return dict(site=target,cls=type(module).__name__,component=case['variant'],row=i)

def extra(trial,op):
    if op=='audit':return dict(idle=not hasattr(trial,'pins'))
    if op=='inject':
        model=trial.adapter.model_runner.model
        cfg=trial.adapter.model_runner.vllm_config.model_config.hf_text_config
        trial.events=dict(owner=trial.session,mode=trial.i,calls=0,reads=0,changed=0,writes=0,consumers=[])
        trial.pins=Pins()
        fn=router if trial.i==13 else cache_trial
        fn(trial.events,trial.pins,model,cfg,trial.i,True)
        require(trial.events['site']==trial.site,'TARGET_CHANGE')
        return {}
    require(op=='close','OP')
    torch.npu.synchronize()
    trial.pins.remove()
    del trial.pins
    return dict(trial.events,restored=True,bytes_check=[])
