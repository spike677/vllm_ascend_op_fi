"""V4.1 paired trials. Resolve a unique model object and bind the audited implementation."""
from rules17 import require

def paired_target(runner,case):
    i=case['row']
    cfg=runner.vllm_config.model_config.hf_text_config
    require(i in (6,15,22,26,28) and cfg.compress_ratios[0]==0,'SWA_ONLY')
    names=[(n,m) for n,m in runner.model.named_modules() if n.endswith('.layers.0')]
    require(len(names)==1,'UNIQUE_LAYER')
    name,layer=names[0]
    plane=layer.self_attn.dsa_attn.swa_cache_layer.kv_cache[0]
    require(str(plane.dtype)=='torch.bfloat16' and tuple(plane.shape[1:])==(128,1,512),'PAGE_LAYOUT')
    if i==26:
        require(callable(layer.hc_pre) and callable(layer.hc_post) and layer.self_attn.v41_layer_name,'DESTINATION')
        site=name
    else:
        site=name+'.self_attn'+('' if i==28 else '.kv_norm')
        require(runner.model.get_submodule(site) is not None,'MISSING_SELECTED_MODULE')
    return dict(site=site,cls=type(layer).__name__,component=case['variant'],row=i)

def paired(trial,op):
    import torch
    from routing_probe import Pins
    if op=='audit':return dict(idle=not hasattr(trial,'pins'))
    if op=='inject':
        if trial.i==28:from ds_mass17 import install
        elif trial.i==26:from ds_dest17 import install
        elif trial.i==22:from ds_row17 import install
        elif trial.i in (6,15):from ds_rope17 import install
        else:raise RuntimeError('ROW')
        runner=trial.adapter.model_runner
        ev=trial.events=dict(owner=trial.session,mode=trial.i,calls=0,reads=0,changed=0,writes=0,consumers=[])
        trial.pins=Pins()
        install(ev,trial.pins,runner.model,runner.vllm_config.model_config.hf_text_config,trial.i,trial.live)
        require(ev['site']==trial.site,'SITE_DRIFT')
        return {}
    require(op=='close','ORDER')
    torch.npu.synchronize()
    trial.pins.remove()
    del trial.pins
    return dict(trial.events,restored=True,bytes_check=[])
