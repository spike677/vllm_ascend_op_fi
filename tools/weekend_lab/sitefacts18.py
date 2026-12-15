"""Read-only deployment and row facts. Imported by the field workers, never opens a provider."""
import hashlib
import importlib.metadata as md
import inspect
import json
import os
from pathlib import Path
import sys

def sha(b):
    return hashlib.sha256(b).hexdigest()

def records(root):
    root=Path(root)
    files={}
    for p in sorted(set([root/'config.json',root/'quant_model_description.json',root/'quantize_config.json',
                         *root.glob('*.safetensors.index.json'), *root.glob('*.bin.index.json')])):
        if not p.is_file():continue
        before=p.stat()
        raw=p.read_bytes()
        after=p.stat()
        if (before.st_ino,before.st_size,before.st_mtime_ns)!=(after.st_ino,after.st_size,after.st_mtime_ns):
            raise ValueError('METADATA_CHANGED:'+p.name)
        if not isinstance(json.loads(raw),dict):raise ValueError('INVALID_METADATA:'+p.name)
        files[p.name]=dict(bytes=len(raw),sha256=sha(raw))
    if 'config.json' not in files:raise ValueError('MISSING_MODEL_CONFIG')
    return files

def info(fn):
    if fn is None:return None
    f=getattr(fn,'__func__',fn)
    code=getattr(f,'__code__',None)
    try:signature=str(inspect.signature(f,follow_wrapped=False))
    except (ValueError,TypeError):signature=None
    return dict(module=getattr(f,'__module__','') or '',name=getattr(f,'__qualname__',type(f).__name__),
                wrapped=hasattr(f,'__wrapped__'),signature=signature,
                code_file=getattr(code,'co_filename',''),line=getattr(code,'co_firstlineno',None),
                bytecode=sha(code.co_code) if code else None)

def cls(x):
    return type(x).__module__+'.'+type(x).__qualname__

def runtime(runner,rank):
    import torch
    from vllm.distributed.parallel_state import get_tp_group,get_dp_group,get_ep_group
    cfg=runner.vllm_config
    pc=cfg.parallel_config
    tp=get_tp_group()
    ep=get_ep_group() if pc.enable_expert_parallel else None
    dp=get_dp_group()
    card=int(torch.npu.current_device())
    model=runner.model
    inner=getattr(model,'language_model',model)
    head=inner.lm_head if hasattr(inner,'lm_head') else model.lm_head
    idx=head.shard_indices
    ranges=sorted({(int(v.physical_expert_start),int(v.physical_expert_end)) for v in model.modules()
        if hasattr(v,'physical_expert_start') and getattr(v,'physical_expert_start',None) is not None and
        getattr(v,'physical_expert_end',None) is not None})
    cfgtext=cfg.model_config.hf_text_config
    arch={k:getattr(cfgtext,k,None) for k in ('model_type','num_hidden_layers','hidden_size','vocab_size',
        'num_key_value_heads','n_routed_experts','num_experts','kv_source_layer_ids','index_source_layer_ids','compress_ratios')}
    versions={}
    for k in ('vllm','vllm-ascend','torch','torch-npu'):
        try:versions[k]=md.version(k)
        except md.PackageNotFoundError:versions[k]=None
    cann=Path(os.environ.get('ASCEND_HOME_PATH','/usr/local/Ascend/ascend-toolkit/latest')).resolve()
    versions['cann']=str(cann)
    for p in [cann/'version.cfg',cann/'aarch64-linux/ascend_toolkit_install.info',*sorted(Path('/usr/local/Ascend').glob('cann-*/version.cfg'))]:
        if p.is_file():
            lines=[l.strip() for l in p.read_text(errors='replace').splitlines() if l.lower().startswith(('version=', 'version ='))]
            if lines:
                versions['cann']=lines[0].split('=',1)[1].strip()
                break
    try:meta=records(cfg.model_config.model)
    except (FileNotFoundError,ValueError):
        if getattr(cfg.load_config,'load_format',None)!='dummy':raise
        meta={}
    return dict(rank=rank,pid=os.getpid(),device=card,hardware=torch.npu.get_device_name(card),
       visible=os.getenv('ASCEND_RT_VISIBLE_DEVICES'),tp=list(tp.ranks),ep=list(ep.ranks) if ep else [rank],dp=list(dp.ranks),
       tp_rank=int(tp.rank_in_group),ep_active=bool(ep),vocab=[int(idx.org_vocab_start_index),int(idx.org_vocab_end_index)],
       experts=[list(pair) for pair in ranges],kv_heads=cfg.model_config.get_num_kv_heads(pc),config=arch,
       software=versions,metadata=meta,model_class=cls(model),runner_class=cls(runner),
       image=os.getenv('IMAGE_ID'),image_name=os.getenv('IMAGE_REF'))

def files_match(ref,actual):
    return [n for n,h in ref.items() if actual.get(n)!=h]

from routes18 import policy as decide

def source_files(spec):
    found={}
    for path in spec['files']:
        package,rel=path.split('/',1)
        module=sys.modules.get(package)
        if not getattr(module,'__file__',None):continue
        f=Path(module.__file__).parent/rel
        if f.is_file():found[path]=sha(f.read_bytes())
    return found

def observe(runner,row,spec,target=None):
    import torch,torch_npu,vllm,vllm_ascend
    from vllm.distributed.parallel_state import get_tp_group
    site=target or spec['site']
    missing=[]
    flags=[]
    obj=None
    model=runner.model
    actual=site
    if site=='@tp.all_reduce/HcclAllReduce':site='@tp.all_reduce'
    if site.startswith('@'):
        if site=='@tp.all_reduce':obj=get_tp_group()
        elif site=='@random_sample':
            from vllm_ascend.sample import sampler
            obj=sampler
    else:
        for suffix in ('','.weight_scale','.weight','.swa_cache_layer'):
            if suffix and not site.endswith(suffix):continue
            try:obj=model.get_submodule(site.removesuffix(suffix) if suffix else site)
            except (AttributeError,KeyError):continue
            break
    if obj is None:missing.append(site)
    key='all_reduce' if site=='@tp.all_reduce' else 'random_sample' if site=='@random_sample' else 'forward'
    fn=getattr(obj,key,None)
    if not callable(fn):missing.append(site+'.'+key)
    fninfo=info(fn)
    if obj is not None:
        if key in vars(obj) and not inspect.ismodule(obj):flags.append('instance:'+key)
        if callable(fn) and (fninfo['wrapped'] or (not inspect.ismodule(obj) and getattr(fn,'__self__',None) is not obj)):
            flags.append('wrapped:'+key)
        if fninfo and not fninfo['module'].startswith(('vllm','torch')):flags.append('external:'+key)
    weight=getattr(obj,'weight',None)
    layout={}
    if isinstance(weight,torch.Tensor):
        layout=dict(shape=list(weight.shape),dtype=str(weight.dtype),format=int(torch_npu.get_npu_format(weight)))
    operators={}
    for op in spec.get('ops',[]):
        f=getattr(torch_npu,op,None)
        if not callable(f):missing.append('torch_npu.'+op)
        else:
            operators[op]=info(f)
            if operators[op]['wrapped'] or not operators[op]['module'].startswith('torch'):flags.append('operator:'+op)
    if row in (6,8,14,15,22,26,28,33,40,41):
        connector=getattr(runner.vllm_config,'kv_transfer_config',None)
        if connector:flags.append('kv_connector:'+str(getattr(connector,'kv_connector',None)))
    for name,x in [('model',model),('runner',runner),('binding',obj)]:
        if x is not None and any(k in vars(x) for k in ('_inner','__wrapped__','runnable')):flags.append('wrapper:'+name)
    found=source_files(spec)
    seen=dict(site=actual,cls=cls(obj) if obj is not None else None,layout=layout,function=fninfo,
              files=found,operators=operators,overrides=flags,missing=missing)
    from routes18 import PERSIST, KV, QUANT
    cfg=runner.vllm_config
    tp=get_tp_group()
    pc=cfg.parallel_config
    failures=[]
    if not cfg.model_config.enforce_eager:failures.append('DEPLOYMENT_DISABLED:EAGER_HOOK_REQUIRED')
    if row in KV:
        seen['cache_private']=not cfg.cache_config.enable_prefix_caching and not getattr(cfg,'kv_transfer_config',None)
    if row in PERSIST:
        seen['snapshot']=bool(layout) and weight.numel()*weight.element_size()>0
        if row==12 and not getattr(obj,'shard_indices',None):failures.append('NO_VOCAB_SHARD')
    if row==38:
        seen['collective_safe']=int(tp.world_size)==len(tp.ranks)>1 and len(set(tp.ranks))==len(tp.ranks)
        if actual.endswith('/HcclAllReduce'):
            try:
                import qhccl17
                qhccl17.load()
            except Exception as exc:
                failures.append('ABI:'+repr(exc))
    if row in QUANT and spec['implementation']['model']=='q4' and obj is not None:
        from routes18 import weights
        try:weights(obj,model,cfg.model_config.hf_text_config,len(tp.ranks))
        except Exception as exc:failures.append('QKV:'+repr(exc))
    if row==6 and cfg.model_config.max_model_len<4102:failures.append('DEPLOYMENT_DISABLED:CONTEXT_TOO_SHORT')
    if row==10 and spec['implementation']['model']=='q4' and cfg.scheduler_config.max_num_seqs<8:failures.append('NEEDS_BATCH_8')
    if row in (13,23,3,7) and pc.enable_expert_parallel:flags.append('expert_parallel')
    seen['blocked']=failures
    if len(tp.ranks)!=2:seen['adaptations']=['local_shards']
    seen.update(decide(spec,seen),version=spec['version'])
    return seen
