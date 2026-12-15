"""Shape-only Worker discovery. No registration, tensor operations, hooks or generation."""
import hashlib
import inspect
import os
from pathlib import Path
from functools import lru_cache

def kind(v):
    if v is None:return None
    cls=type(v)
    return cls.__module__+'.'+cls.__qualname__

def lookup(obj,key,default=None):
    for name in key.split('.'):
        obj=getattr(obj,name,None)
        if obj is None:return default
    return obj

def effective(cfg,runner):
    fields={
        'eager':'model_config.enforce_eager','model_len':'model_config.max_model_len',
        'capacity':'scheduler_config.max_num_seqs','prefill_budget':'scheduler_config.max_num_batched_tokens',
        'async':'scheduler_config.async_scheduling','chunked':'scheduler_config.enable_chunked_prefill',
        'tp':'parallel_config.tensor_parallel_size','pp':'parallel_config.pipeline_parallel_size',
        'dp':'parallel_config.data_parallel_size','ep':'parallel_config.enable_expert_parallel',
        'prefix':'cache_config.enable_prefix_caching','block_size':'cache_config.block_size',
        'quantization':'model_config.quantization','dtype':'model_config.dtype',
        'executor':'parallel_config.distributed_executor_backend',
        'pcp':'parallel_config.prefill_context_parallel_size'}
    values={}
    for k,p in fields.items():
        v=lookup(cfg,p)
        values[k]=v if v is None or type(v) in (str,int,bool) else str(v) if k=='dtype' else kind(v)
    for k,p in [('lora','lora_config'),('speculative','speculative_config'),('kv_transfer','kv_transfer_config')]:
        values[k]=getattr(cfg,p) is not None if hasattr(cfg,p) else None
    values.update(runner=kind(runner),runner_v2=os.getenv('VLLM_USE_V2_MODEL_RUNNER'),
                  existing_preload=bool(os.getenv('LD_PRELOAD')))
    return values

@lru_cache(maxsize=384)
def file_hash(name):
    f=Path(name)
    if f.suffix!='.py' or not f.is_file() or f.stat().st_size>8*1024**2:return None
    return hashlib.sha256(f.read_bytes()).hexdigest()

def call_info(obj,name='forward'):
    fn=getattr(obj,name,None)
    if not callable(fn):return None
    item=dict(method=name,module=getattr(fn,'__module__',None),
              qualname=getattr(fn,'__qualname__',None),
              wrapped=hasattr(fn,'__wrapped__'),instance_override=name in getattr(obj,'__dict__',{}))
    try:
        path=inspect.getsourcefile(fn)
        if path:item['source_sha256']=file_hash(path)
    except (TypeError,OSError,ValueError):pass
    return item

def describe(key,obj):
    shape={}
    for name in ('weight','weight_scale'):
        t=getattr(obj,'_parameters',{}).get(name)
        if t is None:t=getattr(obj,'_buffers',{}).get(name)
        if t is not None:
            shape[name]=dict(shape=list(t.shape),dtype=str(t.dtype))
    attrs={}
    for name in ('fuse_indexer_projection','head_dim','num_heads','num_kv_heads',
                 'attn_output_gate','use_hc_sequence_parallel','compress_ratio','skip_topk'):
        v=getattr(obj,name,None)
        if type(v) in (bool,int):attrs[name]=v
    return dict(site=key,cls=kind(obj),binding=call_info(obj),tensors=shape,
                quant=kind(lookup(obj,'quant_method.quant_method')),attrs=attrs)

def match_inventory(model, catalog, tp=None, sampler=None):
    modules=dict(model.named_modules(remove_duplicate=False))
    candidates={}
    for key in modules:
        for n in (1,2,3,4):
            parts=key.rsplit('.',n)
            candidates.setdefault('.'.join(parts[-n:]),set()).add(key)
    details={}
    facts={}
    for row in catalog:
        target=row['expected_site']
        if target and target.startswith('@'):
            obj,method=(tp,'all_reduce') if target.startswith('@tp.') else (sampler,'random_sample')
            call=call_info(obj,method)
            if call:
                details[target]=dict(site=target,cls=kind(obj),binding=call)
                names=[target]
            else:names=[]
        else:
            found=set()
            for suffix in row['suffixes']:
                found.update(candidates.get(suffix,set()))
            if target and target in modules:found.add(target)
            names=sorted(found,key=lambda n:(n!=target,n))
            for k in names[:8]:
                if k not in details:details[k]=describe(k,modules[k])
        exact=bool(target and target in names and details[target].get('binding'))
        facts[str(row['row'])]=dict(version=row['version'],count=len(names),examples=names[:8],
            exact_binding=target if exact else None,call_observed=None,trial=None,recovery=None)
    return {'objects':details,'rows':facts}

def read_worker(worker,model):
    from .contract import catalog
    from vllm.distributed import parallel_state as groups
    runner=worker.model_runner
    cfg=runner.vllm_config
    tp=groups.get_tp_group()
    topology={'tp':list(tp.ranks)}
    for name in ('pp','dp','ep'):
        if name=='ep' and not cfg.parallel_config.enable_expert_parallel:
            topology[name]=None
            continue
        try:topology[name]=list(getattr(groups,'get_'+name+'_group')().ranks)
        except (AssertionError,AttributeError,RuntimeError):topology[name]=None
    detail=match_inventory(runner.model,catalog(model)['rows'],tp,getattr(runner,'sampler',None))
    capability=None
    if model=='q4':
        try:
            from vllm_ascend.models.qwen4_exp.capabilities import use_qsa_hotpath
            capability=bool(use_qsa_hotpath())
        except (ImportError,RuntimeError,AttributeError):pass
    return dict(rank=int(worker.rank),pid=os.getpid(),topology=topology,
                model=kind(runner.model),config=effective(cfg,runner),qsa_hotpath=capability,
                probe_sha256=file_hash(__file__),**detail)

class ReadOnly:
    """One control method for an isolated engine. No activation or injection methods."""
    def dcat_inventory_v1(self,model):
        return read_worker(self,model)
