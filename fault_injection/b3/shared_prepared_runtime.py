"""Source-reviewed shared-preparation adapter; no framework globals replaced."""
import hashlib
import inspect
from pathlib import Path
import torch
from torch.utils._python_dispatch import _disable_current_modes
from .shared_prepared import SharedPreparedLedger

PARENT='vllm_ascend.models.qwen4_exp.qsa.AscendQwen4ExpQSAAttention'
SOURCE_SHA='41dcfe193e562b4b2f93b2f93ea14e6d396322a93ee71281c7b0f583d9f4179f'
HELPER_SHA='e80d2bc244c301249a833d18444afa7ac215dbef72340b8a5378a49137eb4622'
HANDLERS=frozenset(('saturation','requant','floor','batch','scale_over','scale_transfer'))

def groups(model,registry):
    modules=dict(model.named_modules());names={id(m):n for n,m in modules.items()};result=[]
    for parent_path,parent in modules.items():
        cls=type(parent)
        if cls.__module__+'.'+cls.__qualname__!=PARENT:continue
        if registry is None:raise ValueError('SHARED_PREPARED_SOURCE_PROFILE_REQUIRED')
        registry.source(cls,expected=SOURCE_SHA)
        if getattr(parent,'fuse_indexer_projection',None) is not False:continue
        namespace=inspect.getmodule(cls)
        prepare=getattr(namespace,'prepare_qsa_dynamic_quant',None)
        prefix=getattr(namespace,'qsa_dynamic_quant_prefix',None)
        for function,name in ((prepare,'prepare_qsa_dynamic_quant'),(prefix,'qsa_dynamic_quant_prefix')):
            if (not inspect.isfunction(function) or function.__name__!=name
                    or function.__module__!='vllm_ascend.models.qwen4_exp.qsa_projection_quant'
                    or hashlib.sha256(Path(inspect.getsourcefile(function)).read_bytes()).hexdigest()!=HELPER_SHA):
                raise ValueError('SHARED_PREPARED_HELPER_SOURCE_CHANGED')
        main=getattr(parent,'qkv_proj',None);indexer=getattr(parent,'indexer',None)
        side=getattr(indexer,'index_qk_proj',None)
        if main is None or side is None or id(main) not in names or id(side) not in names or main is side:
            raise ValueError('SHARED_PREPARED_COMPONENT_RELATION')
        methods=[getattr(getattr(m,'quant_method',None),'quant_method',None) for m in (main,side)]
        # MXFP8 and widened fused projections require their own representation adapter.
        if any(type(m).__name__!='AscendW8A8DynamicLinearMethod' or getattr(m,'act_quant_type',None)!=torch.int8 for m in methods):continue
        if methods[0] is methods[1]:raise ValueError('SHARED_PREPARED_SHARED_SCHEME')
        result.append(dict(parent=parent_path,producer=names[id(main)],consumers={names[id(main)]:'full',names[id(side)]:'prefix'}))
    return result

def validate_targets(definition,pairs,plans):
    """A shared input requires a complete, supported cohort per recipe.

    Discovery rejects just that recipe before any dispatcher is installed.
    A union of different recipes must never be used to fill missing readers.
    """
    if definition['kind'] not in ('quant','input','native_input'):return
    names={site for site,_ in pairs}
    for plan in plans:
        selected=names & set(plan['consumers'])
        if not selected:continue
        if definition['kind']!='quant' or definition['handler'] not in HANDLERS:
            raise ValueError('SHARED_PREPARED_HANDLER_NOT_ADAPTED:'+str(definition.get('name')))
        if selected!=set(plan['consumers']):
            raise ValueError('SHARED_PREPARED_TARGET_COHORT_INCOMPLETE:'+str(definition.get('name')))


def preflight(r,definition,pairs):
    registry=getattr(r,'component_registry',None)
    if registry is not None:
        validate_targets(definition,pairs,groups(r.model,registry))


def install(r,sites):
    registry=getattr(r,'component_registry',None)
    plans=groups(r.model,registry) if registry is not None else []
    r.shared_prepared_sites={}
    r.shared_prepared_ledger=SharedPreparedLedger()
    for plan in plans:
        selected=set(plan['consumers'])&set(sites)
        if selected and selected!=set(plan['consumers']):raise ValueError('SHARED_PREPARED_TARGET_COHORT_INCOMPLETE')
        for site in selected:r.shared_prepared_sites[site]=plan

def context(r):return dict(owner=r.owner,generation=r.generation,frame=r.sequence,request_ids=tuple(r.request_ids))

def produce(r,site,value,source,declared):
    plan=getattr(r,'shared_prepared_sites',{}).get(site)
    if plan is None or plan['producer']!=site:return None
    from .daily_policy import enabled
    if not enabled(r):raise ValueError('SHARED_PREPARED_DAILY_ONLY')
    if r.recipe['handler'] not in HANDLERS:raise ValueError('SHARED_PREPARED_HANDLER_NOT_ADAPTED')
    if not set(plan['consumers'])<=set(r.indices):raise ValueError('SHARED_PREPARED_ACTIVE_COHORT_INCOMPLETE')
    from .primitives import activation_quant
    from .effect_changes import observe
    from .execution_policy import event
    handler=r.recipe['handler']
    if handler=='batch' and len(r.request_ids)<2:
        r.skipped_batch_frames=getattr(r,'skipped_batch_frames',0)+1
        return value
    def transform(x,q,s):
        if handler in ('saturation','requant','floor','batch'):new_q,new_s=activation_quant(x,s,handler)
        elif handler=='scale_over':new_q,new_s=q,s*64
        else:new_q,new_s=q,s/256
        for consumer in plan['consumers']:
            observe(r,consumer,q,new_q,'quantized');observe(r,consumer,s,new_s,'scale')
        return new_q,new_s
    result=r.shared_prepared_ledger.produce(value,source,declared_type=declared,
        producer=site,consumers=plan['consumers'],transform=transform,**context(r))
    event(r,'shared_prepared_produced',producer=site,consumers=list(plan['consumers']),
          producer_sequence=r.shared_prepared_ledger.sequence,rows=source.shape[0])
    return result

def apply(r,site,declared,original,layer,value,args,kwargs):
    from .quant import DailyQuantMode
    from .execution_policy import event
    from .prepared_runtime import refused
    if r.recipe['handler']=='batch' and len(r.request_ids)<2:return original(layer,value,*args,**kwargs)
    key=None
    with _disable_current_modes():
        try:key,source,q,s=r.shared_prepared_ledger.begin(value,declared_type=declared,consumer=site,**context(r))
        except ValueError as error:
            refused(r,site,error);source=None
    if source is None:return original(layer,value,*args,**kwargs)
    mode=DailyQuantMode(r,site,source,prepared_pair=(q,s),pair_already_transformed=True)
    try:
        with mode:result=original(layer,value,*args,**kwargs)
        with _disable_current_modes():
            try:
                proof=r.shared_prepared_ledger.complete(key,site,numeric_calls=mode.calls)
                event(r,'shared_prepared_consumed',consumer=site,rows=q.shape[0],**proof)
            except ValueError as error:refused(r,site,error)
        return result
    finally:
        if key is not None:r.shared_prepared_ledger.abort(key,site)
