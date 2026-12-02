"""Isolated acceptance RPC for scalar-only effect collection; no authority grant."""
def control(worker,action,options):
    if action=='effect_raw_service_release':
        from tools.effect_service_cache import release
        return release(worker)
    if action=='effect_raw_service_save':
        from tools.effect_service_cache import save
        observer=getattr(worker,'_effect_raw',None)
        if observer is None:raise ValueError('SERVICE_CACHE_OBSERVER_REQUIRED')
        result=save(worker,options['cache_key'],observer)
        del worker._effect_raw
        return result
    if action=='effect_raw_install':
        from tools.effect_raw_observer import ModelEffectObserver
        from vllm.model_executor.layers.logits_processor import LogitsProcessor
        if hasattr(worker,'_effect_raw'):raise ValueError('EFFECT_OBSERVER_ALREADY_INSTALLED')
        runner=worker.model_runner;model=runner.model
        processors=[(n,m) for n,m in model.named_modules() if isinstance(m,LogitsProcessor)]
        if len(processors)!=1:raise ValueError('EFFECT_LOGITS_PROCESSOR_UNPROVEN')
        sampler=getattr(runner,'sampler',None)
        if sampler is None or not callable(getattr(sampler,'register_forward_hook',None)):
            raise ValueError('EFFECT_REAL_SAMPLER_UNPROVEN')
        from tools.effect_raw_hits import ProductHitReader
        hits=ProductHitReader(worker,options['mechanism']) if options.get('mechanism') else None
        if options.get('mechanism') in ('external.row21_param_perturb','external.row2_faulty_requant','external.row2_param_perturb'):
            from tools.effect_persistent_hits import PersistentScaleHitReader
            hits=PersistentScaleHitReader(worker,options['mechanism'])
        if options.get('mechanism')=='external.row12_lm_head_weight':
            from tools.effect_vocab_guard import LMHeadHitReader
            hits=LMHeadHitReader(worker,options['mechanism'])
        if options.get('mechanism','').startswith(('external.row14_','external.row40_')):
            from tools.effect_kv import KVHitReader
            hits=KVHitReader(worker,options['mechanism'])
        observer=ModelEffectObserver(runner,owner=options['owner'],rank=worker.rank,hit_reader=hits,
            request_hidden=options.get('request_hidden',False) or options.get('mechanism')=='quant.batch_shared_scale')
        if options.get('baseline_cache_key'):
            from tools.effect_service_cache import restore
            restore(worker,options['baseline_cache_key'],observer)
        observer.install(model,processors[0][1],sampler);worker._effect_raw=observer
        return dict(rank=worker.rank,owner=options['owner'],logits_site=processors[0][0],
                    sampler_type=type(sampler).__module__+'.'+type(sampler).__qualname__)
    observer=getattr(worker,'_effect_raw',None)
    if action=='effect_raw_close_if_present':
        if options:raise ValueError('EFFECT_OPTIONAL_CLOSE_NO_OPTIONS')
        if observer is None:return dict(rank=worker.rank,status='EFFECT_OBSERVER_ABSENT_NO_ACTION')
        try:
            result=observer.close()
            return dict(rank=worker.rank,status='EFFECT_OBSERVER_CLOSED',observation=result)
        finally:del worker._effect_raw
    if observer is None:raise ValueError('EFFECT_OBSERVER_NOT_INSTALLED')
    if action=='effect_raw_begin':
        observer.begin(options['phase'],teacher_forcing=options.get('teacher_forcing',False))
        return dict(rank=worker.rank,owner=observer.owner,phase=options['phase'])
    if action=='effect_raw_end':return dict(rank=worker.rank,owner=observer.owner,phase=observer.end())
    if action=='effect_raw_close':
        try:return observer.close()
        finally:del worker._effect_raw
    raise ValueError('EFFECT_OBSERVER_ACTION_UNKNOWN')
