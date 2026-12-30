"""Reference reload in a drained, dedicated Qwen4 TP2 instance.

The only mutating operation is vLLM's own zero-argument reload_weights RPC.
This module captures the same declared slots before and after that call.
It does not grant permission to run a fault or accept a path from a client.
"""
import hashlib
import inspect
from pathlib import Path
from time import monotonic

from .environment import fingerprint
from .service_projection_binding import bind
from .service_visual_cache import local_only, worker as encoder
from .service_admission import deployment, require


def symbol(fn):
    function = inspect.unwrap(getattr(fn, '__func__', fn))
    return dict(module=function.__module__, name=function.__qualname__,
                sha256=hashlib.sha256(Path(inspect.getfile(function)).read_bytes()).hexdigest())


def source(worker):
    from vllm.model_executor.model_loader import get_model_loader_cls
    from vllm.model_executor.model_loader.base_loader import BaseModelLoader, get_bound_model_loader
    from vllm.model_executor.model_loader.reload.direct import reloads_directly
    runner = worker.model_runner
    cfg = runner.vllm_config
    model = runner.get_model()
    require(model is runner.model and str(cfg.model_config.model)=='/model'
            and not getattr(cfg.model_config,'model_weights',None)
            and cfg.load_config.load_format!='dummy' and cfg.kv_transfer_config is None
            and cfg.speculative_config is None and cfg.lora_config is None,'RELOAD_SOURCE')
    local_only(cfg)
    loader = get_model_loader_cls(cfg.load_config)
    bound = get_bound_model_loader(model)
    override = loader.reload_model is not BaseModelLoader.reload_model
    return dict(loader=loader.__module__+'.'+loader.__qualname__,override=override,
                bound=type(bound) is loader,reuse_bound=override and type(bound) is loader,
                direct=bool(reloads_directly(model)),load_format=str(cfg.load_config.load_format),
                worker=symbol(worker.reload_weights),runner=symbol(runner.reload_weights),
                loader_method=symbol(loader.reload_model),model=symbol(model.load_weights))


def bytes_of(tensor, *, expert_weight=False):
    """Use the existing allocation witness. No raw payload leaves this process."""
    import torch
    if tensor.device.type=='cpu':
        data=tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy()
        return dict(nbytes=data.nbytes, sha256=hashlib.sha256(data).hexdigest(), format='cpu')
    from demoncat.runtime.vllm_ascend.worker_extension.qwen38.physical_storage_witness import PhysicalStorageReader
    import torch_npu
    packed=expert_weight and tensor.dtype==torch.int32 and int(torch_npu.get_npu_format(tensor))==29
    record = PhysicalStorageReader(tensor,maximum_bytes=tensor.untyped_storage().nbytes(),packed_nz_int32=packed)
    return dict(nbytes=record.size,sha256=record.digest(),format=record.format,
                backing_bytes=record.storage.nbytes(),storage_units=int(torch_npu.get_storage_size(tensor)),
                element_bytes=tensor.element_size(),packed_nz_int32=packed)


def _expert_reference(item, prefix):
    """Validate the actual W8 fields. Describe aliases without reading the same allocation twice."""
    from .service_expert_w8 import describe
    from .service_expert_domain import owner_domains, storage_proof, verify_sizes
    from .service_expert_storage import MARKERS
    pair=describe(item)
    gate,down=pair
    form='mega_views' if gate.aliases else 'stacked' if gate.base else 'listed'
    n,h,m=gate.slots,down.channels,gate.channels//2
    groups=owner_domains(form,n,h,m,pair)
    fields={k:v for k,v,_ in item.pointers}
    layout=dict(storage_form=form,slots=n,hidden=h,intermediate=m,
                operands=storage_proof(groups,fields))
    verify_sizes(layout)
    views={}
    for g in pair:
        if not g.aliases:
            continue
        for names,parent in zip(g.aliases,(g.weight[0],g.fused[0]),strict=True):
            for slot,label in enumerate(names):
                value=fields[label]
                views[label]=dict(view=prefix+parent,slot=slot,offset=value.storage_offset(),
                                  shape=list(value.shape),stride=list(value.stride()),dtype=str(value.dtype))
    for marker in MARKERS:
        key=marker+'.0'
        if key in fields:
            require(fields[key].numel()==0,'RELOAD_W8_BIAS')
            views[key]=dict(empty_bias=True)
    return layout,views


def snapshot(cache, runner, identity, generation):
    selected = cache.view(runner,identity,generation)
    entries, seen, missing, layouts = {}, {}, {}, {}
    for (role,layer),item in sorted(cache.pins.items()):
        prefix=f'{layer}.{role}.'
        views={}
        if role=='experts' and getattr(cache,'expert_formats',None)=={'W8A8_DYNAMIC'}:
            layouts[prefix[:-1]],views=_expert_reference(item,prefix)
        for label,value,layout in item.pointers:
            name=prefix+label
            require(name not in entries,'RELOAD_DUPLICATE')
            if label in views:
                entries[name]=views[label]
                continue
            device, base, size, offset, shape, stride, dtype, _ = layout
            physical=(device,base,size,offset,shape,stride,dtype)
            if physical in seen:
                entries[name]=dict(alias=seen[physical])
                continue
            try:
                detail=bytes_of(value,expert_weight=role=='experts' and label in ('w13_weight','w2_weight'))
            except (ValueError, RuntimeError) as exc:
                missing[name]=str(exc)[:130]
                continue
            entries[name]=dict(detail,device=device,shape=list(shape),stride=list(stride),
                               dtype=dtype,offset=offset)
            seen[physical]=name
    return dict(manifest=selected['manifest'],selection=selected['selection'],
                **(dict(expert_layouts=layouts) if layouts else {}),
                binding=selected['binding'],modules=selected['modules'],declared=selected['declared'],
                referenced=selected['referenced'],missing=missing,
                rejected={f'{layer}.{role}':reason for (role,layer),reason in cache.rejected.items()},
                entries=entries,entries_sha256=fingerprint(entries),
                methods={f'{layer}.{role}':type(p.methods[2]).__module__+'.'+type(p.methods[2]).__qualname__
                         for (role,layer),p in cache.pins.items()},
                read_bytes=sum(item.get('nbytes',0) for item in entries.values()))


def configuration(worker):
    from vllm.config import get_current_vllm_config_or_none
    cfg=worker.model_runner.vllm_config
    prior=get_current_vllm_config_or_none()
    require(worker.vllm_config is cfg and (prior is None or prior is cfg),'RELOAD_CONFIG_OWNER')
    return cfg,prior


def native_reload(worker, operation):
    """One original Worker call using its own cold-load config scope."""
    from vllm.config import get_current_vllm_config_or_none, set_current_vllm_config
    require(worker._dcat_reload_stage==('prepared',operation), 'RELOAD_NOT_PREPARED')
    cfg,prior=configuration(worker)
    # Consume the operation before calling vLLM. Exceptions are terminal, even
    # when the framework restores its ambient configuration successfully.
    worker._dcat_reload_stage=('entered',operation)
    with set_current_vllm_config(cfg):
        require(get_current_vllm_config_or_none() is cfg, 'RELOAD_CONFIG_ENTER')
        result=worker.reload_weights()
        require(result is None and get_current_vllm_config_or_none() is cfg,
                'RELOAD_CONFIG_CALL')
    require(get_current_vllm_config_or_none() is prior and
            cfg is worker.model_runner.vllm_config is worker.vllm_config, 'RELOAD_CONFIG_EXIT')
    worker._dcat_reload_stage=('returned',operation)
    return dict(result=result,context_restored=True,prior='own' if prior is cfg else 'empty',
                context=symbol(set_current_vllm_config))


def observe(worker, phase, data, run):
    import torch
    from vllm.distributed.parallel_state import get_world_group, get_tp_group, get_dp_group
    from dcatpfi_tools.service_dedicated_single import worker_group
    runner=worker.model_runner
    ident=worker._dcat_service_identity
    rank=ident['rank']
    pc=runner.vllm_config.parallel_config
    group=worker_group(worker,ident,pc,get_world_group(),get_tp_group(),get_dp_group(),None)
    require(group['run']==run and rank==group['rank'] and ident['runtime']==deployment(runner)
            and ident['plugin'] is ident['measure'] is False and ident['profile']=='q4-tp2'
            and data['boots'][str(rank)]==ident['boot'] and not getattr(worker,'_dcat_binding',None)
            and not getattr(worker,'_dcat_tap',None) and getattr(runner,'execute_model_state',None) is None,
            'RELOAD_WORKER_DRIFT')
    old, error=worker._dcat_projection_cache
    op=data['operation']
    stage=getattr(worker,'_dcat_reload_stage',None)
    start=monotonic()
    if phase=='native':
        require(not error and old.revoked and not old.pins and
                worker._dcat_reload_source==source(worker),'RELOAD_CHANGED')
        torch.npu.synchronize()
        result=native_reload(worker,op)
        torch.npu.synchronize()
        return dict(result,rank=rank,boot=ident['boot'],operation=op,run=run,
                    synchronized=True,elapsed=monotonic()-start)
    with torch.inference_mode():
        torch.npu.synchronize()
        evidence=source(worker)
        if phase=='before':
            require(stage is None and old is not None and not error,'RELOAD_NO_CACHE '+str(error)[:150])
            configuration(worker)
            facts=snapshot(old,runner,ident,ident['boot'])
            old.invalidate()
            worker._dcat_reload_stage=('prepared',op)
            worker._dcat_reload_source=evidence
        else:
            require(phase=='after' and stage==('returned',op) and old.revoked and not old.pins,
                    'RELOAD_EPOCH')
            new=bind(runner,ident,op)
            facts=snapshot(new,runner,ident,op)
            worker._dcat_projection_cache=(new,None)
            worker._dcat_reload_stage='finished'
        torch.npu.synchronize()
        return dict(rank=rank,boot=ident['boot'],operation=op,phase=phase,run=run,
                    slots=facts,source=evidence,encoder=encoder(runner,'q4'),synchronized=True,
                    elapsed=monotonic()-start,allocated=int(torch.npu.memory_allocated()),
                    peak=int(torch.npu.max_memory_allocated()),reserved=int(torch.npu.memory_reserved()),
                    writes_by_tester=0,qualification_granted=False)
