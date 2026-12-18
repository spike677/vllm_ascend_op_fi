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


def bytes_of(tensor):
    """Use the existing allocation witness. No raw payload leaves this process."""
    import torch
    if tensor.device.type=='cpu':
        data=tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy()
        return dict(nbytes=data.nbytes, sha256=hashlib.sha256(data).hexdigest(), format='cpu')
    from demoncat.runtime.vllm_ascend.worker_extension.qwen38.physical_storage_witness import PhysicalStorageWitness
    record = PhysicalStorageWitness(tensor,maximum_bytes=512<<20)
    return dict(nbytes=record.size,sha256=record.before_sha256,format=record.format)


def snapshot(cache, runner, identity, generation):
    selected = cache.view(runner,identity,generation)
    entries, seen, missing = {}, {}, {}
    for (role,layer),item in sorted(cache.pins.items()):
        for label,value,layout in item.pointers:
            name=f'{layer}.{role}.{label}'
            require(name not in entries,'RELOAD_DUPLICATE')
            device, base, size, offset, shape, stride, dtype, _ = layout
            physical=(device,base,size,offset,shape,stride,dtype)
            if physical in seen:
                entries[name]=dict(alias=seen[physical])
                continue
            try:
                detail=bytes_of(value)
            except (ValueError, RuntimeError) as exc:
                missing[name]=str(exc)[:130]
                continue
            entries[name]=dict(detail,device=device,shape=list(shape),stride=list(stride),
                               dtype=dtype,offset=offset)
            seen[physical]=name
    return dict(manifest=selected['manifest'],selection=selected['selection'],
                binding=selected['binding'],modules=selected['modules'],declared=selected['declared'],
                referenced=selected['referenced'],missing=missing,
                rejected={f'{layer}.{role}':reason for (role,layer),reason in cache.rejected.items()},
                entries=entries,entries_sha256=fingerprint(entries),
                methods={f'{layer}.{role}':type(p.methods[2]).__module__+'.'+type(p.methods[2]).__qualname__
                         for (role,layer),p in cache.pins.items()},
                read_bytes=sum(item.get('nbytes',0) for item in entries.values()))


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
    with torch.inference_mode():
        torch.npu.synchronize()
        evidence=source(worker)
        if phase=='before':
            require(stage is None and old is not None and not error,'RELOAD_NO_CACHE '+str(error)[:150])
            facts=snapshot(old,runner,ident,ident['boot'])
            old.invalidate()
            worker._dcat_reload_stage=op
        else:
            require(phase=='after' and stage==op and old.revoked and not old.pins,'RELOAD_EPOCH')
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
