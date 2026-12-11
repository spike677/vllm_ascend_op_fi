"""Source-bound standard TP reduction, separate from the all-worker control plane."""
import inspect
import torch
from .unreviewed_path import UnreviewedPath


def require(ok,code):
    if not ok:raise UnreviewedPath('M2_TP_'+code)


def check(registry,runner,group,*,actual_group=None):
    cfg=getattr(runner,'vllm_config',None);parallel=getattr(cfg,'parallel_config',None)
    require(getattr(getattr(cfg,'model_config',None),'enforce_eager',None) is True,'EAGER_REQUIRED')
    require(getattr(getattr(cfg,'model_config',None),'dtype',None)==torch.bfloat16,'BF16_REQUIRED')
    require(parallel is not None and getattr(parallel,'enable_dbo',None) is False,'DBO_DISABLED_REQUIRED')
    require(getattr(cfg,'speculative_config',None) is None,'SPECULATIVE_UNREVIEWED')
    if actual_group is None:
        from vllm.distributed.parallel_state import get_tp_group
        actual_group=get_tp_group()
    require(group is actual_group,'ACTUAL_DATA_GROUP_REQUIRED')
    cls=type(group)
    standard=cls.__module__=='vllm.distributed.parallel_state' and cls.__name__=='GroupCoordinator'
    patched=cls.__module__=='vllm_ascend.patch.worker.patch_distributed' and cls.__name__=='GroupCoordinatorPatch'
    require(standard or patched,'GROUP_CLASS_UNREVIEWED')
    if patched:
        bases=cls.__bases__
        require(len(bases)==1 and bases[0].__module__=='vllm.distributed.parallel_state' and bases[0].__name__=='GroupCoordinator','GROUP_BASE_UNREVIEWED')
        # This source-pinned patch changes process-group initialization and
        # release, but the all-reduce path must remain the inherited one.
        for name in ('all_reduce','_all_reduce_out_place'):
            require(inspect.getattr_static(cls,name,None) is inspect.getattr_static(bases[0],name,None),'GROUP_REDUCTION_OVERRIDE')
        registry.source(bases[0])
    ranks=getattr(group,'ranks',None);size=getattr(group,'world_size',None);local=getattr(group,'rank_in_group',None)
    require(isinstance(ranks,(list,tuple)) and type(size) is int and size>1 and len(ranks)==size and len(set(ranks))==size and
            all(type(r) is int and r>=0 for r in ranks) and type(local) is int and 0<=local<size,'MEMBERS_REQUIRED')
    communicator=getattr(group,'device_communicator',None)
    require(type(communicator).__module__=='vllm_ascend.distributed.device_communicators.npu_communicator' and type(communicator).__name__=='NPUCommunicator','COMMUNICATOR_UNREVIEWED')
    require(getattr(communicator,'device_group',None) is getattr(group,'device_group',None) and group.device_group is not None and
            getattr(communicator,'world_size',None)==size,'PROCESS_GROUP_CHANGED')
    require(getattr(communicator,'quantized_ar',None) is None and getattr(communicator,'ca_comm',None) is None,'ALTERNATIVE_REDUCTION_UNREVIEWED')
    for obj,names in ((group,('all_reduce','_all_reduce_out_place')),(communicator,('all_reduce',))):
        registry.source(type(obj))
        for name in names:
            fn=getattr(obj,name,None)
            require(callable(fn) and getattr(fn,'__self__',None) is obj and
                    getattr(fn,'__func__',None) is inspect.getattr_static(type(obj),name,None),'CALLABLE_CHANGED:'+name)
            registry.source(fn)
