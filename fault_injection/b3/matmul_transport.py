"""Keep LM-head provenance through a verified TP gather; transport is not a reader."""
import torch
from torch.utils._python_dispatch import _disable_current_modes
from .logits_contract_observer import GATHER


def observed(runtime, func, args, kwargs, result):
    """Called only after the one actual gather; never invokes an operator."""
    r=runtime
    values={field.name:value for field,value in zip(func._schema.arguments,args)}
    values.update(kwargs); source=values.get('tensor')
    if not isinstance(source,torch.Tensor):return result
    pointer=source.untyped_storage().data_ptr()
    if pointer not in r.pending:return result
    try:
        from .communication import actual
        group=actual(r)
        valid=(str(func._schema)==GATHER and source.ndim==2 and
            values.get('dim') in (1,-1) and values.get('world_size')==len(group.ranks) and
            values.get('group_name')==group.unique_name and bool(group.unique_name) and
            isinstance(result,torch.Tensor) and result.dtype==source.dtype and result.device==source.device and
            tuple(result.shape)==(source.shape[0],source.shape[1]*len(group.ranks)))
        if not valid:raise ValueError('B3_HEAD_GATHER_LAYOUT_OR_GROUP_UNPROVEN')
    except (ValueError,AttributeError,ImportError) as error:
        r.failure=r.failure or str(error)
        return result
    with _disable_current_modes():
        from .consumer_aliases import copy_edges
        copy_edges(r,[(pointer,r.pending[pointer][0])],[result])
        if getattr(r,'measurement',False):
            r.consumer_operations.append(dict(operator=func._schema.name,
                sites=[r.targets[r.pending[pointer][0]]],copy=True,numeric_consumer=False,
                transport='VERIFIED_TP_HEAD_GATHER',members=list(group.ranks),group_name=group.unique_name))
            r.consumer_operations=r.consumer_operations[-64:]
    return result
