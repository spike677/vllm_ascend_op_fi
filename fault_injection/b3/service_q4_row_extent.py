"""Logical prefix and physical V2 row count on the current Qwen4 step."""
import torch

from .quant_squeeze_v2 import require
from .service_local_roles import _Scheduled


def row_extent(batch,scheduled,width):
    """Require both native counts and the actual mask. Never infer liveness from TP."""
    valid=batch.num_tokens
    physical=batch.num_tokens_after_padding
    mask=batch.is_padding
    require(type(width) is int and width>0 and type(valid) is type(physical) is int
            and scheduled==valid>0 and physical in (valid,((valid+width-1)//width)*width)
            and isinstance(mask,torch.Tensor) and mask.dtype==torch.bool and mask.shape==(physical,)
            and mask.tolist()==[False]*valid+[True]*(physical-valid),'Q4_PHYSICAL_ROWS')
    return dict(valid=valid,physical=physical,padding=physical-valid)


class PrefixSchedule(_Scheduled):
    def prepare(self,base,scheduler_output,*args,**kwargs):
        batch=super().prepare(base,scheduler_output,*args,**kwargs)
        if self.frame is not None:
            self.axis['extent']=row_extent(batch,sum(self.axis['counts']),len(self.inventory.identity['tp']))
        return batch
