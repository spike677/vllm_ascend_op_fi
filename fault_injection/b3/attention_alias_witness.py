"""Read-only witness of existing alias writer state; never installs or replays."""
import hashlib
import torch
from torch.utils._python_dispatch import _disable_current_modes
from .foundation_binding import require
from .environment import fingerprint


def bytes_sha(tensor):
    with _disable_current_modes():
        require(tensor.is_contiguous() and tensor.dtype==torch.bfloat16,'ALIAS_WITNESS_LAYOUT')
        return hashlib.sha256(tensor.detach().reshape(-1).view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


class PrivateWriteWitness:
    def __init__(self,context,view,site):
        require(context['site']==site and view.dtype==torch.bfloat16 and view.is_contiguous()
            and view.storage_offset()==0,'ALIAS_WITNESS_CONTEXT')
        ptr=view.untyped_storage().data_ptr()
        bases=[x for x in context['allocations'] if x is not view and x.untyped_storage().data_ptr()==ptr
            and x.is_contiguous() and x.storage_offset()==0 and x.numel()==view.numel()]
        require(len(bases)==1,'ALIAS_WITNESS_NATURAL_BASE_REQUIRED')
        self.base=bases[0];self.context=context;self.site=site;self.before=bytes_sha(self.base)
        self.shape=list(view.shape);self.finished=False

    def finish(self,context,result,*,real_writer_calls):
        require(not self.finished and context is self.context and context.get('base') is self.base
            and real_writer_calls==1,'ALIAS_WITNESS_CALL_CONTEXT')
        private=context.get('private');saved=context.get('saved')
        require(isinstance(private,torch.Tensor) and isinstance(saved,torch.Tensor)
            and isinstance(result,torch.Tensor) and list(private.shape)==self.shape
            and private.untyped_storage().data_ptr()!=self.base.untyped_storage().data_ptr()
            and result.untyped_storage().data_ptr()==private.untyped_storage().data_ptr(),
            'ALIAS_WITNESS_PRIVATE_WRITER_RETURN')
        after=bytes_sha(self.base);reference=bytes_sha(saved);completed=bytes_sha(private)
        require(self.before==after==reference,'ALIAS_WITNESS_BASE_CHANGED')
        self.finished=True
        proof=dict(site=self.site,base_before=self.before,base_after=after,saved_original=reference,
            completed_writer=completed,writer_calls=real_writer_calls,private_writer_storage=True,
            base_writeback=False,downstream_consumer_proven=False,binding_granted=False)
        return dict(proof,sha256=fingerprint(proof))
