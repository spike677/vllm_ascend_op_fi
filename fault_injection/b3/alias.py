"""Detach the real ND output view before its writer, leaving its base intact."""
import inspect
import torch
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes
from .attention import validate


def storage(value):return value.untyped_storage().data_ptr()


class Allocations(TorchDispatchMode):
    def __init__(self,context):super().__init__();self.context=context
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        result=func(*args,**(kwargs or {}))
        if func._schema.name=='aten::empty' and isinstance(result,torch.Tensor):
            self.context['allocations'].append(result)
        return result


def install(runtime):
    name='b3.row15.alias_write_loss'
    for site,module in runtime.target_cache.get(name,[]):
        impl=module.impl;validate(runtime,impl)
        outer_original=module.forward;writer_original=impl.forward;signature=inspect.signature(writer_original)
        def outer(*args,_site=site,_original=outer_original,**kwargs):
            r=runtime
            if r.owner is None or r.recipe['handler']!='alias':return _original(*args,**kwargs)
            if r.alias_context is not None:raise RuntimeError('B3_ALIAS_NESTED_WRITER')
            context=dict(site=_site,allocations=[],base=None)
            r.alias_context=context
            try:
                with Allocations(context):result=_original(*args,**kwargs)
                base=context['base'];index=r.indices[_site]
                if base is None or not isinstance(result,torch.Tensor) or storage(result)!=storage(base):
                    r.failure=r.failure or 'B3_ALIAS_RETURN_BASE_UNPROVEN';r.counts[index,2].add_(1)
                else:
                    from .effect_changes import observe
                    observe(r,_site,context['private'].view_as(result),result,'completed_writer_vs_stale_base')
                    if getattr(r,'acceptance_trace',None) is not None:
                        with _disable_current_modes():
                            # The writer ran exactly once. Its completed private
                            # output supplies the no-loss value without replay.
                            completed=context['private'].view_as(result)
                            original=result
                            result=r._trace_replacement(_site,completed,original,lambda:context['saved'].detach().cpu())
                            if result is completed:
                                r.counts[index,0].sub_(context['unchanged'].to(torch.int64))
                                return result
                            event=r.trace_pending[storage(result)][0]
                            from .acceptance_trace import tensor_record
                            r.acceptance_trace.events[event]['alias_chain']=dict(
                                natural_base_view=True,writer_calls=1,private_writer_storage=True,
                                base_before=tensor_record(context['saved']),base_after=tensor_record(original),
                                completed_writer=tensor_record(completed),base_writeback=False)
                    r.pending[storage(result)]=(index,result)
                return result
            finally:r.alias_context=None
        def writer(*args,_site=site,_original=writer_original,_signature=signature,**kwargs):
            r=runtime
            if r.owner is None or r.recipe['handler']!='alias':return _original(*args,**kwargs)
            context=r.alias_context;index=r.indices[_site]
            if context is None or context['site']!=_site:raise RuntimeError('B3_ALIAS_WRITER_OUTSIDE_PARENT')
            binding=_signature.bind(*args,**kwargs);view=binding.arguments['output']
            candidates=[t for t in context['allocations'] if t is not view and storage(t)==storage(view)
                        and t.is_contiguous() and view.is_contiguous() and t.numel()==view.numel()
                        and t.storage_offset()==view.storage_offset()==0]
            if len(candidates)!=1 or view.dtype!=torch.bfloat16:
                r.failure=r.failure or 'B3_ALIAS_NATURAL_BASE_VIEW_UNPROVEN';r.counts[index,2].add_(1)
                return _original(*args,**kwargs)
            base=candidates[0]
            with _disable_current_modes():
                saved=base.clone();private=view.clone()
            binding.arguments['output']=private
            result=_original(*binding.args,**binding.kwargs)
            if not isinstance(result,torch.Tensor) or storage(result)!=storage(private):
                raise RuntimeError('B3_ALIAS_WRITER_RETURN_CHANGED')
            with _disable_current_modes():
                unchanged=(saved.reshape(-1).view(torch.int16)==base.reshape(-1).view(torch.int16)).all()
                r.counts[index,0].add_(unchanged.to(torch.int64));r.counts[index,2].add_((~unchanged).to(torch.int64))
            context.update(base=base,private=private,saved=saved,unchanged=unchanged)
            return result
        runtime._pin(module,'forward',outer,permanent=True)
        runtime._pin(impl,'forward',writer,permanent=True)
