"""Experimental observer metadata adapter; never replaces an operator or kernel."""
import types
import functools


def preserve_inference_module_forwards(module_processor):
    """Keep original source identity; mix hooks still register on every module.

    msprobe's optional forward wrapper handles activation-checkpoint recompute
    exceptions. These experiments are eager inference with no checkpoint/backward.
    No product identity check or actual model forward is changed.
    """
    if getattr(module_processor, '_demo_inference_forward_preserved', False):
        return
    original = module_processor.wrap_forward_with_hook_safety
    def preserve(module):
        return None
    module_processor.wrap_forward_with_hook_safety = preserve
    module_processor._demo_inference_forward_preserved = True
    module_processor._demo_original_wrap_forward = original


def isolate_statistics_hooks(hook_class):
    """Exclude only observer callback reads from product dispatch-consumer evidence.

    The actual API forward remains under the original dispatch modes. Apply to
    msprobe's HOOKModule subclass only, never torch.nn.Module or model modules.
    """
    from torch.utils._python_dispatch import _disable_current_modes
    if vars(hook_class).get('_demo_statistics_isolated'):
        return
    for name in ('register_forward_pre_hook','register_forward_hook'):
        original=getattr(hook_class,name)
        def register(self,hook,*args,_original=original,**kwargs):
            @functools.wraps(hook)
            def observe(*hook_args,**hook_kwargs):
                with _disable_current_modes():
                    return hook(*hook_args,**hook_kwargs)
            return _original(self,observe,*args,**kwargs)
        setattr(hook_class,name,register)
    hook_class._demo_statistics_isolated=True


class PacketMetadata:
    def __init__(self, torch):
        self.entries = []
        for name in dir(torch.ops):
            namespace = getattr(torch.ops, name)
            if not isinstance(namespace, torch._ops._OpNamespace):
                continue
            for op in dir(namespace):
                packet = getattr(namespace, op)
                if isinstance(packet, torch._ops.OpOverloadPacket):
                    overloads = {v: getattr(packet, v) for v in packet.overloads()}
                    self.entries.append((name, namespace, op, packet, overloads))

    def restore_metadata(self):
        """msprobe turns packets into functions; Python dispatch still needs overloads."""
        changed = []
        for nsname, namespace, name, original, overloads in self.entries:
            current = getattr(namespace, name)
            if current is original:
                continue
            if not isinstance(current, types.FunctionType) or not current.__module__.startswith('msprobe.'):
                raise RuntimeError('UNEXPECTED_OPERATOR_WRAPPER:' + nsname + '.' + name)
            for overload, value in overloads.items():
                prior = getattr(current, overload, None)
                if prior is not None and prior is not value:
                    raise RuntimeError('OBSERVER_OVERLOAD_IDENTITY_CHANGED:' + name)
                setattr(current, overload, value)
            changed.append(nsname + '.' + name)
        return changed
