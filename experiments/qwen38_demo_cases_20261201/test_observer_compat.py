import unittest
import torch
from observer_compat import PacketMetadata,isolate_statistics_hooks
from torch.utils._python_dispatch import TorchDispatchMode


class PacketTest(unittest.TestCase):
    def test_mix_hooks_preserve_forward_source_identity(self):
        from types import SimpleNamespace
        from observer_compat import preserve_inference_module_forwards
        class Model(torch.nn.Module):
            def forward(self,x):return x+1
        def unsafe(m):m.forward=lambda x:x-1
        processor=SimpleNamespace(wrap_forward_with_hook_safety=unsafe)
        preserve_inference_module_forwards(processor)
        model=Model();before=model.forward.__func__;seen=[]
        processor.wrap_forward_with_hook_safety(model)
        hook=model.register_forward_hook(lambda m,a,o:seen.append(o.item()))
        self.assertIs(model.forward.__func__,before)
        self.assertEqual(model(torch.tensor(2.)).item(),3.)
        self.assertEqual(seen,[3.]);hook.remove()
    def test_statistics_reads_not_counted_as_consumers(self):
        class ObserverModule(torch.nn.Module):
            def forward(self,x):return torch.neg(x)
        class Mode(TorchDispatchMode):
            def __init__(self):super().__init__();self.ops=[]
            def __torch_dispatch__(self,func,types,args=(),kwargs=None):
                self.ops.append(func._schema.name);return func(*args,**(kwargs or {}))
        original_register=torch.nn.Module.register_forward_hook
        isolate_statistics_hooks(ObserverModule)
        obj=ObserverModule()
        stats=[]
        obj.register_forward_pre_hook(lambda m,a:stats.append(float(a[0].sum())))
        obj.register_forward_hook(lambda m,a,o:stats.append(float(o.sum())))
        x=torch.tensor([2.]);mode=Mode()
        with mode:out=obj(x)
        self.assertEqual(mode.ops,['aten::neg'])
        self.assertEqual(stats,[2.,-2.])
        self.assertEqual(out.item(),-2.)
        self.assertIs(torch.nn.Module.register_forward_hook,original_register)
    def test_observer_wrapper_keeps_real_overload(self):
        original=torch.ops.aten.neg
        meta=PacketMetadata(torch)
        def wrapper(*args, **kwargs):return original(*args, **kwargs)
        wrapper.__module__='msprobe.test'
        torch.ops.aten.neg=wrapper
        try:
            repairs=meta.restore_metadata()
            self.assertIn('aten.neg', repairs)
            self.assertIs(wrapper.default,original.default)
            self.assertTrue(torch.equal(wrapper(torch.tensor([2.])),torch.tensor([-2.])))
        finally:torch.ops.aten.neg=original

    def test_foreign_wrapper_rejected(self):
        original=torch.ops.aten.neg
        meta=PacketMetadata(torch)
        torch.ops.aten.neg=lambda *a:None
        try:
            with self.assertRaisesRegex(RuntimeError,'UNEXPECTED_OPERATOR_WRAPPER'):
                meta.restore_metadata()
        finally:torch.ops.aten.neg=original


if __name__=='__main__':unittest.main()
