import unittest
from types import SimpleNamespace as NS,MethodType
from fault_injection.b3.sampling_protocol import check
from fault_injection.b3.unreviewed_path import UnreviewedPath


class AscendTopKTopPSampler:
    __module__='vllm_ascend.sample.sampler'
    def forward(self,*a):return self._forward_method(*a)
    def forward_native(self,*a):return a
    def forward_oot(self,*a):return self.forward_native(*a)
    def forward_cuda(self,*a):return a


def fixture():
    topk=AscendTopKTopPSampler();topk._forward_method=topk.forward_oot
    sampler=type('AscendSampler',(),{'__module__':'vllm_ascend.sample.sampler'})()
    sampler.topk_topp_sampler=topk
    runner=NS(sampler=sampler,vllm_config=NS(model_config=NS(enforce_eager=True),parallel_config=NS(pipeline_parallel_size=1),speculative_config=None))
    return NS(source=lambda obj:None),runner,NS(enable_reduce_sample=False)


def run(v,batch=False):
    reg,runner,cfg=v;check(reg,runner,batch_invariant=batch,ascend_config=cfg)


class Tests(unittest.TestCase):
    def test_nn_module_direct_native_binding_without_custom_dispatch(self):
        v=fixture();obj=v[1].sampler.topk_topp_sampler
        del obj._forward_method;obj.forward=obj.forward_native;run(v)
        obj.forward=obj.forward_cuda
        with self.assertRaisesRegex(UnreviewedPath,'DISPATCH'):run(v)
        obj.forward=MethodType(lambda self,*args:args,obj)
        with self.assertRaisesRegex(UnreviewedPath,'BINDING'):run(v)

    def test_native_and_oot_dispatch(self):
        v=fixture();run(v)
        v[1].sampler.topk_topp_sampler._forward_method=v[1].sampler.topk_topp_sampler.forward_native;run(v)
    def test_foreign_wrappers_and_dispatch_rejected(self):
        for attr in ('forward','forward_native','_forward_method'):
            v=fixture();obj=v[1].sampler.topk_topp_sampler
            setattr(obj,attr,MethodType(lambda self,*a:a,obj))
            with self.assertRaisesRegex(UnreviewedPath,'BINDING'):run(v)
        v=fixture();obj=v[1].sampler.topk_topp_sampler;obj._forward_method=obj.forward_cuda
        with self.assertRaisesRegex(UnreviewedPath,'DISPATCH'):run(v)
    def test_bypass_branches_rejected(self):
        for mutation in ('batch','reduce','spec','pp','graph','v2'):
            v=fixture();r=v[1]
            if mutation=='reduce':v[2].enable_reduce_sample=True
            if mutation=='spec':r.vllm_config.speculative_config=object()
            if mutation=='pp':r.vllm_config.parallel_config.pipeline_parallel_size=2
            if mutation=='graph':r.vllm_config.model_config.enforce_eager=False
            if mutation=='v2':r.sampler=object()
            with self.assertRaises(UnreviewedPath):run(v,batch=mutation=='batch')
    def test_changed_source_rejected(self):
        v=fixture()
        def reject(obj):raise UnreviewedPath('SOURCE_CHANGED')
        v[0].source=reject
        with self.assertRaisesRegex(UnreviewedPath,'SOURCE_CHANGED'):run(v)
