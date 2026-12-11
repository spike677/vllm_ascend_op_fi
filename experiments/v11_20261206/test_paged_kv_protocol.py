import unittest
from types import SimpleNamespace as NS
from fault_injection.b3.paged_kv_protocol import check
from fault_injection.b3.unreviewed_path import UnreviewedPath


def fixture():
    cfg=NS(model_config=NS(enforce_eager=True),parallel_config=NS(pipeline_parallel_size=1,prefill_context_parallel_size=1,decode_context_parallel_size=1),cache_config=NS(enable_prefix_caching=False),speculative_config=None)
    impl=NS(vllm_config=cfg,attn_type='decoder',pcp_enabled=False,sliding_window=None,sinks=None,kv_sharing_target_layer_name=None)
    registry=NS(source=lambda obj:None)
    return registry,NS(layers=[NS(self_attn=NS(attn=NS(impl=impl)))]),impl,cfg


class Tests(unittest.TestCase):
    def test_reviewed_default(self):
        r,d,i,c=fixture();check(r,d)
    def test_unreviewed_configuration_refused(self):
        cases=[('model_config','enforce_eager',False,'EAGER'),('parallel_config','prefill_context_parallel_size',2,'PARALLEL'),('parallel_config','decode_context_parallel_size',2,'PARALLEL'),('parallel_config','pipeline_parallel_size',2,'PARALLEL'),('cache_config','enable_prefix_caching',True,'PREFIX')]
        for parent,key,value,code in cases:
            with self.subTest(key=key):
                r,d,i,c=fixture();setattr(getattr(c,parent),key,value)
                with self.assertRaisesRegex(UnreviewedPath,code):check(r,d)
    def test_each_layer_is_checked(self):
        for key,value,code in [('attn_type','encoder','CAUSAL'),('sliding_window',128,'WINDOW'),('sinks',object(),'SINK'),('kv_sharing_target_layer_name','layer0','SHARED'),('pcp_enabled',True,'PCP')]:
            with self.subTest(key=key):
                r,d,i,c=fixture();r2,d2,i2,c2=fixture();d.layers+=d2.layers;setattr(i2,key,value)
                with self.assertRaisesRegex(UnreviewedPath,code):check(r,d)
    def test_missing_or_speculative(self):
        r,d,i,c=fixture();c.speculative_config=object()
        with self.assertRaisesRegex(UnreviewedPath,'SPECULATIVE'):check(r,d)
        r,d,i,c=fixture();c.kv_transfer_config=object()
        with self.assertRaisesRegex(UnreviewedPath,'EXTERNAL_CACHE_OWNER'):check(r,d)
        r,d,i,c=fixture();i.vllm_config=None
        with self.assertRaisesRegex(UnreviewedPath,'CONFIG'):check(r,d)
        r,d,i,c=fixture();d.layers=[]
        with self.assertRaisesRegex(UnreviewedPath,'LAYERS'):check(r,d)
    def test_source_check_propagates(self):
        r,d,i,c=fixture()
        def deny(_):raise UnreviewedPath('changed_source')
        r.source=deny
        with self.assertRaisesRegex(UnreviewedPath,'changed_source'):check(r,d)


if __name__=='__main__':unittest.main()
