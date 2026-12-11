import unittest
import sys
from unittest.mock import patch
from types import FunctionType
from types import SimpleNamespace
from fault_injection.b3.dense_mlp_protocol import check
from fault_injection.b3.unreviewed_path import UnreviewedPath


def fixture():
    def forward(self,x):return x
    cls=type('LlamaMLP',(),{'__module__':'vllm.model_executor.models.llama','forward':forward})
    mlp=cls();method=type('AscendUnquantizedLinearMethod',(),{})()
    mlp.down_proj=SimpleNamespace(quant_method=method,quant_config=None)
    registry=SimpleNamespace(source=lambda obj:None)
    return registry,SimpleNamespace(layers=[SimpleNamespace(mlp=mlp)]),mlp

class Tests(unittest.TestCase):
    def test_reviewed_dense_path(self):
        registry,decoder,mlp=fixture();check(registry,decoder,helper=False)
    def test_fused_quant_cannot_reuse_plain_activation_proof(self):
        registry,decoder,mlp=fixture();mlp.down_proj._input_quant_key='FP8'
        with self.assertRaisesRegex(UnreviewedPath,'FUSED_ACT_QUANT'):check(registry,decoder,helper=False)
    def test_unreviewed_quant_method_refused(self):
        registry,decoder,mlp=fixture();mlp.down_proj.quant_method=object()
        with self.assertRaisesRegex(UnreviewedPath,'UNQUANTIZED'):check(registry,decoder,helper=False)
    def test_foreign_forward_refused(self):
        registry,decoder,mlp=fixture();mlp.forward=lambda x:x
        with self.assertRaisesRegex(UnreviewedPath,'FORWARD_CHANGED'):check(registry,decoder,helper=False)
    def test_other_mlp_and_missing_layers_refused(self):
        registry,decoder,mlp=fixture();decoder.layers=[]
        with self.assertRaisesRegex(UnreviewedPath,'LAYERS_REQUIRED'):check(registry,decoder,helper=False)
        decoder.layers=[SimpleNamespace(mlp=object())]
        with self.assertRaisesRegex(UnreviewedPath,'IMPLEMENTATION_CHANGED'):check(registry,decoder,helper=False)
    def test_helper_identity_and_selector_checked(self):
        registry,decoder,mlp=fixture()
        def selector(down):return None
        def template(*args):return None
        helper=FunctionType(template.__code__,{'get_input_quant_key':selector})
        fusion=SimpleNamespace(fused_act_quant=SimpleNamespace(maybe_fused_act_quant=helper),
            quant_activation=SimpleNamespace(get_input_quant_key=selector))
        with patch.dict(sys.modules,{'vllm.model_executor.layers.fusion':fusion}), patch.dict(
                mlp.forward.__func__.__globals__,{'maybe_fused_act_quant':helper}):
            check(registry,decoder,helper=True)
            helper.__globals__['get_input_quant_key']=lambda down:None
            with self.assertRaisesRegex(UnreviewedPath,'QUANT_SELECTOR_CHANGED'):check(registry,decoder,helper=True)
            helper.__globals__['get_input_quant_key']=selector
            fusion.fused_act_quant.maybe_fused_act_quant=lambda *args:None
            with self.assertRaisesRegex(UnreviewedPath,'HELPER_CHANGED'):check(registry,decoder,helper=True)
    def test_source_rejection_propagates_before_any_trial(self):
        registry,decoder,mlp=fixture()
        def reject(obj):raise UnreviewedPath('source_changed')
        registry.source=reject
        with self.assertRaisesRegex(UnreviewedPath,'source_changed'):check(registry,decoder,helper=False)

if __name__=='__main__':unittest.main()
