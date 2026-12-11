import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
from fault_injection.b3 import mla_norm_protocol as protocol,mla_component_reader as reader
from test_mla_reader_reset import fixture
from test_mla_new_reader import new_fixture


class MLANormProtocolTests(unittest.TestCase):
    def make(self,profile):
        if profile=='026':r,mods,owner,spec,args,metadata=fixture()
        else:r,mods,owner,args,metadata,layers=new_fixture()
        layer=NS(use_mha=False,use_sequence_parallel_moe=False,self_attn=NS(mla_attn=r.runner.compilation_config.static_forward_context['mla']))
        r.runner.vllm_config=NS(model_config=NS(enforce_eager=True,use_mla=True),
            parallel_config=NS(pipeline_parallel_size=1,data_parallel_size=1,prefill_context_parallel_size=1,decode_context_parallel_size=1),speculative_config=None)
        registry=NS(rules={'profile':profile},source=lambda obj:{})
        return registry,NS(layers=[layer]),r.runner,mods

    def test_both_reviewed_images_require_actual_mla_objects(self):
        for profile in ('026','qwen4'):
            registry,decoder,runner,mods=self.make(profile)
            with patch.dict(sys.modules,mods),patch.object(reader,'source_proof',return_value={}) as proof:
                protocol.check(registry,decoder,runner)
            proof.assert_called_once_with(registry,'026' if profile=='026' else '030')

    def test_unreviewed_config_and_partial_layers_rejected(self):
        for case in ('sp','mha','eager','mla','pp','dp','pcp','dcp','draft','missing','foreign','source'):
            with self.subTest(case=case):
                registry,decoder,runner,mods=self.make('qwen4');cfg=runner.vllm_config
                if case=='sp':decoder.layers[0].use_sequence_parallel_moe=True
                if case=='mha':decoder.layers[0].use_mha=True
                if case=='eager':cfg.model_config.enforce_eager=False
                if case=='mla':cfg.model_config.use_mla=False
                field={'pp':'pipeline_parallel_size','dp':'data_parallel_size','pcp':'prefill_context_parallel_size','dcp':'decode_context_parallel_size'}.get(case)
                if field:setattr(cfg.parallel_config,field,2)
                if case=='draft':cfg.speculative_config=NS()
                if case=='missing':decoder.layers.append(NS())
                if case=='foreign':decoder.layers[0].self_attn.mla_attn=NS()
                with patch.dict(sys.modules,mods),patch.object(reader,'source_proof',return_value={},side_effect=ValueError('source') if case=='source' else None),self.assertRaises(ValueError):
                    protocol.check(registry,decoder,runner)
