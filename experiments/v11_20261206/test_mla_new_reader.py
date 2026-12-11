import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
from fault_injection.b3 import mla_component_reader as reader
from test_mla_reader_reset import fixture


def new_fixture():
    r,mods,o,s,args,metadata=fixture()
    cls=type('AscendMLAAttention',(),{'__module__':'vllm_ascend.attention.mla_v1'})
    mods['vllm_ascend.attention.mla_v1'].AscendMLAAttention=cls
    new=cls();vars(new).update(vars(o))
    type(new.impl).forward=lambda self,*args:None
    wrapper=r.runner.compilation_config.static_forward_context['mla'];wrapper.mla_attn=new
    wrapper.output_token_shard_size=1;wrapper.dcp_q_replicate_enabled=False
    r.runner.compilation_config.static_forward_context['mla.attn']=new
    args.pop('need_gather_q_kv')
    layers=dict(r.runner.compilation_config.static_forward_context)
    return r,mods,new,args,metadata,layers


class NewMLAReaderTests(unittest.TestCase):
    def test_three_argument_hidden_reader_and_matching_context(self):
        r,mods,o,args,metadata,layers=new_fixture()
        with patch.dict(sys.modules,mods),patch.object(reader,'source_proof',return_value={}) as proof:
            result=reader.numeric_arguments(r,args,metadata,layers=layers)
        proof.assert_called_once_with(r,'030')
        self.assertEqual(len(result),1);self.assertIs(result[0],args['hidden_states'])

    def test_foreign_context_output_sharding_method_source_and_dummy_rejected(self):
        for case in ('missing_context','changed_context','shard','qrep','wrapped','sparse','mlapo','quant','alias','dummy','empty','cp','schema','source'):
            with self.subTest(case=case):
                r,mods,o,args,metadata,layers=new_fixture()
                if case=='missing_context':layers=None
                if case=='changed_context':layers['mla']=NS()
                if case=='shard':layers['mla'].output_token_shard_size=2
                if case=='qrep':layers['mla'].dcp_q_replicate_enabled=True
                if case=='wrapped':o.impl.forward=lambda *args:None
                if case=='sparse':o.use_sparse=True
                if case=='mlapo':o.impl.enable_mlapo=True
                if case=='quant':o.impl.fa_quant_layer=True
                if case=='alias':args['output']=args['hidden_states']
                if case=='dummy':metadata=None
                if case=='empty':metadata['mla.attn'].num_actual_tokens=0
                if case=='cp':r.runner.vllm_config.parallel_config.decode_context_parallel_size=2
                if case=='schema':args['unexpected']=0
                with patch.dict(sys.modules,mods),patch.object(reader,'source_proof',return_value={},side_effect=ValueError('source') if case=='source' else None):
                    self.assertIsNone(reader.numeric_arguments(r,args,metadata,layers=layers))

    def test_schema_select_uses_actual_forward_context(self):
        r,mods,o,args,metadata,layers=new_fixture()
        mods['vllm.forward_context']=NS(get_forward_context=lambda:NS(attn_metadata=metadata,no_compile_layers=layers))
        schema=NS(name='vllm::mla_forward',arguments=[NS(name=k) for k in args])
        with patch.dict(sys.modules,mods),patch.object(reader,'source_proof',return_value={}):
            result=reader.select(r,schema,tuple(args.values()),{})
        self.assertIs(result[0],args['hidden_states'])

    def test_new_sources_do_not_accept_old_profile_or_partial_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            file=Path(td)/'mla.py';file.write_bytes(b'new image')
            key='vllm_ascend.ops.mla';mods={key:NS(__file__=str(file))}
            expected=hashlib.sha256(file.read_bytes()).hexdigest()
            with patch.dict(sys.modules,mods),patch.object(reader,'NEW_IMAGE_SOURCES',{key:expected}),patch.object(reader,'SOURCES',{key:'0'*64}):
                self.assertEqual(reader.source_proof(NS(),'030'),{key:expected})
                with self.assertRaises(ValueError):reader.source_proof(NS(),'026')
                with self.assertRaises(ValueError):reader.source_proof(NS(),'unknown')
            with patch.dict(sys.modules,mods),patch.object(reader,'NEW_IMAGE_SOURCES',{key:expected,'missing.module':expected}):
                with self.assertRaises(ValueError):reader.source_proof(NS(),'030')
