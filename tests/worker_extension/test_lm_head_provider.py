import unittest
from unittest.mock import patch
from types import SimpleNamespace as NS
import torch
import demoncat.runtime.vllm_ascend.worker_extension.qwen38.lm_head_provider as implementation

LIB=torch.library.Library('dcat_lm_weight_test','DEF')
LIB.define('linear(Tensor input, Tensor weight, Tensor? bias=None) -> Tensor')
LIB.impl('linear',lambda input,weight,bias=None:torch.nn.functional.linear(input,weight,bias),'CPU')
class UnquantizedEmbeddingMethod:pass
class Head(torch.nn.Module):
    def __init__(self,start):
        super().__init__();self.weight=torch.nn.Parameter(torch.randn(16,8,dtype=torch.bfloat16),requires_grad=False)
        self.quant_method=UnquantizedEmbeddingMethod();self.shard_indices=NS(org_vocab_start_index=start,org_vocab_end_index=start+16)
class Runner:
    def __init__(self,model):self.model=model;self.execute_model_state=None
    def execute_model(self,scheduler):
        self.execute_model_state=NS(logits=torch.ops.dcat_lm_weight_test.linear(torch.ones(1,8,dtype=torch.bfloat16),self.model.lm_head.weight).float())
    def sample_tokens(self):return self.execute_model_state.logits.argmax(-1)
class Provider(implementation.LMHeadProvider):operator='dcat_lm_weight_test::linear'

class HeadWeight(unittest.TestCase):
    def make(self,start=0):
        model=torch.nn.Module();model.lm_head=Head(start);model.embed_tokens=Head(start)
        tensor=model.lm_head.weight
        census=dict(parameter_readers={'lm_head.weight':dict(operator=Provider.operator,argument='weight')},parameters=[dict(name='lm_head.weight',format=2,contiguous=True,storage_id=str(tensor.untyped_storage()._cdata))])
        worker=NS(model_runner=Runner(model),_v2_weight_example_context=dict(census=census,boundary=lambda:dict(dedicated_instance=True,accepting=False,inflight=0)))
        return model,worker,census

    def test_two_owners_real_weight_and_sampler_read_exact_restore(self):
        stream=NS(synchronize=lambda:None)
        with patch.object(implementation,'audit_sources'),patch.object(torch,'npu',NS(current_stream=lambda:stream),create=True),torch.inference_mode():
            for start in (0,16):
                model,worker,census=self.make(start);original=model.lm_head.weight.clone()
                for owner in ('first','second'):
                    provider=Provider(worker,model,{'rank':int(start>0)},mechanism='external.row12_lm_head_weight',region_kind='persistent_weight')
                    for action in ('prepare','register','check','enable'):provider.dispatch(action,{},owner=owner,generation=1)
                    worker.model_runner.execute_model(NS(num_scheduled_tokens={'real-request':1}))
                    worker.model_runner.sample_tokens()
                    self.assertEqual(len(provider.requests),1);self.assertTrue(provider.sampler_records[0]['consumed'])
                    if start==0:
                        self.assertTrue(torch.equal(model.lm_head.weight[10:13],original[10:13]*.5))
                        self.assertTrue(torch.equal(model.lm_head.weight[:10],original[:10]))
                        self.assertTrue(torch.equal(model.lm_head.weight[13:],original[13:]))
                    else:self.assertTrue(torch.equal(model.lm_head.weight,original));self.assertTrue(provider.requests[0]['guard'])
                    for action in ('disable','unregister'):result=provider.dispatch(action,{},owner=owner,generation=1)
                    self.assertTrue(result['recovery']['resources_zero']);self.assertTrue(torch.equal(model.lm_head.weight,original))
                    self.assertNotIn('execute_model',vars(worker.model_runner));self.assertNotIn('sample_tokens',vars(worker.model_runner))

    def test_missing_reader_private_format_tied_or_extra_copy_refuse_before_write(self):
        with patch.object(implementation,'audit_sources'):
            for kind in ('reader','private','tied','copy'):
                model,worker,census=self.make();before=model.lm_head.weight.clone()
                if kind=='reader':census['parameter_readers']={}
                elif kind=='private':census['parameters'][0]['format']=29
                elif kind=='tied':model.embed_tokens.weight=model.lm_head.weight
                else:model.lm_head.packed_weight=model.lm_head.weight.detach().clone()
                with self.assertRaises((ValueError,RuntimeError)):
                    Provider(worker,model,{'rank':0},mechanism='external.row12_lm_head_weight',region_kind='persistent_weight')
                self.assertTrue(torch.equal(before,model.lm_head.weight));self.assertNotIn('execute_model',vars(worker.model_runner))

    def test_formal_unknown_attribution(self):
        stream=NS(synchronize=lambda:None)
        with patch.object(implementation,'audit_sources'),patch.object(torch,'npu',NS(current_stream=lambda:stream),create=True),torch.inference_mode():
            for formal in (False,True):
                model,worker,census=self.make();original=model.lm_head.weight.clone()
                provider=Provider(worker,model,{'rank':0},mechanism='external.row12_lm_head_weight',region_kind='persistent_weight')
                for action in ('prepare','register','check','enable'):provider.dispatch(action,{},owner='owner',generation=1)
                with patch('demoncat.runtime.vllm_ascend.worker_extension.formal_registration.state',return_value=object() if formal else None):
                    if formal:
                        worker.model_runner.execute_model(NS(num_scheduled_tokens={'a':1,'b':1}))
                        worker.model_runner.sample_tokens()
                        self.assertEqual(provider.requests[0]['attribution_warning'],'并发时命中归属未知')
                        self.assertEqual(provider.requests[0]['request_id'],'unattributed-forward-0')
                        self.assertTrue(provider.requests[0]['consumed'])
                        worker.model_runner.execute_model(NS(num_scheduled_tokens={'c':1}))
                        worker.model_runner.sample_tokens()
                        self.assertIsNone(provider.requests[1]['attribution_warning'])
                        self.assertEqual(provider.requests[1]['request_id'],'c')
                    else:
                        with self.assertRaisesRegex((ValueError,RuntimeError),'LM_HEAD_SERIAL_REQUEST_REQUIRED'):
                            worker.model_runner.execute_model(NS(num_scheduled_tokens={'a':1,'b':1}))
                        self.assertEqual(provider.requests,[])
                        worker.model_runner.execute_model(NS(num_scheduled_tokens={'a':1}))
                        worker.model_runner.sample_tokens()
                for action in ('disable','unregister'):result=provider.dispatch(action,{},owner='owner',generation=1)
                self.assertTrue(result['recovery']['resources_zero'])
                self.assertTrue(torch.equal(model.lm_head.weight,original))
