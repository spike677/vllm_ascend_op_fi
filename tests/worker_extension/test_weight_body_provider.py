import unittest,hashlib
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch
import test_persistent_weight_example as base
from demoncat.runtime.vllm_ascend.worker_extension.qwen38.weight_body_provider import WeightBodyProvider

LIB=torch.library.Library('dcat_weight_body_test','DEF')
LIB.define('qmm(Tensor x1, Tensor x2, Tensor scale) -> Tensor')
LIB.impl('qmm',lambda x1,x2,scale:(x1.float()@x2.float()*scale.float()).bfloat16(),'CPU')
class Provider(WeightBodyProvider):operator='dcat_weight_body_test::qmm'

class Witness:
    def __init__(self,tensor,**kw):self.t=tensor;self.before=tensor.clone()
    def restored(self):
        if not torch.equal(self.t.view(torch.uint8),self.before.view(torch.uint8)):raise RuntimeError('PHYSICAL_STORAGE_BYTES_NOT_RESTORED')
        return dict(bytes=self.t.numel()*self.t.element_size(),includes_padding=True)

class BodyTests(unittest.TestCase):
    setUp=base.WeightExampleTests.setUp
    def prepare(self):
        self.layer.weight=torch.nn.Parameter(torch.arange(16,dtype=torch.int8).reshape(4,4),requires_grad=False)
        self.census.update(parameter_readers={'projection.weight':dict(operator='npu::npu_quant_matmul',argument='x2',readers=[dict(operator='npu::npu_quant_matmul',argument='x2')])},
            parameters=[dict(name='projection.'+n,physical_storage_bytes=t.numel()*t.element_size()) for n,t in [('weight',self.layer.weight),('weight_scale',self.layer.weight_scale),('weight_scale_fp32',self.layer.weight_scale_fp32)]])
        class Runner:
            def execute_model(inner,scheduler):return torch.ops.dcat_weight_body_test.qmm(torch.ones(1,4),self.layer.weight,self.layer.weight_scale)
        self.worker.model_runner=Runner();self.worker.model_runner.model=self.model
        self.worker._v2_weight_example_context['boundary']=lambda:dict(dedicated_instance=True,accepting=False,inflight=0)
        stream=NS(synchronize=lambda:None)
        for p in (patch.object(torch,'npu',NS(current_stream=lambda:stream),create=True),patch('demoncat.runtime.vllm_ascend.worker_extension.qwen38.weight_body_provider.PhysicalStorageWitness',Witness)):
            p.start();self.addCleanup(p.stop)
    def test_two_owners_both_named_variants_real_consumer_and_restore(self):
        self.prepare();before=self.layer.weight.clone()
        for variant in ('faulty_requant','param_perturb'):
            for owner in ('one','two'):
                p=Provider(self.worker,self.model,{'rank':0},mechanism='external.row2_'+variant,region_kind='persistent_weight')
                for a in ('prepare','register','check','enable'):p.dispatch(a,{},owner=owner,generation=1)
                for _ in range(4):self.worker.model_runner.execute_model(NS(num_scheduled_tokens={'req':1}))
                for a in ('disable','unregister','clean'):p.dispatch(a,{},owner=owner,generation=1)
                r=p.query(owner=owner,generation=1)
                self.assertEqual(r['leases'],0);self.assertEqual(r['reader_observations'],4)
                self.assertTrue(torch.equal(before,self.layer.weight));self.assertEqual(len(r['physical_byte_proofs']),3)
                self.assertEqual(r['events'][0]['restored'],1);self.assertGreater(r['readers'][0]['paired_output']['changed_elements'],0)
    def test_unknown_copy_missing_physical_size_or_reader_refused(self):
        self.prepare()
        for bad in ('copy','size','reader'):
            if bad=='copy':self.layer.packed=self.layer.weight.clone()
            if bad=='size':del self.layer.packed;self.census['parameters'][0]['physical_storage_bytes']=None
            if bad=='reader':self.census['parameters'][0]['physical_storage_bytes']=16;self.census['parameter_readers'].clear()
            with self.assertRaises(RuntimeError):Provider(self.worker,self.model,{'rank':0},mechanism='external.row2_faulty_requant',region_kind='persistent_weight')
    def test_friendly_weight_label_cannot_replace_actual_schema_x2(self):
        self.prepare()
        self.census['parameter_readers']['projection.weight'].update(argument='weight',readers=[dict(operator='npu::npu_quant_matmul',argument='weight')])
        with self.assertRaisesRegex(RuntimeError,'WEIGHT_BODY_ACTUAL_READER_REQUIRED'):
            Provider(self.worker,self.model,{'rank':0},mechanism='external.row2_faulty_requant',region_kind='persistent_weight')

    def test_post_consumer_proof_failure_keeps_result_and_standard_byte_restore(self):
        self.prepare();before=self.layer.weight.clone()
        provider=Provider(self.worker,self.model,{'rank':0},mechanism='external.row2_faulty_requant',region_kind='persistent_weight')
        for action in ('prepare','register','check','enable'):provider.dispatch(action,{},owner='one',generation=1)
        with patch('demoncat.runtime.vllm_ascend.worker_extension.qwen38.weight_body_provider.numeric_change',side_effect=ValueError('paired proof unavailable')):
            result=self.worker.model_runner.execute_model(NS(num_scheduled_tokens={'req':1}))
        self.assertEqual(tuple(result.shape),(1,4))
        state=provider.query(owner='one',generation=1)
        self.assertEqual(state['model_failure']['classification'],'RECOVERY_PENDING')
        self.assertEqual(state['item_status'],'FAILED')
        self.assertEqual(state['reader_observations'],1)
        for action in ('disable','unregister','clean'):provider.dispatch(action,{},owner='one',generation=1)
        state=provider.query(owner='one',generation=1)
        self.assertTrue(state['recovery']['bytes_restored'])
        self.assertTrue(state['recovery']['resources_zero'])
        self.assertTrue(torch.equal(before,self.layer.weight))
        # Only the all-rank host proof, including a new canary, may conclude B.
        self.assertEqual(state['model_failure']['classification'],'RECOVERY_PENDING')
        self.assertEqual(state['model_failure']['failure']['message'],'paired proof unavailable')
