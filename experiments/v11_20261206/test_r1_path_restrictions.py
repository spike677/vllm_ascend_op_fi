"""Per-call R1 path restrictions, including asymmetric TP refusal."""
import contextlib
import inspect
import types
import unittest
from unittest.mock import patch
import torch
from fault_injection.b3 import opaque_consumers as gdn
from fault_injection.b3 import tp_execution_policy as tp
from fault_injection.b3.execution_policy import summary
from fault_injection.b3.group import Group
from test_contract_runtime import Round
from test_prepared_runtime import setup
from concurrent.futures import ThreadPoolExecutor

class PathRestrictionTests(unittest.TestCase):
    def test_startup_records_actual_no_dbo_without_collective_recipe(self):
        import sys
        ps=types.ModuleType('vllm.distributed.parallel_state');ps.__file__='parallel_state.py'
        distributed=types.ModuleType('vllm.distributed');distributed.parallel_state=ps
        vllm=types.ModuleType('vllm');vllm.distributed=distributed
        ubatch=types.SimpleNamespace(__file__='ubatching.py',_THREAD_ID_TO_CONTEXT={})
        r=types.SimpleNamespace(model_device=types.SimpleNamespace(type='npu'),mode='daily',contract_store=None,
            runner=types.SimpleNamespace(vllm_config=types.SimpleNamespace(parallel_config=types.SimpleNamespace(enable_dbo=False))),
            _source_sha=lambda path:tp.UBATCH_SHA)
        with patch.dict(sys.modules,{'vllm':vllm,'vllm.distributed':distributed,'vllm.distributed.parallel_state':ps}),patch.object(tp.importlib,'import_module',return_value=ubatch):
            tp.initialize(r)
            self.assertEqual(r.tp_no_dbo_startup,dict(enable_dbo=False,context_count=0,source_sha256=tp.UBATCH_SHA))
            self.assertIsNone(tp.reason(r))
            ubatch._THREAD_ID_TO_CONTEXT[1]=object()
            self.assertEqual(tp.reason(r),'B3_TP_UBATCH_CONTEXT_PRESENT')

    def test_exact_four_and_six_parameter_signatures(self):
        def old(A_log,a,b,dt_bias):pass
        def new(A_log,a,b,dt_bias,output_head_major:bool=False,output_raw_beta:bool=False):pass
        def wrong(A_log,a,b,dt_bias,output_head_major:bool=True,output_raw_beta:bool=False):pass
        def arbitrary(A_log,a,b,dt_bias,**kwargs):pass
        for fn in (old,new):self.assertIsInstance(gdn.validate_signature(fn),inspect.Signature)
        for fn in (wrong,arbitrary):
            with self.assertRaises(ValueError):gdn.validate_signature(fn)

    def test_nondefault_call_never_counts_consumption_or_recovery_failure(self):
        calls=[]
        def original(A_log,a,b,dt_bias,output_head_major:bool=False,output_raw_beta:bool=False):
            calls.append((output_head_major,output_raw_beta));return a+b
        class Device:pass
        Device.fused_gdn_gating=staticmethod(original)
        x=torch.ones(2);p=x.untyped_storage().data_ptr()
        r=types.SimpleNamespace(owner='o',generation=1,sequence=3,pending={p:(0,x)},pending_origins={},
            counts=torch.tensor([[1,0,0]]),targets=['site'],failure=None,global_bindings=[],measurement=True,
            consumer_operations=[],acceptance_trace=None,quarantined=False,gdn_kernel_sha256='a'*64)
        with patch.object(gdn,'validated_reader',return_value=(Device,original)):gdn.install(r)
        result=Device.fused_gdn_gating(None,x,x,None,output_raw_beta=True)
        self.assertTrue(torch.equal(result,x+x));self.assertEqual(len(calls),1)
        self.assertEqual(r.counts.tolist(),[[1,0,1]]);self.assertFalse(r.pending);self.assertFalse(r.quarantined)
        self.assertIn('UNPROVEN',r.failure);self.assertEqual(summary(r)['events'][0]['frame'],3)
        r.pending={p:(0,x)};r.counts=torch.tensor([[1,0,0]])
        Device.fused_gdn_gating(None,x,x,None)
        self.assertEqual(r.counts.tolist(),[[1,1,0]])
        self.assertEqual(r.consumer_operations[-1]['source_sha256'],'a'*64)

    def test_prepared_c06_refusal_and_separate_path_counters(self):
        r,layer,s=setup('saturation');r.contract_store=types.SimpleNamespace(bindings={'C06':{'status':'UNKNOWN'}})
        x=torch.tensor([[-4.,-1.,.5,7.],[2.,3.,-5.,1.]],dtype=torch.bfloat16)
        prepared=s.prepare_input_for_overlap(layer,x)
        before=prepared.quantized.clone();s.apply(layer,prepared)
        self.assertTrue(torch.equal(before,prepared.quantized));self.assertIn('C06',r.failure)
        self.assertEqual(r.counts.tolist(),[[0,0,1]])
        s.apply(layer,x)
        evidence=summary(r)['quant_paths']['site']
        self.assertEqual(evidence['Prepared'],dict(calls=1,applied=0,consumed=0,failed=1))
        self.assertEqual(evidence['Tensor'],dict(calls=1,applied=1,consumed=1,failed=0))

    def test_one_rank_ubatch_rejects_both_before_collective(self):
        round_=Round(2);rows=[]
        for rank in (0,1):
            rows.append(types.SimpleNamespace(model_device=types.SimpleNamespace(type='npu'),in_step=True,
                rank=rank,group=Group((0,1),rank),exchange=round_.exchange,sequence=1,owner='o',generation=1,tp_policy_sequence=0,
                tp_dbo_config=types.SimpleNamespace(enable_dbo=False),tp_ubatch_module=types.SimpleNamespace(_THREAD_ID_TO_CONTEXT={})))
        rows[1].tp_ubatch_module._THREAD_ID_TO_CONTEXT[123]=0
        def call(r):
            try:tp.check_call(r)
            except ValueError as e:return str(e)
        with ThreadPoolExecutor(max_workers=2) as pool:result=list(pool.map(call,rows))
        self.assertEqual(result,['B3_TP_UBATCH_FRAME_REFUSED']*2)
        for r in rows:r.tp_ubatch_module._THREAD_ID_TO_CONTEXT.clear()
        with ThreadPoolExecutor(max_workers=2) as pool:self.assertEqual(list(pool.map(call,rows)),[None,None])

    def test_tp_config_and_missing_context_are_not_silently_accepted(self):
        r=types.SimpleNamespace(tp_dbo_config=types.SimpleNamespace(enable_dbo=True),tp_ubatch_module=None)
        self.assertEqual(tp.reason(r),'B3_TP_DBO_ENABLED')
        r.tp_dbo_config.enable_dbo=False;r.tp_ubatch_module=types.SimpleNamespace()
        self.assertEqual(tp.reason(r),'B3_TP_UBATCH_CONTEXT_PRESENT')

if __name__=='__main__':unittest.main()
