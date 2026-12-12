"""Replay stale failure -> skipped measurement with actual candidate control methods."""
import types,unittest
import review  # verifies the archived manifest and selects the pinned source
import torch
from fault_injection.b3.runtime import Runtime
from fault_injection.b3.runner_control import bind_daily_control
from fault_injection.b3.runner_adapters import RunnerAdapter,PreparedBatchAdapter
from fault_injection.b3.daily_recovery import defer

def simulate(failure):
    ns=types.SimpleNamespace
    r=ns(owner='failed-owner',generation=1,rank=0,mode='daily',sequence=12,
         in_step=False,quarantined=False,measurement=True,requests=[],request_count=0,
         failure=None,daily_suspended=False,auto_clean_pending=None,group=ns(members=[0,1]),
         exchange=lambda x:[x,dict(x,rank=1)],_checked_step_replies=lambda rows,binding:rows,
         fence=lambda:None,status=lambda:dict(failure=r.failure),audit=lambda:dict(owner=r.owner),
         runner=ns(execute_model=lambda sched:None),
         model=ns(compute_logits=lambda:torch.tensor([[1.,2.]])),
         _pin=lambda ob,k,fn,**kw:setattr(ob,k,fn),logits={})
    for key in ('native hccl_native kv_ledger acceptance_trace frame_evidence foundation_protocol '
                'module_contracts quant_contracts parameter_contracts logits_contracts vision_contracts '
                'rope_contracts sampling_contracts collective_contracts attention_contracts alias_contracts kv_backend_contracts').split():
        setattr(r,key,None)
    for key in ('method_pins hooks snapshots requests').split():setattr(r,key,[])
    for key in ('pending pending_origins trace_pending weight_trace_regions weight_trace_readers '
                'weight_pointers kv_pointers parents native_residuals native_fia_sources native_kv_writes').split():
        setattr(r,key,{})
    if failure:defer(r,'B3_FUSED_ROPE_CALL_OR_WRITER_JOIN_UNPROVEN')
    receipt=Runtime.clean(r,'failed-owner',1)
    assert r.owner is None and not r.daily_suspended and receipt['restored']
    # Simulate a completed valid single-row prepare and call the real V2 logits adapter.
    a=PreparedBatchAdapter.__new__(PreparedBatchAdapter)
    a.runtime=r;a.sampling=True;a.sampler_call=True;a.cached_rows={'request_ids':['req']}
    a.agree=lambda *args:None
    a.execute=lambda original:original
    bind_daily_control(r,a)
    r.runner.execute_model(ns(num_scheduled_tokens={'req':1}))
    r.model.compute_logits()
    return receipt['final']['failure'],r.daily_suspended,list(r.logits)

class TestAfterFailure(unittest.TestCase):
    def test_clean_control(self):
        self.assertEqual(simulate(False),(None,False,['req']))
    def test_reproduced(self):
        self.assertEqual(simulate(True),('B3_FUSED_ROPE_CALL_OR_WRITER_JOIN_UNPROVEN',True,[]))
if __name__=='__main__':unittest.main()

