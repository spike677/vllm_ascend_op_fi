import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from demoncat.runtime.vllm_ascend.worker_extension.v11_kv_release import ContractBarrier
from fault_injection.b3.kv_release_contract_monitor import KVReleaseMonitor


class Manager:
    def __init__(self,trace):self.trace=trace;self.block=NS(block_id=4,ref_cnt=1,is_null=False);self.fail=False
    def get_blocks(self,rid):return NS(blocks=([self.block],))
    def free(self,request):
        if self.fail:raise RuntimeError('allocator failed')
        self.trace.append('free')
    def pop_blocks_for_free(self,request):self.trace.append('pop');return [self.block]


class Executor:
    def __init__(self,trace):self.trace=trace
    def execute_model(self,output):self.trace.append('execute');return 7


def step():pass
def free_request():pass


class EngineReleaseTests(unittest.TestCase):
    def setUp(self):
        p=patch.dict(os.environ,{'DCAT_V11_HOST_ATTESTATION_KEY':'cd'*32});p.start();self.addCleanup(p.stop)

    def fixture(self,members):
        trace=[];request=NS(request_id='actual')
        engine=NS(async_scheduling=False,batch_queue=None,step=step,
            vllm_config=NS(cache_config=NS(enable_prefix_caching=False),kv_transfer_config=None,ec_transfer_config=None,
                speculative_config=None,parallel_config=NS(pipeline_parallel_size=1)),
            scheduler=NS(requests={'actual':request},kv_cache_manager=Manager(trace),_free_request_blocks=free_request),model_executor=Executor(trace))
        monitors={r:KVReleaseMonitor(r,members,'boot-'+str(r),lambda s:None) for r in members}
        for m in monitors.values():m.begin()
        self.refuse=None
        def notify(action,payload):
            trace.append(action);packet=barrier.packet(action,payload);rows=[]
            for rank,m in monitors.items():
                body=m.receive(action,packet)
                if action=='after_free':rows.append(dict(rank=rank,observed=True,engine_ordinal=m.ordinal));continue
                ack=dict(rank=rank,sequence=body['sequence'],request_id=body['request_id'],request_generation=body['request_generation'],
                    acknowledged=True,device_readers_complete=action=='before_free',bytes_restored=action=='before_free',request_leases=0)
                if action=='before_free' and rank==self.refuse:ack['bytes_restored']=False
                rows.append(m.acknowledged(action,body,ack))
            return rows
        barrier=ContractBarrier(engine,notify=notify,world_size=len(members),group_ids=(0,),source_check=lambda e:{'fixture':True})
        barrier.members=members;barrier.install()
        return engine,barrier,monitors,request,trace

    def test_tp1_tp4_tp8_restore_ack_before_allocator_receipt(self):
        for members in ((4,),(1,3,5,7),tuple(range(8,16))):
            engine,barrier,monitors,request,trace=self.fixture(members)
            engine.model_executor.execute_model(NS(num_scheduled_tokens={'actual':1}))
            engine.scheduler.kv_cache_manager.free(request)
            self.assertEqual(trace,['before_execute','execute','before_free','free','after_free'])
            self.assertTrue(all(m.stop()['events'][-1]['kind']=='release_complete' for m in monitors.values()))
            self.assertFalse(barrier.sent);self.assertFalse(barrier.free_receipts);barrier.close()

    def test_single_rank_restore_refusal_never_calls_allocator(self):
        engine,barrier,monitors,request,trace=self.fixture((1,3,5,7));self.refuse=5
        engine.model_executor.execute_model(NS(num_scheduled_tokens={'actual':1}))
        with self.assertRaisesRegex(ValueError,'RECOVERY_UNPROVEN'):engine.scheduler.kv_cache_manager.free(request)
        self.assertNotIn('free',trace);self.assertNotIn('after_free',trace);self.assertTrue(barrier.tickets)

    def test_failed_allocator_never_produces_completion_receipt(self):
        engine,barrier,monitors,request,trace=self.fixture((0,1))
        engine.model_executor.execute_model(NS(num_scheduled_tokens={'actual':1}));engine.scheduler.kv_cache_manager.fail=True
        with self.assertRaisesRegex(RuntimeError,'allocator failed'):engine.scheduler.kv_cache_manager.free(request)
        self.assertNotIn('after_free',trace);self.assertTrue(barrier.tickets)
        self.assertTrue(all(m.tickets for m in monitors.values()))

    def test_abort_pop_uses_same_restoration_and_receipt_order(self):
        engine,barrier,monitors,request,trace=self.fixture((0,1))
        engine.model_executor.execute_model(NS(num_scheduled_tokens={'actual':1}))
        self.assertEqual(len(engine.scheduler.kv_cache_manager.pop_blocks_for_free(request)),1)
        self.assertEqual(trace[-3:],['before_free','pop','after_free']);barrier.close()

    def test_replaced_owned_wrapper_refuses_before_any_executor_call(self):
        engine,barrier,monitors,request,trace=self.fixture((0,1))
        engine.scheduler.kv_cache_manager.free=lambda request:None
        with self.assertRaisesRegex(ValueError,'WRAPPER_OWNER_CHANGED'):
            engine.model_executor.execute_model(NS(num_scheduled_tokens={'actual':1}))
        self.assertNotIn('execute',trace);self.assertNotIn('free',trace)

    def test_actual_function_code_change_is_refused_before_execution(self):
        engine,barrier,monitors,request,trace=self.fixture((0,1))
        original=step.__code__
        try:
            step.__code__=free_request.__code__
            with self.assertRaisesRegex(ValueError,'LIVE_SOURCE_CHANGED'):
                engine.model_executor.execute_model(NS(num_scheduled_tokens={'actual':1}))
        finally:step.__code__=original
        self.assertNotIn('execute',trace)


if __name__=='__main__':unittest.main()
