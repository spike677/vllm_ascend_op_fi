import unittest
from types import SimpleNamespace as NS
from dcatpfi_tools.b3_request_state_recovery import for_engine


class HostRecoveryTests(unittest.IsolatedAsyncioTestCase):
    def setup_case(self):
        calls=[]
        class Engine:
            reset_result=True
            async def reset_prefix_cache(self,**kwargs):
                calls.append(('prefix',kwargs));return self.reset_result
            async def reset_encoder_cache(self):calls.append(('encoder',{}))
        engine=Engine();members=(2,4,6,8)
        async def rpc(action,payload):
            calls.append((action,payload.copy()))
            if action=='audit':
                val=dict(owner=None,recovery_required=False,**{k:0 for k in
                    ('active_hooks','kv_leases','method_pins','snapshots','native_regions','hccl_state','hccl_buffer_bytes','pending')})
                return [dict(rank=r,ok=True,value=val) for r in members]
            if payload['phase']=='prepare':
                return [dict(rank=r,ok=True,value=dict(prepared=True,boot_id=str(r),token='token'+str(r))) for r in members]
            return [dict(rank=r,ok=True,value=dict(request_state_resolved=True,evidence='CPU_TEST')) for r in members]
        control=NS(gate=NS(closing=True,inflight=0),active=None,members=members,bounded_rpc=rpc,
            catalogue=[dict(rank=r,value=dict(boot_id=str(r))) for r in members])
        return engine,control,calls
    async def test_prepare_all_before_commit_and_preserve_visual_reset(self):
        engine,c,calls=self.setup_case()
        r=await for_engine(engine)(dict(profile='vision'),c)
        self.assertEqual(r['mode'],'STATE_RESET')
        self.assertEqual([p['phase'] for a,p in calls if a=='request_state_reset'],['prepare','commit'])
        self.assertIn(('encoder',{}),calls)
        self.assertEqual([x['rank'] for x in r['workers']],[2,4,6,8])
    async def test_unknown_prefix_failure_not_retried_or_committed(self):
        engine,c,calls=self.setup_case();engine.reset_result=False
        with self.assertRaisesRegex(RuntimeError,'REBUILD'):
            await for_engine(engine)(dict(profile='text'),c)
        self.assertEqual(len([a for a,p in calls if a=='prefix']),1)
        self.assertNotIn('request_state_reset',[a for a,p in calls])
    async def test_missing_prepare_stops_all_writes(self):
        engine,c,calls=self.setup_case();original=c.bounded_rpc
        async def rpc(action,payload):
            rows=await original(action,payload)
            return rows[:-1] if action=='request_state_reset' else rows
        c.bounded_rpc=rpc
        with self.assertRaises(ValueError):await for_engine(engine)(dict(profile='text'),c)
        self.assertEqual([p['phase'] for a,p in calls if a=='request_state_reset'],['prepare'])
