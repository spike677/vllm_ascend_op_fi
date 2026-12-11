import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
from dcatpfi_tools.b3_request_state_recovery import prefix_for_engine
from dcatpfi_tools.b3_validation_requests import ValidationRequests
from test_verified_control import Backend


class Tests(unittest.IsolatedAsyncioTestCase):
    async def test_drain_before_reset_no_running_request_abort(self):
        events=[]
        async def drain():events.append('drain')
        async def reset(**kwargs):events.append(kwargs);return True
        control=NS(gate=NS(closing=True,inflight=0),quiesce=drain)
        result=await prefix_for_engine(NS(reset_prefix_cache=reset))(control)
        self.assertEqual(events,['drain',dict(reset_running_requests=False,reset_connector=True)])
        self.assertTrue(result['prefix_cache_reset'])
        control.gate.inflight=1
        with self.assertRaisesRegex(RuntimeError,'EXCLUSIVE'):await prefix_for_engine(NS(reset_prefix_cache=reset))(control)
        self.assertEqual(len(events),2)

    async def test_unknown_reset_and_foreign_pause_are_not_retried(self):
        for other in (False,True):
            b=Backend();c=b.control();b.other_pause=other;calls=[]
            async def reset(**kwargs):calls.append(kwargs);return False
            c.prefix_reset=prefix_for_engine(NS(reset_prefix_cache=reset))
            async with c.gate.control():
                with self.assertRaises(RuntimeError):await c.reset_validation_prefix()
            self.assertTrue(c.gate.quarantined)
            self.assertEqual(len(calls),0 if other else 1)
            if other:self.assertEqual(b.resumes,0)

    async def test_validation_cold_request_is_after_prefix_reset(self):
        b=Backend();b.members=(2,4,6,8);c=b.control();events=[]
        async def reset(control):events.append('reset');return dict(prefix_cache_reset=True)
        c.prefix_reset=reset
        async def invoke(data,chat,control):
            events.append('request')
            return {},[dict(rank=r,ok=True,value=dict(requests={'r':[]})) for r in b.members]
        validation=NS(invoke=invoke)
        plan=dict(request={'prompt':'hello'},endpoint='completion',profile='text')
        with patch('dcatpfi_tools.b3_validation_requests.output_fingerprint',return_value=dict(sha256='x',result={})):
            async with c.gate.control():await ValidationRequests._run(validation,'baseline',plan,c)
        self.assertEqual(events,['reset','request'])

    async def test_prefix_enabled_bitwise_clean_requires_all_worker_state_reset(self):
        for missing in (False,True):
            b=Backend();b.members=(2,4,6,8);c=b.control();calls=[]
            async def reset(control):return dict(prefix_cache_reset=True)
            async def state(plan,control):
                calls.append(b.owner)
                rows=[dict(rank=r,ok=True,value=dict(request_state_resolved=True,evidence='test')) for r in b.members]
                return dict(mode='STATE_RESET',workers=rows[:-1] if missing else rows)
            c.prefix_reset=reset;c.state_recovery=state
            result=await c.command('enable',dict(name='n0',owner='test'))
            self.assertEqual(result['exit_code'],0,result)
            result=await c.command('clean',{})
            self.assertEqual(calls,[None])
            self.assertEqual(result['exit_code'],5 if missing else 0,result)
            self.assertEqual(c.gate.quarantined,missing)

    async def test_prefix_without_state_adapter_refuses_before_enable(self):
        b=Backend();c=b.control()
        async def reset(control):return dict(prefix_cache_reset=True)
        c.prefix_reset=reset
        result=await c.command('enable',dict(name='n0'))
        self.assertEqual(result['exit_code'],4)
        self.assertNotIn('enable',b.calls)

if __name__=='__main__':unittest.main()
