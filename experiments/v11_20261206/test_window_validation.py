import copy
import unittest
from test_verified_control import Backend
from dcatpfi_tools.b3_validation_requests import ValidationRequests
from dcatpfi_tools.b3_window_validation import request_join, reference_from


class WindowBackend(Backend):
    def __init__(self):
        super().__init__()
        self.window_calibrations={};self.window_calibration_errors={};self.window_calibration_originals={}
        self.samples={};self.noisy=True;self.bad_restore=False;self.bad_rank=False
    def plan(self,name):
        return dict(timeout_seconds=1, manifest_sha256='manifest', recovery_check='window_three_baselines',
                    profile='text',endpoint='completion',request=dict(prompt='hi',max_tokens=1,seed=42,temperature=0))
    async def run(self,phase,plan,control):return await ValidationRequests.run(self,phase,plan,control)
    async def _run(self,phase,plan,control):
        if phase=='fault':self.fault_ran=True
        self.calls.append(phase)
        nll={'warmup':1.,'baseline-1':1.,'baseline-2':1.2,'baseline-3':.9,'fault':1.1,'restored':1.05}[phase] if self.noisy else 1.
        if self.bad_restore and phase=='restored':nll=2.
        rid='cmpl-probe-0';self.samples[rid]=nll
        return dict(nonfinite=False,output_sha256=str(nll),request_ids=[rid],phase=phase,
                    reference=[dict(choice_index=0,prompt=[1,2],tokens=[42])])
    async def rpc(self,action,payload):
        if action=='score':
            nll=self.samples[payload['request_id']]
            return [dict(rank=r,ok=True,value=dict(request_id=payload['request_id'],position=payload['position'],
                token_id=payload['token_id'],status='FINITE',logprob=-nll,logits_sha256=str(nll).ljust(64,'0'))) for r in self.members if not(self.bad_rank and r==1)]
        return await super().rpc(action,payload)


class WindowValidationTests(unittest.IsolatedAsyncioTestCase):
    async def test_fixed_warmup_three_rounds_cache_and_tolerance_clean(self):
        b=WindowBackend();c=b.control()
        result=await c.command('enable',dict(name='n0',owner='first'))
        self.assertEqual(result['exit_code'],0,result)
        self.assertTrue(result['verification']['effect']['effect_below_noise'])
        result=await c.command('clean',{})
        self.assertEqual(result['exit_code'],0,result);self.assertTrue(result['recovery_proven'])
        self.assertTrue(result['health_check']['tolerance_recovery']);self.assertFalse(result['health_check']['bitwise_proven'])
        self.assertEqual((await c.command('enable',dict(name='n0',owner='second')))['exit_code'],0)
        self.assertEqual(b.calls.count('warmup'),1)
        self.assertEqual([b.calls.count('baseline-'+str(i)) for i in (1,2,3)],[1,1,1])

    async def test_deterministic_stays_bitwise(self):
        b=WindowBackend();b.noisy=False;c=b.control()
        self.assertEqual((await c.command('enable',dict(name='n0',owner='o')))['exit_code'],0)
        r=await c.command('clean',{});self.assertTrue(r['health_check']['bitwise_proven'])
        self.assertEqual(r['health_check']['method'],'bitwise')

    async def test_output_range_or_internal_restore_failure_quarantines(self):
        for failure in ('bad_restore','cleanup_fails'):
            b=WindowBackend();c=b.control()
            self.assertEqual((await c.command('enable',dict(name='n0',owner='o')))['exit_code'],0)
            setattr(b,failure,True)
            result=await c.command('clean',{})
            self.assertEqual(result['exit_code'],5,result);self.assertTrue(c.gate.quarantined)

    async def test_missing_rank_before_write_refuses_without_resampling(self):
        b=WindowBackend();b.bad_rank=True;c=b.control()
        for _ in range(2):
            result=await c.command('enable',dict(name='n0',owner='o'))
            self.assertEqual(result['exit_code'],4,result);self.assertNotIn('enable',b.calls)
        self.assertEqual(b.calls.count('warmup'),1)
        self.assertTrue(result['verification']['calibration_attempts'])

    def test_choice_ids_and_prompt_token_requirements(self):
        ids=['cmpl-m2-id-7-abcdef12','cmpl-m2-id-0-12345678']
        self.assertEqual(request_join(dict(request_ids=ids),'completion'),{7:ids[0],0:ids[1]})
        with self.assertRaisesRegex(ValueError,'TOKEN_IDS'):
            reference_from(dict(choices=[dict(index=0)]),'completion')

if __name__=='__main__':unittest.main()
