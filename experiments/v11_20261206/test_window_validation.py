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
    def control(self):
        from dcatpfi_tools.b3_verified_control import VerifiedControl
        async def reset(plan,control):
            return dict(mode='STATE_RESET',workers=[dict(rank=r,ok=True,value=dict(
                request_state_resolved=True,evidence='CPU_BACKEND_ONLY')) for r in self.members])
        return VerifiedControl(self.rpc,self.pause,self.resume,members=self.members,validation=self,state_recovery=reset)
    def plan(self,name):
        return dict(timeout_seconds=1, manifest_sha256='manifest', recovery_check='engineering_observed_clean',
                    profile='text',endpoint='completion',request=dict(prompt='hi',max_tokens=1,seed=42,temperature=0))
    async def run(self,phase,plan,control):return await ValidationRequests.run(self,phase,plan,control)
    async def _run(self,phase,plan,control):
        if phase=='fault':self.fault_ran=True
        self.calls.append(phase)
        nll={'warmup':1.,'baseline-1':1.,'baseline-2':1.2,'baseline-3':.9,'fault':1.1,'restored':1.05}[phase] if self.noisy else 1.
        if self.bad_restore and phase=='restored':nll=2.
        rid='cmpl-probe-0' if phase=='fault' else 'cmpl-'+phase+'-'+str(len(self.calls))+'-0';self.samples[rid]=nll
        return dict(nonfinite=False,output_sha256=str(nll).ljust(64,'0'),request_ids=[rid],phase=phase,
                    output=dict(logits=[dict(rank=r) for r in self.members if not(self.bad_rank and r==1)]),
                    reference=[dict(choice_index=0,prompt=[1,2],tokens=[42])])
    async def rpc(self,action,payload):
        if action=='score':
            nll=self.samples[payload['request_id']]
            return [dict(rank=r,ok=True,value=dict(request_id=payload['request_id'],position=payload['position'],
                token_id=payload['token_id'],status='FINITE',logprob=-nll,logits_sha256=str(nll).ljust(64,'0'))) for r in self.members if not(self.bad_rank and r==1)]
        if action=='role_bindings':
            return [dict(rank=r,ok=True,value=dict(boot_id=str(r),recipe_sha256='digest',
                role='test.role',targets=['site'],identity_sha256='identity')) for r in self.members]
        rows=await super().rpc(action,payload)
        if action=='bootstrap':
            for r in rows:
                for item in r['value']['recipes'].values():item['recipe']['scope']='test.role'
        return rows


class WindowValidationTests(unittest.IsolatedAsyncioTestCase):
    async def test_independent_clean_observations_no_nll_gate(self):
        b=WindowBackend();b.bad_restore=True;c=b.control()
        result=await c.command('enable',dict(name='n0',owner='first'))
        self.assertEqual(result['exit_code'],0,result)
        self.assertTrue(result['verification']['effect']['output_changed'])
        result=await c.command('clean',{})
        self.assertEqual(result['exit_code'],0,result);self.assertTrue(result['recovery_proven'])
        self.assertEqual(result['health_check']['method'],'observed_fluctuation_function_check');self.assertFalse(result['health_check']['bitwise_proven'])
        self.assertEqual((await c.command('enable',dict(name='n0',owner='second')))['exit_code'],0)
        self.assertEqual(b.calls.count('warmup'),1)
        self.assertEqual([b.calls.count('baseline-'+str(i)) for i in (1,2,3)],[1,1,1])

    async def test_b8_observations_release_measurement_only_between_requests(self):
        b=WindowBackend();original_rpc=b.rpc;original_run=b._run
        b.retained=0;b.completed_hashes=[]
        async def rpc(action,payload):
            if action=='measurement':b.retained=0
            return await original_rpc(action,payload)
        async def run(phase,plan,control):
            # A B8 round fits; two retained rounds do not. The production cap
            # remains unchanged and no missing/full-logits check is bypassed.
            if b.retained:raise ValueError('B3_MEASUREMENT_32MIB_BUDGET')
            b.retained=1
            value=await original_run(phase,plan,control)
            b.completed_hashes.append(value['output_sha256'])
            return value
        b.rpc=rpc;b._run=run;c=b.control()
        r=await c.command('enable',dict(name='n0',owner='b8'))
        self.assertEqual(r['exit_code'],0,r)
        envelope=r['verification']['calibration']
        self.assertEqual([x['output_sha256'] for x in envelope['baselines']],b.completed_hashes[1:4])
        self.assertEqual((await c.command('clean',{}))['exit_code'],0)
        self.assertEqual(len(b.completed_hashes),6)

    async def test_deterministic_stays_bitwise(self):
        b=WindowBackend();b.noisy=False;c=b.control()
        self.assertEqual((await c.command('enable',dict(name='n0',owner='o')))['exit_code'],0)
        r=await c.command('clean',{});self.assertTrue(r['health_check']['bitwise_proven'])
        self.assertEqual(r['health_check']['method'],'bitwise')

    async def test_internal_restore_failure_quarantines(self):
        for failure in ('cleanup_fails',):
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

    async def test_four_noncontiguous_workers_bind_before_arm(self):
        b=WindowBackend();b.members=(2,4,6,8);c=b.control()
        result=await c.command('enable',dict(name='n0',owner='nworker'))
        self.assertEqual(result['exit_code'],0,result)
        self.assertEqual(c.worker_receipts['role_bindings']['expected_workers'],[2,4,6,8])
        self.assertTrue(c.worker_receipts['role_bindings']['complete'])
        self.assertEqual((await c.command('clean',{}))['exit_code'],0)

    async def test_one_missing_binding_blocks_arm(self):
        b=WindowBackend();b.members=(2,4,6,8);original=b.rpc
        async def rpc(action,payload):
            rows=await original(action,payload)
            return rows[:-1] if action=='role_bindings' else rows
        b.rpc=rpc;c=b.control()
        result=await c.command('enable',dict(name='n0',owner='nworker'))
        self.assertEqual(result['exit_code'],4,result)
        self.assertNotIn('enable',b.calls)
        self.assertEqual(c.worker_receipts['role_bindings']['missing_workers'],[8])

    async def test_unreviewed_state_cleanup_never_arms(self):
        b=WindowBackend();c=b.control();c.state_recovery=None
        r=await c.command('enable',dict(name='n0',owner='o'))
        self.assertEqual(r['exit_code'],4);self.assertNotIn('enable',b.calls)
        self.assertEqual(r['code'],'P3_REVIEWED_STATE_RECOVERY_ADAPTER_REQUIRED')

    async def test_partial_state_cleanup_does_not_pass_on_normal_output(self):
        b=WindowBackend();c=b.control()
        self.assertEqual((await c.command('enable',dict(name='n0',owner='o')))['exit_code'],0)
        async def partial(plan,control):return dict(mode='STATE_RESET',workers=[])
        c.state_recovery=partial
        r=await c.command('clean',{})
        self.assertEqual(r['exit_code'],5);self.assertTrue(r['recovery_required'])

    def test_choice_ids_and_prompt_token_requirements(self):
        ids=['cmpl-m2-id-7-abcdef12','cmpl-m2-id-0-12345678']
        self.assertEqual(request_join(dict(request_ids=ids),'completion'),{7:ids[0],0:ids[1]})
        with self.assertRaisesRegex(ValueError,'TOKEN_IDS'):
            reference_from(dict(choices=[dict(index=0)]),'completion')

if __name__=='__main__':unittest.main()
