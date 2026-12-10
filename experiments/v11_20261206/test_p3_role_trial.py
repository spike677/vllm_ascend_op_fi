import asyncio,copy,unittest
from test_verified_control import Backend
from dcatpfi_tools.b3_role_trial import position_results

class RoleBackend(Backend):
    def __init__(self):
        super().__init__();self.identity='one';self.value_changed=True
    def status(self,rank):
        result=super().status(rank)
        result['targets'][0]['effect']=[dict(changed_elements=int(self.value_changed))]
        result['consumer_operations']=[dict(operator='aten::mul',sites=['site'],numeric_consumer=self.consumer)]
        return result
    async def rpc(self,action,payload):
        if action=='role_bindings':
            self.calls.append(action)
            return [dict(rank=r,ok=True,value=dict(role='role',recipe_sha256='digest',boot_id=str(r),identity_sha256=self.identity,targets=[dict(site='site')])) for r in self.members]
        rows=await super().rpc(action,payload)
        if action=='bootstrap':
            for row in rows:
                for entry in row['value']['recipes'].values():entry['recipe']['scope']='role'
        return rows

class RoleTrialTests(unittest.IsolatedAsyncioTestCase):
    async def test_one_cohort_restores_and_cache_is_bound_to_live_identity(self):
        b=RoleBackend();c=b.control();p=dict(name='n0',role='role',owner='test')
        r=await c.command('trial_role',p)
        self.assertEqual(r['exit_code'],0,r);self.assertTrue(r['recovery_proven']);self.assertIsNone(b.owner)
        self.assertEqual(len(r['positions']),2);self.assertEqual(b.calls.count('fault'),1)
        self.assertFalse(c.gate.closing);self.assertFalse(b.measurement)
        cached=await c.command('trial_role',p);self.assertTrue(cached['cache_hit']);self.assertEqual(b.calls.count('fault'),1)
        b.identity='two';self.assertFalse((await c.command('trial_role',p))['cache_hit']);self.assertEqual(b.calls.count('fault'),2)
        self.assertEqual(len(c.role_trials),1)

    async def test_unread_position_and_unchanged_values_do_not_get_validated(self):
        for field in ('consumer','value_changed'):
            b=RoleBackend();setattr(b,field,False);c=b.control()
            r=await c.command('trial_role',dict(name='n0',role='role',owner='test'))
            self.assertEqual(r['exit_code'],4,r);self.assertTrue(r['recovery_proven']);self.assertIsNone(b.owner)
            self.assertFalse(c.role_trials);self.assertTrue(any(x['reason'] for x in r['positions']))
            self.assertTrue(all(x['operations'] for x in r['positions']))

    async def test_prewrite_rank_refusals_preserve_raw_result_without_fake_positions(self):
        for refused in ((0, 1), (1,)):
            b=RoleBackend();original=b.rpc
            async def rpc(action,payload):
                if action=='enable':
                    b.calls.append(action)
                    return [dict(rank=r,ok=False,code='PREWRITE_TEST_REFUSAL',audit=b.audit()) if r in refused
                        else dict(rank=r,ok=True,value=b.status(r)) for r in b.members]
                if action=='rollback_if_owner':
                    b.calls.append(action)
                    return [dict(rank=r,ok=True,value=dict(unchanged=True,recovery_required=False,audit=b.audit())) for r in b.members]
                return await original(action,payload)
            b.rpc=rpc;c=b.control()
            result=await c.command('trial_role',dict(name='n0',role='role',owner='test'))
            self.assertEqual(result['exit_code'],4,result)
            self.assertEqual(result['positions'],[])
            self.assertEqual([r['rank'] for r in result['ranks'] if not r['ok']],list(refused))
            self.assertTrue(all(r['code']=='PREWRITE_TEST_REFUSAL' for r in result['ranks'] if not r['ok']))
            self.assertNotIn('fault',b.calls);self.assertNotIn('clean',b.calls)
            self.assertIn('rollback_if_owner',b.calls)
            self.assertIsNone(b.owner);self.assertFalse(b.measurement);self.assertFalse(c.gate.closing)
            self.assertFalse(c.role_trials);self.assertFalse(result['cache_hit'])

    async def test_foreign_scope_does_not_inject(self):
        b=RoleBackend();c=b.control();r=await c.command('trial_role',dict(name='n0',role='wrong',owner='test'))
        self.assertEqual(r['exit_code'],4);self.assertNotIn('enable',b.calls)

    async def test_cleanup_failure_isolates_without_cache(self):
        b=RoleBackend();b.cleanup_fails=True;c=b.control()
        r=await c.command('trial_role',dict(name='n0',role='role',owner='test'))
        self.assertEqual(r['exit_code'],5,r);self.assertTrue(r['recovery_required']);self.assertFalse(c.role_trials)

    async def test_missing_rank_fails_before_inject(self):
        b=RoleBackend();original=b.rpc
        async def rpc(action,payload):
            rows=await original(action,payload)
            return rows[:1] if action=='role_bindings' else rows
        b.rpc=rpc;c=b.control();r=await c.command('trial_role',dict(name='n0',role='role',owner='test'))
        self.assertEqual(r['exit_code'],4);self.assertNotIn('enable',b.calls)

class PositionTests(unittest.TestCase):
    def test_kv_uses_complete_read_and_restore_ledger_not_equal_call_counts(self):
        proof=dict(site='key',request_id='request',generation='g',bytes=16,
            consumer_reads=3,boundary='ACTUAL_ENGINE_BEFORE_FREE',before_sha256='a'*64,restored_sha256='a'*64)
        status=dict(targets=[dict(name='key',applied=4,consumed=3,failed=0,effect=[dict(changed_elements=1)])],
            requests=['request'],kv_restore_proofs=[dict(proof) for _ in range(4)],kv_proof_records_total=4,kv_proof_records_dropped=0)
        def review(s,kind='kv'):
            return position_results([dict(rank=0,ok=True,value=s)],(0,),kind=kind,recovery_proven=True)[0]
        self.assertEqual(review(status)['binding_progress'],'validated')
        self.assertEqual(review(status,'transient')['reason'],'READ_NOT_CONFIRMED')
        for field,value in [('consumer_reads',0),('restored_sha256','b'*64),('request_id','foreign'),('generation','other'),('boundary','guessed')]:
            bad=copy.deepcopy(status);bad['kv_restore_proofs'][0][field]=value
            self.assertEqual(review(bad)['reason'],'READ_NOT_CONFIRMED',field)
        for change in ('missing','dropped','unread','empty_effect'):
            bad=copy.deepcopy(status)
            if change=='missing':bad['kv_restore_proofs'].pop()
            if change=='dropped':bad['kv_proof_records_dropped']=1
            if change=='unread':bad['targets'][0]['consumed']=0
            if change=='empty_effect':bad['targets'][0]['effect']=[]
            self.assertNotEqual(review(bad)['binding_progress'],'validated',change)

    def test_vocab_nonowner_is_explicit_not_fake_write_or_fake_change(self):
        status=dict(targets=[dict(name='head',applied=0,consumed=1,failed=0,effect=[])],
                    vocabulary_guards={'head':'TARGET_VOCAB_ROWS_OWNED_BY_OTHER_RANK'})
        row=position_results([dict(rank=0,ok=True,value=status)],(0,),kind='weight',recovery_proven=True)[0]
        self.assertEqual(row['binding_progress'],'validated');self.assertTrue(row['guarded_nonowner'])
        self.assertFalse(row['value_changed']);self.assertEqual(row['applied'],0)
        status['vocabulary_guards']={}
        self.assertEqual(position_results([dict(rank=0,ok=True,value=status)],(0,),kind='weight',recovery_proven=True)[0]['reason'],'ENTRY_NOT_REACHED')

class RealConsumptionTests(unittest.TestCase):
    def test_live_function_identity_invalidates_role_cache_key(self):
        from test_runtime_candidate import RuntimeCandidateTests
        r=RuntimeCandidateTests().make(members=(0,1))
        name='b3.row18.norm_output';first=r.role_bindings(name)
        self.assertEqual(first['identity_sha256'],r.role_bindings(name)['identity_sha256'])
        r.model.layers[0].input_layernorm.forward=lambda x:x
        self.assertNotEqual(first['identity_sha256'],r.role_bindings(name)['identity_sha256'])

    def test_all_role_sites_one_model_step_and_real_read_diagnostics(self):
        import types,torch
        from test_runtime_candidate import RuntimeCandidateTests
        values=[]
        for rank in (0,1):
            r=RuntimeCandidateTests().make(members=(0,1),local=rank)
            scheduler=types.SimpleNamespace(num_scheduled_tokens={'cmpl-probe-0':1})
            before=r.runner.execute_model(scheduler).clone();r.measurement=True
            identities=r.role_bindings('b3.row18.norm_output')
            r.enable('b3.row18.norm_output','trial',1)
            r.runner.execute_model(scheduler)
            status=r.status();self.assertEqual(len(status['targets']),4)
            self.assertTrue(all(t['applied']==t['consumed']==1 and t['failed']==0 for t in status['targets']))
            self.assertEqual(len(identities['targets']),4)
            r.clean('trial',1)
            self.assertTrue(torch.equal(before,r.runner.execute_model(scheduler)))
            self.assertEqual(r.audit()['active_hooks'],0)
            values.append(dict(rank=rank,ok=True,value=status))
        positions=position_results(values,(0,1),kind='transient',recovery_proven=True)
        self.assertEqual(len(positions),8)
        self.assertTrue(all(p['binding_progress']=='validated' and p['operations'] for p in positions))

if __name__=='__main__':unittest.main()
