import unittest
from fault_injection.failure_boundary import (BoundaryState, InferenceGate, invoke,
    operator_call, pre_hook, post_hook, settle_group)


def fail(*args, **kwargs):
    raise ValueError('evidence missing')


def restored(rows):
    return [dict(rank=r['rank'],owner=r['owner'],generation=r['generation'],
        drained=True,bytes_restored=True,resources_zero=True,canary_exact=True) for r in rows]


class FailureBoundary(unittest.TestCase):
    def states(self):
        return [BoundaryState('owner',1,r,writes_accounted=True) for r in range(2)]

    def test_one_rank_prewrite_failure_keeps_inputs_and_uniform_A(self):
        states=self.states();args=(object(),)
        self.assertIsNone(pre_hook(fail,state=states[1])(object(),args))
        rows=settle_group(states,restored)
        self.assertEqual([r['classification'] for r in rows],['A','A'])
        self.assertTrue(all(r['inference_allowed'] for r in rows))
        self.assertIsNone(rows[0]['failure'])
        self.assertEqual(rows[1]['failure']['message'],'evidence missing')

    def test_written_post_failure_B_only_after_all_recovery_proofs(self):
        states=self.states();out=object()
        states[0].begin_write('region');states[0].complete_write('region')
        self.assertIs(post_hook(fail,state=states[0])(object(),(),out),out)
        self.assertEqual(states[0].classification,'RECOVERY_PENDING')
        rows=settle_group(states,restored)
        self.assertEqual([r['classification'] for r in rows],['B','B'])
        self.assertTrue(all(r['recovery']['item_status']=='FAILED' for r in rows))

    def test_submitted_write_is_not_unwritten_and_missing_proof_C(self):
        states=self.states();states[1].begin_write('copy')
        invoke(fail,boundary='post_hook',fallback=None,state=states[1])
        rows=settle_group(states,lambda r:[dict(p,canary_exact=False) for p in restored(r)])
        self.assertEqual([r['classification'] for r in rows],['C','C'])
        gate=InferenceGate();gate.update(rows)
        self.assertEqual(gate.status()['http_status'],503)
        with self.assertRaisesRegex(RuntimeError,'INFERENCE_REFUSED'):gate.require_inference()
        with self.assertRaisesRegex(RuntimeError,'ENABLE_REFUSED'):gate.require_enable()

    def test_operator_post_failure_returns_actual_result_exactly_once(self):
        state=self.states()[0];calls=[];out=object()
        def original(x):calls.append(x);return out
        def adapter(call,x):call(x);raise ValueError('after call')
        self.assertIs(operator_call(adapter,original,7,state=state),out)
        self.assertEqual(calls,[7])

    def test_unknown_return_or_collective_propagates_and_C(self):
        for boundary in ('operator','collective'):
            state=self.states()[0]
            def adapter(call):
                if boundary=='collective':call()
                raise ValueError('unsafe')
            with self.assertRaisesRegex(ValueError,'unsafe'):
                operator_call(adapter,lambda:42,state=state,boundary=boundary)
            self.assertEqual(state.classification,'C')

    def test_first_failure_and_unproven_ledger_are_not_overwritten(self):
        state=BoundaryState('owner',1,0)
        invoke(fail,boundary='post_hook',fallback=1,state=state)
        invoke(lambda:1/0,boundary='post_hook',fallback=1,state=state)
        self.assertEqual(state.first_failure['message'],'evidence missing')
        self.assertEqual(state.classification,'RECOVERY_PENDING')

    def test_foreign_owner_or_missing_rank_cannot_settle(self):
        states=self.states();states[1].owner='foreign'
        with self.assertRaisesRegex(ValueError,'OWNER'):settle_group(states,restored)
        with self.assertRaisesRegex(ValueError,'ALL_RANKS'):settle_group([states[1]],restored)

    def test_rank_local_native_owners_require_pinned_identities(self):
        states=self.states();states[1].owner='rank1-native-owner'
        identities={s.rank:(s.owner,s.generation) for s in states}
        invoke(fail,boundary='post_hook',fallback=1,state=states[1])
        rows=settle_group(states,restored,expected_identities=identities)
        self.assertEqual([r['classification'] for r in rows],['A','A'])
        states[1].owner='replacement'
        with self.assertRaisesRegex(ValueError,'OWNER'):
            settle_group(states,restored,expected_identities=identities)

    def test_readiness_without_evidence_is_closed(self):
        gate=InferenceGate();self.assertEqual(gate.status()['http_status'],503)
        with self.assertRaisesRegex(ValueError,'EXPLICIT'):
            gate.update([dict(rank=0)])


class RealHooks(unittest.TestCase):
    def test_hook_context_captures_real_copy_and_blocks_later_mutation(self):
        import torch
        from fault_injection.engines.region_lease import RegionLeases
        state=BoundaryState('owner',1,0,writes_accounted=True)
        tensor=torch.tensor([1.0]);objects=[]
        def hook(module,args,out):
            leases=RegionLeases('owner',1,stream=lambda:0,complete=lambda s:None)
            token=leases.acquire(tensor);objects.append((leases,token))
            leases.write(token,torch.tensor([2.0]))
            raise ValueError('post copy proof unavailable')
        post_hook(hook,state=state)(None,(),tensor)
        self.assertEqual(list(state.writes.values()),['COMPLETED'])
        self.assertEqual(state.classification,'RECOVERY_PENDING')
        leases=objects[0][0];other=torch.tensor([3.0]);token=leases.acquire(other)
        with self.assertRaisesRegex(RuntimeError,'REFUSES_NEW_WRITE'):
            leases.write(token,torch.tensor([4.0]))
        self.assertEqual(other.item(),3.0)

    def test_native_submission_recorded_before_failing_c_call(self):
        from fault_injection.engines.native_regions import NativeRegions
        state=BoundaryState('owner',1,0,writes_accounted=True)
        native=object.__new__(NativeRegions)
        native.owner_text='owner';native.owner=1;native.generation=1;native._failure_state=state
        row=dict(applied=False,handle=5)
        native._get=lambda token:row;native._unmodified=lambda r:None
        native._call=lambda *a:(_ for _ in ()).throw(RuntimeError('device write failed'))
        with self.assertRaisesRegex(RuntimeError,'device write failed'):native.apply(1,0,[0])
        self.assertTrue(row['applied']);self.assertEqual(list(state.writes.values()),['SUBMITTED'])

    def test_new_hook_only_legal_output_and_handle_cleanup(self):
        import torch
        from fault_injection.failure_boundary import HookBoundarySet
        module=torch.nn.Identity();seen=[]
        old=module.register_forward_hook(lambda m,a,o:seen.append('old'))
        state=BoundaryState('owner',1,0,writes_accounted=True)
        scope=HookBoundarySet(module,state)
        handle=module.register_forward_hook(fail)
        scope.protect()
        value=torch.tensor([2.0]);self.assertIs(module(value),value)
        self.assertEqual(seen,['old']);self.assertEqual(state.classification,'A')
        handle.remove();self.assertEqual(len(module._forward_hooks),1)
        old.remove()

    def test_device_write_submission_survives_failed_completion(self):
        import torch
        from fault_injection.engines.region_lease import RegionLeases
        state=BoundaryState('owner',1,0,writes_accounted=True)
        calls=[]
        def complete(stream):
            calls.append(1)
            if len(calls)==2:raise RuntimeError('synchronize failed')
        leases=RegionLeases('owner',1,stream=lambda:0,complete=complete)
        tensor=torch.tensor([1.0]);token=leases.acquire(tensor)
        with state.active(), self.assertRaisesRegex(RuntimeError,'synchronize failed'):
            leases.write(token,torch.tensor([2.0]))
        self.assertEqual(list(state.writes.values()),['SUBMITTED'])
        self.assertEqual(tensor.item(),2.0)
