"""Daily inject with bounded internal requests, proof, and standard cleanup.

The request callback uses the serving object directly under the held ingress
gate. It must never send an HTTP request through the gated public endpoint.
"""
import asyncio
import time
from .b3_control import Control, checked, OtherControllerPaused
from .b3_inject_proof import ProofRejected, proof, clean_audit, by_rank


class VerifiedControl(Control):
    def __init__(self, *args, validation, state_recovery=None, prefix_reset=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.validation = validation
        self.state_recovery = state_recovery
        self.prefix_reset = prefix_reset
        self.recovery_context = None
        self.role_trials = {}
        self.worker_receipts = {}

    async def bounded_rpc(self, action, payload):
        from .b3_worker_receipts import summarize
        try:
            rows=await asyncio.wait_for(self.rpc(action,payload),20)
        except Exception:
            self.worker_receipts[action]=summarize([],self.members,phase=action)
            raise
        self.worker_receipts[action]=summarize(rows,self.members,phase=action)
        return rows

    async def set_measurement(self, enabled):
        rows = await self.bounded_rpc('measurement', dict(enabled=enabled))
        if not checked(rows, self.members):
            raise RuntimeError('M2_MEASUREMENT_CONTROL_FAILED')

    async def isolate(self, reason, started):
        self.gate.quarantined = True
        try:
            await asyncio.wait_for(self.rpc('quarantine', dict(reason=reason)), 10)
        except Exception:
            pass
        return dict(exit_code=5, code=reason, recovery_required=True,
            scheduler_paused=self.owned_pause, next_action='restart_dedicated_service',
            worker_receipts=dict(self.worker_receipts),recovery_mode='UNRECOVERED',
            elapsed_seconds=time.monotonic() - started)

    async def quiesce(self):
        # Also drain an internal request whose response timed out. A successful
        # coroutine cancellation alone does not prove the engine has stopped.
        if not self.owned_pause:
            await asyncio.wait_for(self.pause(), 20)
            self.owned_pause = True
        await asyncio.wait_for(self.resume(), 20)
        self.owned_pause = False

    async def pages(self):
        collected = {rank: [] for rank in self.members}
        cursor = 0
        while cursor < 256:
            rows = by_rank(await self.bounded_rpc('frames', dict(cursor=cursor, limit=32)), self.members)
            next_cursors = set()
            for rank, value in rows.items():
                if value.get('complete') is not True or value.get('dropped') != 0:
                    raise ProofRejected('M2_FRAME_LOG_INCOMPLETE')
                if value.get('count_columns') != ['applied', 'consumed', 'failed']:
                    raise ProofRejected('M2_FRAME_COUNT_COLUMNS_CHANGED')
                collected[rank].extend(value['frames'])
                next_cursors.add(value['next_cursor'])
            if len(next_cursors) != 1:
                raise ProofRejected('M2_FRAME_RANK_PAGINATION_MISMATCH')
            following = next(iter(next_cursors))
            if following is None:
                return [dict(rank=r, ok=True, value=dict(frames=collected[r], complete=True,
                    dropped=0, count_columns=['applied', 'consumed', 'failed'])) for r in self.members]
            if type(following) is not int or following <= cursor:
                raise ProofRejected('M2_FRAME_CURSOR_INVALID')
            cursor = following
        raise ProofRejected('M2_FRAME_BUDGET_EXCEEDED')

    async def command(self, action, payload=None):
        if action=='trial_role':
            from .b3_role_trial import trial_role
            return await trial_role(self,payload or {})
        if action=='inspect' and self.mode=='daily':
            result=await super().command(action,payload)
            if result.get('exit_code')==0:
                try:result['recovery_check']=self.validation.plan((payload or {})['name']).get('recovery_check','bitwise')
                except (ValueError,KeyError):result['measurement_policy_unavailable']=True
            return result
        if action == 'clean' and self.mode == 'daily' and self.recovery_context is not None:
            return await self.verified_clean(payload or {})
        if action != 'enable' or self.mode != 'daily':
            return await super().command(action, payload)
        payload = payload or {}
        started = time.monotonic()
        async with self.gate.control():
            return await self._verified_enable_locked(payload,started)

    async def _verified_enable_locked(self,payload,started):
        action='enable'
        if self.gate.quarantined or self.active is not None:
            return await self._controlled_command(action, payload, started)
        await self.bootstrap()
        try:
            definition, digest = self.selected(payload['name'])
            plan = self.validation.plan(payload['name'])
            if definition.get('kind')=='q4_state' and plan.get('recovery_check')!='engineering_observed_clean':
                raise ValueError('Q4_STATE_RESET_REQUIRED')
            if (plan.get('recovery_check')=='engineering_observed_clean' or self.prefix_reset is not None) and not callable(self.state_recovery):
                raise ValueError('P3_REVIEWED_STATE_RECOVERY_ADAPTER_REQUIRED')
        except (ValueError, KeyError) as error:
            return self.refused(str(error), started)
        previous = await self.bounded_rpc('status', {})
        values = by_rank(previous, self.members)
        flags = {v.get('measurement') for v in values.values()}
        if len(flags) != 1 or type(next(iter(flags))) is not bool:
            return self.refused('M2_MEASUREMENT_STATE_UNPROVEN', started)
        previous_measurement = next(iter(flags))
        baseline = None
        statuses = None
        enabled = False
        original_failure = None
        calibration = None
        try:
            await self.set_measurement(True)
            if plan.get('recovery_check') == 'engineering_observed_clean':
                from .b3_window_validation import baseline as window_baseline
                baseline, calibration = await window_baseline(self.validation,plan,self)
            else:
                baseline = await asyncio.wait_for(self.validation.run('baseline', plan, self), plan['timeout_seconds'])
            if baseline.get('nonfinite'):
                raise ProofRejected('M2_BASELINE_NONFINITE')
            if calibration is not None:
                bindings=by_rank(await self.bounded_rpc('role_bindings',dict(name=payload['name'])),self.members)
                boots={r['rank']:r['value']['boot_id'] for r in self.catalogue}
                for rank,binding in bindings.items():
                    if (binding.get('boot_id')!=boots[rank] or binding.get('recipe_sha256')!=digest
                        or binding.get('role')!=definition['scope'] or not binding.get('targets')
                        or not binding.get('identity_sha256')):
                        raise ProofRejected('P3_ALL_WORKER_BINDING_UNPROVEN')
            initial = await self._controlled_command('enable', payload, started)
            if initial['exit_code'] != 0:
                if not initial.get('recovery_required'):
                    await self.set_measurement(previous_measurement)
                return initial
            enabled = True
            fault = await asyncio.wait_for(self.validation.run('fault', plan, self), plan['timeout_seconds'])
            statuses = await self.bounded_rpc('status', {})
            evidence = proof(statuses=statuses, frames=await self.pages(), members=self.members,
                owner=self.owner, generation=self.generation, recipe=definition, digest=digest,
                request_ids=fault['request_ids'], initial=initial['ranks'],
                allow_unproven=type(self) is VerifiedControl and definition.get('kind')!='q4_state')
            if type(self) is VerifiedControl:
                from .b3_daily_consumer_result import finalize
                evidence = finalize(evidence, baseline, fault, self.members)
            effect = None
            if calibration is not None:
                from .b3_window_recovery import assess
                from .b3_window_validation import identity
                if not fault.get('nonfinite'):
                    effect=assess(fault,calibration,identity(plan,self),self.members,phase='fault')
                else:
                    effect=dict(status='INJECTED_NONFINITE_OUTPUT',delta_nll=None)
            self.recovery_context = dict(plan=plan, baseline=baseline, measurement=previous_measurement, calibration=calibration)
            await self.set_measurement(previous_measurement)
            return dict(exit_code=0, ranks=statuses, service_healthy=True, mode=self.mode,
                verification=dict(**evidence, baseline=baseline, fault=fault, calibration=calibration, effect=effect,
                    output_changed=baseline['output_sha256'] != fault['output_sha256'],
                    validation_manifest_sha256=plan['manifest_sha256']),
                elapsed_seconds=time.monotonic() - started)
        except (Exception, asyncio.CancelledError) as error:
            original_failure = str(error) or type(error).__name__
            if self.gate.quarantined:
                return await self.isolate(original_failure,started)
            # Keep the first failure; cleanup errors are secondary evidence.
            try:
                await self.quiesce()
                cleanup = None
                if enabled:
                    cleanup = await self._controlled_command('clean', {}, started)
                    if cleanup['exit_code'] != 0:
                        raise RuntimeError('M2_STANDARD_CLEAN_FAILED')
                audit = clean_audit(await self.bounded_rpc('audit', {}), self.members)
                restored = None
                if enabled:
                    state_recovery=await self.recover_request_state(plan)
                    restored = await asyncio.wait_for(self.validation.run('restored', plan, self), plan['timeout_seconds'])
                    self.check_restored(plan, baseline, restored, calibration)
                    audit = clean_audit(await self.bounded_rpc('audit', {}), self.members)
                await self.set_measurement(previous_measurement)
                return dict(exit_code=4, code=original_failure, automatic_clean=enabled,
                    recovery_proven=True, state_unchanged=not enabled, service_healthy=True,
                    verification=dict(baseline=baseline, restored=restored, audit=audit, cleanup=cleanup,
                        calibration=calibration,calibration_attempts=getattr(self.validation,'window_calibration_originals',{})),
                    trial_statuses=statuses,
                    elapsed_seconds=time.monotonic() - started)
            except (Exception, asyncio.CancelledError) as cleanup_error:
                result = await self.isolate(original_failure, started)
                result['cleanup_error'] = str(cleanup_error) or type(cleanup_error).__name__
                return result

    async def reset_validation_prefix(self):
        if self.prefix_reset is None:return
        try:
            receipt=await self.prefix_reset(self)
            if receipt.get('prefix_cache_reset') is not True:
                raise RuntimeError('C3_PREFIX_RESET_RECEIPT_REQUIRED')
        except (Exception,asyncio.CancelledError):
            self.gate.quarantined=True
            raise

    async def recover_request_state(self,plan):
        if plan.get('recovery_check')!='engineering_observed_clean' and self.prefix_reset is None:return None
        receipt=await asyncio.wait_for(self.state_recovery(plan,self),60)
        from .b3_inject_proof import by_rank
        workers=by_rank(receipt.get('workers'),self.members)
        if not all(v.get('request_state_resolved') is True and v.get('evidence') for v in workers.values()):
            raise RuntimeError('P3_REQUEST_STATE_RECOVERY_UNPROVEN')
        if receipt.get('mode') not in ('CLEAN_ROLLBACK','STATE_RESET'):
            raise RuntimeError('P3_IN_PROCESS_RECOVERY_MODE')
        return receipt

    def check_restored(self, plan, baseline, restored, calibration=None):
        if restored.get('nonfinite') is not False:
            raise RuntimeError('M2_RESTORED_OUTPUT_NONFINITE_OR_UNKNOWN')
        method = plan.get('recovery_check', 'bitwise')
        if method == 'engineering_observed_clean':
            from .b3_window_validation import identity
            from .b3_window_recovery import assess
            health = assess(restored,calibration,identity(plan,self),self.members,phase='restored')
            if not health['passed']:raise RuntimeError('P3_STABLE_OUTPUT_NOT_RESTORED')
            return health
        if method == 'bitwise' and (baseline is None or restored['output_sha256'] != baseline['output_sha256']):
            raise RuntimeError('M2_FULL_OUTPUT_NOT_RESTORED')
        if method not in ('bitwise','finite_health'):
            raise RuntimeError('M2_RECOVERY_CHECK_INVALID')
        return dict(method=method, passed=True, bitwise_proven=method=='bitwise',
                    request_success=True, output_finite=True)

    async def verified_clean(self, payload):
        started = time.monotonic()
        async with self.gate.control():
            return await self._verified_clean_locked(payload,started)

    async def _verified_clean_locked(self,payload,started):
        context = self.recovery_context
        try:
            await self.quiesce()
            result = await self._controlled_command('clean', payload, started)
            if result['exit_code'] != 0:
                return result
            audit = clean_audit(await self.bounded_rpc('audit', {}), self.members)
            await self.set_measurement(True)
            plan = context['plan']
            state_recovery=await self.recover_request_state(plan)
            restored = await asyncio.wait_for(self.validation.run('restored', plan, self), plan['timeout_seconds'])
            health = self.check_restored(plan, context['baseline'], restored, context.get('calibration'))
            audit = clean_audit(await self.bounded_rpc('audit', {}), self.members)
            await self.set_measurement(context['measurement'])
            self.recovery_context = None
            result.update(recovery_mode=state_recovery['mode'] if state_recovery else 'CLEAN_ROLLBACK',
                state_recovery=state_recovery,worker_receipts=dict(self.worker_receipts),
                recovery_proven=health['passed'] and health['method'] != 'finite_health', health_check=health,
                verification=dict(baseline=context['baseline'], restored=restored, audit=audit, calibration=context.get('calibration')),
                elapsed_seconds=time.monotonic()-started)
            return result
        except (Exception, asyncio.CancelledError) as error:
            return await self.isolate(str(error) or type(error).__name__, started)
