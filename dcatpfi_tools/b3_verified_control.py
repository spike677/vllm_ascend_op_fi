"""Daily inject with bounded internal requests, proof, and standard cleanup.

The request callback uses the serving object directly under the held ingress
gate. It must never send an HTTP request through the gated public endpoint.
"""
import asyncio
import time
from .b3_control import Control, checked, OtherControllerPaused
from .b3_inject_proof import ProofRejected, proof, clean_audit, by_rank


class VerifiedControl(Control):
    def __init__(self, *args, validation, **kwargs):
        super().__init__(*args, **kwargs)
        self.validation = validation

    async def bounded_rpc(self, action, payload):
        return await asyncio.wait_for(self.rpc(action, payload), 20)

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
        if action != 'enable' or self.mode != 'daily':
            return await super().command(action, payload)
        payload = payload or {}
        started = time.monotonic()
        async with self.gate.control():
            if self.gate.quarantined or self.active is not None:
                return await self._controlled_command(action, payload, started)
            await self.bootstrap()
            try:
                definition, digest = self.selected(payload['name'])
                plan = self.validation.plan(payload['name'])
            except (ValueError, KeyError) as error:
                return self.refused(str(error), started)
            previous = await self.bounded_rpc('status', {})
            values = by_rank(previous, self.members)
            flags = {v.get('measurement') for v in values.values()}
            if len(flags) != 1 or type(next(iter(flags))) is not bool:
                return self.refused('M2_MEASUREMENT_STATE_UNPROVEN', started)
            previous_measurement = next(iter(flags))
            baseline = None
            enabled = False
            original_failure = None
            try:
                await self.set_measurement(True)
                baseline = await asyncio.wait_for(self.validation.run('baseline', plan, self), plan['timeout_seconds'])
                if baseline.get('nonfinite'):
                    raise ProofRejected('M2_BASELINE_NONFINITE')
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
                    request_ids=fault['request_ids'], initial=initial['ranks'])
                await self.set_measurement(previous_measurement)
                return dict(exit_code=0, ranks=statuses, service_healthy=True, mode=self.mode,
                    verification=dict(**evidence, baseline=baseline, fault=fault,
                        output_changed=baseline['output_sha256'] != fault['output_sha256'],
                        validation_manifest_sha256=plan['manifest_sha256']),
                    elapsed_seconds=time.monotonic() - started)
            except (Exception, asyncio.CancelledError) as error:
                original_failure = str(error) or type(error).__name__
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
                        restored = await asyncio.wait_for(self.validation.run('restored', plan, self), plan['timeout_seconds'])
                        if baseline is None or restored['output_sha256'] != baseline['output_sha256']:
                            raise RuntimeError('M2_FULL_OUTPUT_NOT_RESTORED')
                        audit = clean_audit(await self.bounded_rpc('audit', {}), self.members)
                    await self.set_measurement(previous_measurement)
                    return dict(exit_code=4, code=original_failure, automatic_clean=enabled,
                        recovery_proven=True, state_unchanged=not enabled, service_healthy=True,
                        verification=dict(baseline=baseline, restored=restored, audit=audit, cleanup=cleanup),
                        elapsed_seconds=time.monotonic() - started)
                except (Exception, asyncio.CancelledError) as cleanup_error:
                    result = await self.isolate(original_failure, started)
                    result['cleanup_error'] = str(cleanup_error) or type(cleanup_error).__name__
                    return result
