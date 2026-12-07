"""Dedicated v1.1 foundation check through the real host ingress/pause path."""
import asyncio
import hashlib
import pathlib
import time
import uuid

from .b3_control import OtherControllerPaused
from .b3_inject_proof import by_rank, clean_audit
from .b3_verified_control import VerifiedControl
from fault_injection.b3.environment import fingerprint


class ContractControl(VerifiedControl):
    def checked_foundation(self, rows):
        values = by_rank(rows, self.members)
        boots = {r['rank']: r['value']['boot_id'] for r in self.catalogue}
        for rank, value in values.items():
            if value.get('sha256') != fingerprint({k: v for k, v in value.items() if k != 'sha256'}):
                raise ValueError('FOUNDATION_RECEIPT_SHA_MISMATCH')
            if (value.get('boot_id') != boots[rank] or value.get('members') != list(self.members)
                    or not value.get('complete') or value.get('dropped') != 0
                    or value.get('method_identity_current') is not True):
                raise ValueError('FOUNDATION_LIVE_BINDING_UNPROVEN')
        return values

    async def command(self, action, payload=None):
        if action=='parameter_contract_probe':return await self.parameter_probe(payload)
        if action in ('module_contract_bind','quant_contract_bind','parameter_contract_bind','logits_contract_bind','vision_contract_bind','rope_contract_bind','sampling_contract_bind','collective_contract_bind','kv_release_contract_bind','attention_contract_bind','alias_contract_bind','kv_backend_contract_bind','kv_misdirect_contract_bind'):
            started=time.monotonic()
            if payload not in (None,{}):return self.refused('MODULE_BINDING_NO_EXTERNAL_PROOFS',started)
            async with self.gate.control():
                if self.active is not None or self.gate.quarantined or self.owned_pause:
                    return self.refused('MODULE_BINDING_REQUIRES_IDLE_HOST',started)
                try:
                    await self.bootstrap()
                    clean_audit(await self.bounded_rpc('audit',{}),self.members)
                    rows=await self.bounded_rpc(action,{})
                    by_rank(rows,self.members)
                    self.catalogue=None
                    await self.bootstrap()
                    return dict(exit_code=0,ranks=rows,service_healthy=True,qualification_granted=False,
                        elapsed_seconds=time.monotonic()-started)
                except Exception as error:
                    return self.refused(str(error),started)
        if action != 'foundation_check':
            return await super().command(action, payload)
        started = time.monotonic()
        if payload not in (None, {}):
            return self.refused('FOUNDATION_CHECK_NO_OVERRIDES', started)
        async with self.gate.control():
            if self.gate.quarantined or self.active is not None or self.owned_pause:
                return self.refused('FOUNDATION_CHECK_REQUIRES_IDLE_HOST', started,
                                    service_healthy=not self.gate.quarantined)
            pause_attempted = False
            resumed = False
            binding_rows = None
            try:
                await self.bootstrap()
                clean_audit(await self.bounded_rpc('audit', {}), self.members)
                before = await self.bounded_rpc('foundation_report', {})
                before_values = self.checked_foundation(before)
                pause_attempted = True
                await asyncio.wait_for(self.pause(), 20)
                self.owned_pause = True
                cleaned = await self.bounded_rpc('foundation_idle_clean', {'round_id': uuid.uuid4().hex})
                values = by_rank(cleaned, self.members)
                if not all(v.get('mutation_recovery_tested') is False and
                           v.get('standard_clean', {}).get('restored') is True for v in values.values()):
                    raise ValueError('FOUNDATION_IDLE_CLEAN_UNPROVEN')
                clean_audit(await self.bounded_rpc('audit', {}), self.members)
                after = await self.bounded_rpc('foundation_report', {})
                after_values = self.checked_foundation(after)
                for rank in self.members:
                    for key in ('deployment_sha256', 'originals', 'source_sha256'):
                        if before_values[rank][key] != after_values[rank][key]:
                            raise ValueError('FOUNDATION_IDENTITY_CHANGED')
                await asyncio.wait_for(self.resume(), 20)
                self.owned_pause = False
                resumed = True
                root = pathlib.Path(__file__).parent
                sources = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in (
                    'b3_control.py', 'b3_verified_control.py', 'b3_contract_control.py', 'b3_serve.py')}
                from fault_injection.b3.foundation_binding import mac
                statement = dict(schema='dcat.foundation-host-check.v1',nonce=uuid.uuid4().hex,
                    members=list(self.members),workers={str(rank):dict(boot_id=value['boot_id'],
                        report_sha256=value['sha256']) for rank,value in after_values.items()},
                    host_source_sha256=sources,ingress_drained=True,own_pause_resumed=True,
                    mutation_recovery_tested=False)
                bound = await self.bounded_rpc('foundation_finalize', dict(statement=statement,mac=mac(statement)))
                binding_rows = bound
                binding_values = by_rank(bound,self.members)
                if not all(v.get('foundation',{}).get('status') == 'PASS' for v in binding_values.values()):
                    raise ValueError('FOUNDATION_BINDING_COMMIT_UNPROVEN')
                # Discovery cache changes only after all Workers accepted the
                # same real control round; ordinary callers supply no claims.
                self.catalogue = None
                await self.bootstrap()
                return dict(exit_code=0, service_healthy=True, scheduler_paused=False,
                    before=before, after=after, clean=cleaned, host_source_sha256=sources,
                    ingress_drained=True, own_pause_resumed=True, mutation_recovery_tested=False,
                    binding_granted=True,bindings=bound,host_statement=statement,
                    qualification_granted=False, elapsed_seconds=time.monotonic()-started)
            except OtherControllerPaused as error:
                return self.refused(str(error), started, service_healthy=False)
            except (Exception, asyncio.CancelledError) as error:
                reason = str(error) or type(error).__name__
                if self.owned_pause:
                    try:
                        clean_audit(await self.bounded_rpc('audit', {}), self.members)
                        await asyncio.wait_for(self.resume(), 20)
                        self.owned_pause = False
                        return dict(self.refused(reason, started),foundation_binding_replies=binding_rows)
                    except (Exception, asyncio.CancelledError):
                        pass
                elif not pause_attempted:
                    return self.refused(reason, started)
                elif resumed:
                    try:
                        clean_audit(await self.bounded_rpc('audit', {}), self.members)
                        return dict(self.refused(reason, started),foundation_binding_replies=binding_rows)
                    except (Exception, asyncio.CancelledError):
                        pass
                return await self.isolate(reason, started)

    async def parameter_probe(self,payload):
        started=time.monotonic()
        if payload not in (None,{}):return self.refused('PARAMETER_PROBE_NO_EXTERNAL_PROOFS',started)
        async with self.gate.control():
            if self.active is not None or self.gate.quarantined or self.owned_pause:
                return self.refused('PARAMETER_PROBE_REQUIRES_IDLE_HOST',started)
            pause_attempted=False
            try:
                await self.bootstrap();clean_audit(await self.bounded_rpc('audit',{}),self.members)
                pause_attempted=True
                await asyncio.wait_for(self.pause(),20);self.owned_pause=True
                from fault_injection.b3.foundation_binding import mac
                statement=dict(schema='dcat.parameter-private-probe.v1',nonce=uuid.uuid4().hex,members=list(self.members),
                    workers={str(r['rank']):r['value']['boot_id'] for r in self.catalogue},
                    ingress_drained=True,own_scheduler_paused=True)
                rows=await self.bounded_rpc('parameter_contract_probe',dict(statement=statement,mac=mac(statement)))
                by_rank(rows,self.members);clean_audit(await self.bounded_rpc('audit',{}),self.members)
                await asyncio.wait_for(self.resume(),20);self.owned_pause=False
                return dict(exit_code=0,ranks=rows,service_healthy=True,live_parameter_mutation_recovery_tested=False,
                    qualification_granted=False,elapsed_seconds=time.monotonic()-started)
            except OtherControllerPaused as error:return self.refused(str(error),started,service_healthy=False)
            except (Exception,asyncio.CancelledError) as error:
                reason=str(error) or type(error).__name__
                if self.owned_pause:
                    try:
                        clean_audit(await self.bounded_rpc('audit',{}),self.members)
                        await asyncio.wait_for(self.resume(),20);self.owned_pause=False
                        return self.refused(reason,started)
                    except (Exception,asyncio.CancelledError):return await self.isolate(reason,started)
                if pause_attempted:return await self.isolate(reason,started)
                return self.refused(reason,started)
