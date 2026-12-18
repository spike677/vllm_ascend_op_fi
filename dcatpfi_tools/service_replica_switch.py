"""Single-use coordinator for an already sealed, dedicated two-engine trial.

The transport must own an engine-side conditional boundary. There is deliberately
no fallback to a first-result utility call, a paused boolean or the DP1 plugin.
No endpoint is registered here. Discovery alone cannot construct a transport.
"""
import asyncio
from copy import deepcopy
import math
import re

from .service_replica_target import VisualTarget
from .service_replica_cache import encoder, prefix, receivers, renderers
from .service_replica_checks import NativeReceipts
from .service_transition_evidence import _all_zero, _check as require, _same_operation


class DedicatedSwitch:
    """One operation, including any compensation, under the same closed API gates.

    The engine channel owns the ordered broadcast log and checks the supplied
    launch/operation, peer tickets, worker boots and target on the receiving
    side. A channel error after dispatch is ambiguous. Never release in finally.
    """
    def __init__(self, ctx, census, engine_boots, ingress, client, *, target, timeout, permit=None):
        require(isinstance(target, VisualTarget), 'UNREVIEWED_TARGET')
        target.validate(census)
        name, site = target.name, target.site
        # On clean, retain the existing target. Never require a new enable grant.
        if ctx.action == 'enable':
            require(type(permit) is str and re.fullmatch('[0-9a-f]{64}', permit), 'TRIAL_REQUIRED')
        else:
            require(permit is None, 'UNEXPECTED_TRIAL')
        self.target, self.permit = target, permit
        require(ctx.affects_cache and not ctx.external, 'CACHE_SCOPE')
        require(type(timeout) in (int, float) and math.isfinite(timeout) and timeout > 0,
                'SWITCH_DEADLINE')
        self.proof = NativeReceipts(ctx, census, engine_boots, ingress, client)
        self.ctx, self.name, self.site = ctx, name, site
        self.timeout = timeout
        self.started = False
        self.sealed = True
        self.pending = set()
        self.log = {}
        self.refusal = None
        self.phase = 'initial'
        self.request = dict(ctx.stamp(), name=name, site=site, model=census['profile'],
                            target=target.digest, software=target.software,
                            **{k: ingress[k] for k in ('coordinator','launch','operation','port')})
        self.key = (ctx.service, ctx.owner, ctx.generation, name)

    def _late(self, task):
        self.pending.discard(task)
        # Retrieve the exception even if the awaiting command was cancelled.
        if not task.cancelled():
            task.exception()

    async def _call(self, phase, **extra):
        # One invocation per phase. The paired transport must submit both
        # collective participants before waiting for either to complete.
        self.phase = phase
        require(phase not in self.log, 'DUPLICATE_DISPATCH')
        left = self.deadline - asyncio.get_running_loop().time()
        if left <= 0:
            raise TimeoutError(phase)
        p = self.proof
        command = dict(self.request, tickets=dict(p.tickets), boots=dict(p.boots),
                       workers=dict(p.census['boots']), after=p.previous, **extra)
        entry = self.log[phase] = dict(dispatched=True)
        task = asyncio.create_task(self.channel.exchange(phase, command))
        self.pending.add(task)
        task.add_done_callback(self._late)
        done, _ = await asyncio.wait({task}, timeout=left)
        if not done or asyncio.get_running_loop().time() >= self.deadline:
            entry['timed_out'] = True
            raise TimeoutError(phase)
        reply = deepcopy(task.result())
        entry['receipt'] = reply
        require(type(reply) is dict, 'UNSTRUCTURED_REPLY')
        return reply

    async def _engines(self, phase, **extra):
        response = await self._call(phase, **extra)
        events = response.get('events')
        require(type(events) is list and all(type(e) is dict and e.get('site') == self.site
                and e.get('target') == self.target.digest and e.get('software') == self.target.software
                and e.get('name') == self.name for e in events), 'TARGET_DRIFT')
        if 'outcome' in extra:
            require(all(e.get('outcome') == extra['outcome'] for e in events), 'OUTCOME_DRIFT')
        self.proof.accept(phase, events, broadcast=response.get('broadcast'))
        return events

    def _workers(self, stage, rows):
        """A definite refusal requires a complete, fresh set of peer responses."""
        p = self.proof
        require(type(rows) is list and len(rows) == len(self.ctx.ranks), 'WORKER_COUNT')
        by_rank = {}
        for row in rows:
            _same_operation(self.ctx, row, p.ingress)
            rank, i = row.get('rank'), row.get('engine')
            require(type(i) is int and i in p.tickets and type(rank) is int
                    and rank in p.census['tp'][i] and rank not in by_rank
                    and row.get('ticket') == p.tickets[i] and row.get('boot') == p.census['boots'][rank]
                    and row.get('stage') == stage and row.get('site') == self.site
                    and row.get('target') == self.target.digest and row.get('software') == self.target.software
                    and row.get('name') == self.name and type(row.get('ok')) is bool,
                    'WORKER_RECEIPT')
            if not row['ok']:
                require(row.get('refused') is True and type(row.get('error')) is str and row['error']
                        and row.get('settled') is True, 'WORKER_UNCERTAIN')
                if self.refusal is None:
                    self.refusal = dict(stage=stage, rank=rank, engine=i, error=row['error'][:200])
            by_rank[rank] = row
        return [by_rank[r] for r in self.ctx.ranks]

    @staticmethod
    def _binding(row, expected):
        require('binding' in row, 'MISSING_BINDING')
        actual = row['binding']
        if expected is None:
            require(actual is None, 'BINDING_MISMATCH')
        else:
            require(type(actual) in (tuple, list) and tuple(actual) == expected
                    and type(actual[2]) is int, 'BINDING_MISMATCH')

    def _grant(self, row):
        if self.ctx.action == 'enable' and row['ok']:
            require(row.get('permit') == self.permit and row.get('permit_checked_here') is True,
                    'WORKER_TRIAL_MISMATCH')

    async def _change(self):
        # Preparation is a non-mutating check on the pinned site, including
        # trial admission for enable, or the existing owner and binding for clean.
        reply = await self._call('prepare', permit=self.permit)
        rows = self._workers('prepare', reply.get('workers'))
        enabling = self.ctx.action == 'enable'
        for row in rows:
            self._binding(row, None if enabling else self.key)
            self._grant(row)
            require(row.get('unchanged') is True
                    and (not row['ok'] or row.get('prepared') is True), 'PREPARE_UNPROVEN')
        if not all(r['ok'] for r in rows):
            require(enabling, 'CLEAN_PREPARE_REFUSED')
            return 'no_write'
        result = await self._call('apply', permit=self.permit)
        attempts = self._workers('apply', result.get('workers'))
        for row in attempts:
            self._grant(row)
            if row['ok']:
                self._binding(row, self.key if enabling else None)
                if enabling:
                    require(row.get('binding_verified') is True and row.get('armed') is True,
                            'APPLY_NOT_VERIFIED')
                else:
                    require(row.get('idle_audit') is True and row.get('bytes_verified') is True
                            and row.get('restored') is True, 'CLEAN_NOT_VERIFIED')
            else:
                # A known refusal may have modified our target. Never touch a foreign owner.
                require('binding' in row, 'MISSING_BINDING')
                if row['binding'] is not None:
                    self._binding(row, self.key)
        if not all(r['ok'] for r in attempts):
            require(enabling, 'CLEAN_REFUSED')
            return 'rolled_back'
        return 'applied'

    async def _finish(self, outcome):
        # 'applied' is readback/cache handling only. Only 'rolled_back'
        # invokes owner-scoped undo. Neither retries an enable or a clean.
        p = self.proof
        events = await self._engines(outcome)
        rows = self._workers(outcome, [w for e in events for w in e['workers']])
        armed = outcome == 'applied' and self.ctx.action == 'enable'
        for row in rows:
            self._binding(row, self.key if armed else None)
            if not armed:
                require(row.get('idle_audit') is True and row.get('bytes_verified') is True
                        and _all_zero(row, ('hooks','leases','bindings','owners')), 'IDLE_AUDIT')
        prefix(self.ctx, events, outcome)
        changed = outcome != 'no_write'
        encoder(p.census, events, self.name, invalidated=changed)
        if changed:
            receivers(events)
            result = await self._call('renderers')
            _, p.previous = renderers(self.ctx, p.census, p.ingress, result.get('receipts'),
                                      self.name, after=p.previous)
        else:
            require(all(_all_zero(e, ('encoder_resets','mm_resets')) for e in events),
                    'NO_WRITE_CACHE_MUTATION')
        return rows

    async def run(self, channel):
        require(not self.started, 'SWITCH_ALREADY_USED')
        self.started = True
        self.channel = channel
        self.deadline = asyncio.get_running_loop().time() + self.timeout
        p = self.proof
        try:
            require(callable(getattr(channel, 'exchange', None)), 'SCHEDULER_CONTROL_UNAVAILABLE')
            await self._engines('reserve')
            drained = await self._engines('drained', mode='wait', clear_cache=False)
            for row in self._workers('drained', [w for e in drained for w in e['workers']]):
                self._binding(row, None if self.ctx.action == 'enable' else self.key)
            encoder(p.census, drained, self.name, invalidated=False)
            prefix(self.ctx, drained, 'drained')
            outcome = await self._change()
            rows = await self._finish(outcome)
            await self._engines('release_ready', outcome=outcome)
            await self._engines('resume', outcome=outcome)
            await self._engines('verified', outcome=outcome)
            final = await self._call('reopen', outcome=outcome)
            require(final.get('target') == self.target.digest and final.get('outcome') == outcome,
                    'REOPEN_TARGET')
            p.accept('reopen', final)
        except BaseException as error:
            p.uncertain(error)
            if not isinstance(error, Exception):
                raise
            return dict(exit_code=5, code=type(error).__name__ + ':' + str(error)[:180],
                        phase=self.phase, first_failure=p.failure, first_refusal=self.refusal,
                        recovery_required=True, qualification_granted=False)
        self.sealed = False
        return dict(exit_code=0 if outcome == 'applied' else 4, outcome=outcome, ranks=rows, first_refusal=self.refusal,
                    recovery_proven=outcome != 'applied' or self.ctx.action == 'disable',
                    qualification_granted=False)
