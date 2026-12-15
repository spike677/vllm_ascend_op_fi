"""One installed control path for dcat and the validation driver."""
import asyncio
import secrets
import time

from fault_injection.b3.catalogue import LIBRARY
from fault_injection.b3.service_worker import RECIPES, software
from .b3_control import Ingress, checked
from .service_engine import boundary, fence
from .service_transition_evidence import Transition


def check(ok, code):
    if not ok:
        raise RuntimeError(code)


def recipe(name):
    spec = RECIPES[name]
    return dict(LIBRARY[name], name=name, mode=spec.mode, gain=spec.gain)


def reject(code, **extra):
    return dict(exit_code=4, code=code, state_unchanged=True, **extra)


class Controller:
    def __init__(self, engine, *, timeout=150):
        self.engine, self.timeout = engine, timeout
        self.members = tuple(range(engine.vllm_config.parallel_config.tensor_parallel_size))
        check(len(self.members) in (2, 8), 'SERVICE_TP_UNREVIEWED')
        self.gate = Ingress()
        self.lock = asyncio.Lock()
        self.service = secrets.token_hex(16)
        self.generation = self.completed = 0
        self.current = None
        self.failure = None

    async def rpc(self, stage, **data):
        if stage != 'identity':
            data['boots'] = self.boots
        replies = await self.engine.collective_rpc('dcat_service', args=(stage, data), timeout=self.timeout)
        checked(replies, self.members)
        rows = sorted(replies, key=lambda r: r['rank'])
        if stage != 'identity':
            check([r['boot'] for r in rows] == self.boots, 'SERVICE_BOOT_DRIFT')
        return rows

    async def start(self):
        receipts = await self.rpc('identity')
        check(checked(receipts, self.members), 'SERVICE_SETUP:' + repr(receipts)[:420])
        self.identity = [r['identity'] for r in receipts]
        self.boots = [r['boot'] for r in self.identity]
        check(len(set(self.boots)) == len(self.members), 'SERVICE_DUPLICATE_WORKER')
        installed = software()
        for rank, x in enumerate(self.identity):
            check(x['rank'] == rank and x['tp'] == list(self.members) and x['eager'] is True
                  and x['software']['sha256'] == installed['sha256'], 'SERVICE_INSTALLATION')
            if x.get('ep') is not None:
                check(x['ep'] == list(self.members), 'SERVICE_EP_GROUP')
            for k in ('capacity', 'prefix', 'async_scheduling', 'site', 'method', 'ep'):
                check(x[k] == self.identity[0][k], 'SERVICE_PROFILE_DRIFT:' + k)
        self.prefix = self.identity[0]['prefix']
        check(type(self.prefix) is bool, 'SERVICE_PREFIX_UNKNOWN')

    def metadata(self, x, name):
        return dict(supported=True, recipe=recipe(name), targets=[dict(name=x['site'])],
                    environment=dict(state='available_unvalidated',
                                     environment_sha256=x['software']['sha256']))

    async def inspect(self, action, payload):
        name = payload.get('name')
        if action == 'inspect' and name not in RECIPES:
            return reject('SERVICE_RECIPE_NOT_BOUND')
        result = []
        if action == 'status':
            rows = await self.rpc('status')
            check(checked(rows, self.members), 'SERVICE_STATUS_FAILED')
        for rank, x in enumerate(self.identity):
            if action == 'list':
                v = dict(recipes={n: self.metadata(x, n) for n in RECIPES})
            elif action == 'inspect':
                v = self.metadata(x, name)
            else:
                item = rows[rank]
                active = self.current
                expected = list(active['key']) if active else []
                check(list(item['binding'] or []) == expected, 'SERVICE_STATUS_MISMATCH')
                report = item['report']
                counts = report.get('attempts', {})
                v = dict(owner=active['owner'] if active else None,
                         recipe=recipe(active['name']) if active else {}, report=report, trace=item['trace'],
                         request_count=self.completed, frame_count=report.get('steps', 0),
                         targets=[dict(name=x['site'], applied=counts.get('hits', 0),
                                       failed=counts.get('failed', 0)+report.get('rejected', 0))])
            result.append(dict(rank=rank, ok=True, value=v))
        return dict(exit_code=0, ranks=result, identity=self.identity, active_key=self.current,
                    service=self.service, inflight=self.gate.inflight,
                    qualification_granted=False)

    async def command(self, action, payload):
        async with self.lock:
            if self.gate.quarantined:
                return self.failure
            if not isinstance(payload, dict):
                return reject('SERVICE_PAYLOAD')
            if action in ('list', 'inspect', 'status'):
                try:
                    return await self.inspect(action, payload)
                except Exception as exc:
                    return dict(exit_code=5, code=str(exc)[:256], status_unknown=True)
            enable = action == 'enable'
            if enable:
                if self.current:
                    return reject('SERVICE_ALREADY_ACTIVE')
                if (set(payload) != {'owner', 'name'} or payload.get('name') not in RECIPES or
                        type(payload.get('owner')) is not str or not payload['owner'].startswith('dcat-')
                        or len(payload['owner']) != 37):
                    return reject('SERVICE_RECIPE_OR_OWNER')
                name, owner = payload['name'], payload['owner']
                self.generation += 1
            elif action == 'clean':
                if not self.current or payload != {'expected': self.current}:
                    return reject('SERVICE_CLEAN_GENERATION_MISMATCH')
                name, owner = self.current['name'], self.current['owner']
            else:
                return reject('SERVICE_COMMAND')
            ctx = Transition(self.service, self.generation, owner, self.members, self.prefix, True,
                             False, 'enable' if enable else 'disable')
            evidence = dict(started_inflight=self.gate.inflight, stamp=ctx.stamp(), name=name)
            start = time.monotonic()
            try:
                reply = await asyncio.wait_for(self.switch(ctx, name, evidence, start), self.timeout)
            except asyncio.TimeoutError:
                if self.gate.quarantined:
                    return self.failure
                reply = reject('SERVICE_INGRESS_DRAIN_TIMEOUT')
            reply.update(elapsed_seconds=time.monotonic()-start, evidence=evidence,
                         qualification_granted=False)
            return reply

    async def switch(self, ctx, name, evidence, start):
        async with self.gate.control():
            evidence['ingress_wait'] = time.monotonic()-start
            token = secrets.token_hex(16)
            try:
                acquired = await boundary(self.engine, 'acquire', token)
                if acquired is False:
                    return reject('SERVICE_FOREIGN_PAUSE', service_healthy=False)
                check(acquired is None, 'SERVICE_ACQUIRE_UNPROVEN')
                enable = ctx.action == 'enable'
                async def proof(stage, rows):
                    evidence[stage] = await fence(self.engine, self.gate, ctx, token, stage, rows)
                async def apply(stage):
                    rows = await self.rpc(stage, stamp=ctx.stamp(), name=name)
                    if not checked(rows, self.members):
                        evidence['first_refusal'] = rows
                        raise ValueError('SERVICE_' + stage.upper() + '_REFUSED')
                    await proof(stage, rows)
                    return rows

                try:
                    await apply('drained')
                    result = await apply('applied')
                except ValueError as error:
                    # Owner-scoped removal after a *returned* refusal only.
                    # An RPC timeout is ambiguous, and a failed clean is never retried here.
                    if not enable or 'first_refusal' not in evidence:
                        raise
                    await apply('rolled_back')
                    reply = dict(exit_code=4, code=str(error), recovery_proven=True)
                else:
                    key = [self.service, ctx.owner, ctx.generation, name]
                    self.current = dict(name=name, owner=ctx.owner, key=key) if enable else None
                    self.completed = 0
                    reply = dict(exit_code=0, ranks=result, recovery_proven=not enable,
                                 active_key=self.current)
                check(await boundary(self.engine, 'release', token) is True, 'SERVICE_RESUME_FAILED')
                return reply
            except BaseException as exc:
                self.gate.quarantined = True
                self.failure = dict(exit_code=5, recovery_required=True,
                                    code='服务已隔离，请重启专用实例。' + type(exc).__name__ + ' ' + str(exc)[:200],
                                    evidence=evidence)
                if not isinstance(exc, Exception):
                    raise
                return self.failure
