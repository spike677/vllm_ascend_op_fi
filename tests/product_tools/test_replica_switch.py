"""Paired scheduler simulation with installed visual bindings and CPU operations."""
import asyncio
from copy import deepcopy
from types import SimpleNamespace
import unittest

import torch

from dcatpfi_tools.service_replica_switch import DedicatedSwitch
from dcatpfi_tools.service_replica_target import visual_target
from fault_injection.b3.service_visual_site import INTERFACE, SOURCES
from fault_injection.b3.service_admission import location_identity
from fault_injection.b3.service_catalogue import PATCH_CAST, PATCH
from fault_injection.b3.service_visual import Q4Visual, V41Visual
from fault_injection.b3.service_worker import Binding
from test_replica_cycle import Q, V
from test_replica_native import evidence
from test_visual_binding import Root

BLUE = ((0,), (1,))


def bindings(groups):
    linear = groups == V
    role = V41Visual if linear else Q4Visual
    modules = {}
    for rank in groups[0] + groups[1]:
        root = Root(linear).eval()
        if modules:
            root.load_state_dict(next(iter(modules.values())).runner.model.state_dict())
        site = ('vision' if linear else 'visual') + '.patch_embed.proj'
        worker = Binding(SimpleNamespace(model=root), root.get_submodule(site), role, None, role=PATCH)
        worker.site = site
        modules[rank] = worker
    return modules


def targets(census, modules, *, release=None):
    profile = census['profile']
    q4 = profile == 'q4'
    tp = census['tp']
    ordered = list(tp[0] + tp[1])
    ep = list(census['ep'])
    census.update(ep=ep, tp={i:list(g) for i,g in tp.items()})
    identities, sites = {}, {}
    for i, group in census['tp'].items():
        for ordinal, rank in enumerate(group):
            obj = modules[rank]
            replica = dict(engine=i, worker_rank=ordinal, world=ordered, rank=rank,
                           dp=[g[ordinal] for g in (tp[0], tp[1])], tp=group, ep=ep,
                           profile=profile, run=census['run'])
            cfg = dict(dp=2, tp_size=len(group), model_role='qkv' if q4 else 'index_query',
                       eager=True, asynchronous=True, prefix=True, capacity=8, pcp=1, dcp=1, pp=1,
                       dbo=False, ep_enabled=True, runner='v2' if q4 else 'v1',
                       external_kv=False, speculative=False, lora=False)
            x = identities[rank] = dict(boot=census['boots'][rank], rank=rank, replica=replica,
                    tp=group, ep=ep, software=dict(sha256='b'*64), plugin=False, measure=False,
                    profile=profile, eager=True, capacity=8, async_scheduling=True,
                    prefix=True, versions={}, runtime=cfg, hardware='cpu')
            if release is not None:
                x['model_release'] = release
                x['capacity'] = cfg['capacity'] = 32
                cfg.update(max_model_len=1048576, max_batched_tokens=4096)
            route = dict(group=group, model=profile, sources=SOURCES[profile], images=1,
                         operation='conv3d' if q4 else 'linear', reader=PATCH.reader(profile),
                         reset='local_encoder_cache')
            if release is not None:
                route.pop('sources')
                route['interface'] = INTERFACE[profile]
            owner = dict(layout='replicated_patch', rank=rank, ordinal=ordinal)
            operand = obj.before
            method = obj.adapter.__name__
            witness = location_identity(x,obj.site,method,owner,
                                        dict(operands=operand,role=PATCH.version,dispatch=route))
            sites[rank] = dict(ownership=owner,operands=operand,replica=operand,site=obj.site,
                    role=PATCH.key,method=method,dispatch=route,witness=witness)
    return identities, sites


class Pair:
    """Only the engines, transport and API gates are simulated."""
    def __init__(self, groups=BLUE, *, action='enable', refusal=None, modules=None, release=None):
        outcome = {'prepare':'no_write', 'apply':'rolled_back'}.get(refusal, 'applied')
        (self.ctx, self.census, self.boots, self.trace), options = evidence(
            groups, action, 'applied' if outcome == 'no_write' else outcome, visual=True)
        self.client = options['client']
        self.modules = bindings(groups) if modules is None else modules
        self.site = next(iter(self.modules.values())).site
        identities, sites = targets(self.census, self.modules, release=release)
        self.identity, self.sites = identities, sites
        self.target = visual_target(self.census, identities, sites, PATCH_CAST, software='b'*64)
        self.permit = 'c'*64 if action == 'enable' else None
        self.trace['reopen'].update(target=self.target.digest, outcome=outcome)
        self.refusal = refusal
        self.calls = []
        self.alter = {}
        self.block = {}
        self.done = set()
        if outcome == 'no_write':
            self.trace['no_write'] = self.trace.pop('applied')
        for phase, events in self.trace.items():
            if phase in ('ingress','reopen'):
                continue
            for event in events:
                event.update(site=self.site, name=PATCH_CAST, stage=phase,
                             target=self.target.digest, software=self.target.software,
                             tp=self.census['tp'][event['engine']], ep=self.census['ep'])
                if phase in ('release_ready','resume','verified'):
                    event.update(outcome=outcome)
                if phase == 'no_write':
                    event.pop('prefix_reset')
                    event.update(encoder_invalidated=False, mm_resets=0, encoder_resets=0)
                elif 'prefix_reset' in event:
                    event['prefix_reset'].update(aliases=0, duplicates=0, resets=1)
                for worker in event.get('workers', ()):
                    worker.update(self.common(event, phase), stage=phase)
                    if phase == 'drained':
                        # Idle cache entries are valid before a switch.
                        if groups != V:
                            worker['encoder']['caches']['encoder_outputs'] = 4

    def common(self, event, phase):
        fields = ('operation','launch','coordinator','port','site','name','ticket','engine','target','software')
        return dict(self.ctx.stamp(), stage=phase, **{k:event[k] for k in fields})

    def transaction(self, timeout=4):
        return DedicatedSwitch(self.ctx, self.census, self.boots, self.trace['ingress'],
                               self.client, target=self.target, permit=self.permit, timeout=timeout)

    def work(self, stage):
        out = []
        for event in reversed(self.trace['drained']):
            for rank in event['tp']:
                binding = self.modules[rank]
                row = dict(self.common(event, stage), ok=True, rank=rank,
                           boot=self.census['boots'][rank], binding=binding.key,
                           permit_checked_here=self.permit is not None, permit=self.permit)
                if stage == 'prepare':
                    row.update(unchanged=True, prepared=True)
                if self.refusal == stage and rank == self.census['tp'][1][-1]:
                    row.update(ok=False, refused=True, error='SECOND_DECLINED', settled=True)
                elif stage == 'apply':
                    row.update(binding.step('applied', self.ctx.stamp(), PATCH_CAST))
                    row['binding'] = binding.key
                out.append(row)
        return out

    async def exchange(self, stage, request):
        self.calls.append(stage)
        if stage in self.block:
            await self.block[stage].wait()
        if stage in ('prepare','apply'):
            reply = dict(workers=self.work(stage))
        elif stage == 'renderers':
            reply = dict(receipts=self.trace['reopen']['renderer'])
        elif stage == 'reopen':
            reply = self.trace[stage]
        else:
            reply = dict(events=self.trace[stage])
            if stage in ('drained','resume'):
                reply.update(broadcast=self.client[stage])
            if stage == 'drained':
                assert request['mode'] == 'wait' and request['clear_cache'] is False
            for event in reply['events']:
                if stage != 'reserve':
                    assert request['tickets'][event['engine']] == event['ticket']
                for w in event.get('workers', ()):
                    worker = self.modules[w['rank']]
                    if stage == 'drained':
                        w['binding'] = worker.key
                        w.update(worker.step('drained', self.ctx.stamp(), PATCH_CAST))
                    if stage == 'rolled_back':
                        w.update(worker.step('rolled_back', self.ctx.stamp(), PATCH_CAST))
                    if stage == 'no_write':
                        w.update(no_write_proven=True, prior_state_intact=True)
                    if stage != 'drained':
                        if worker.key is None:
                            w.update(worker.audit())
                        else:
                            w.update(binding_verified=worker.matches(), armed=worker.live is not None)
                        w.update(binding=worker.key)
        if stage in self.alter:
            self.alter[stage](reply)
        self.done.add(stage)
        return reply


class VisualReplicas(unittest.TestCase):
    def test_sources_are_not_part_of_the_new_grant_or_the_replica_contract(self):
        for groups in (BLUE, Q, V):
            pair = Pair(groups)
            ids, sites = targets(pair.census, pair.modules)

            def check_target():
                return visual_target(pair.census, ids, sites, PATCH_CAST, software='b'*64).digest

            def rebind():
                for rank, s in sites.items():
                    s['witness'] = location_identity(ids[rank], s['site'], s['method'], s['ownership'],
                        dict(operands=s['operands'], role=PATCH.version, dispatch=s['dispatch']))

            rank = groups[1][-1]
            last = sites[rank]
            model = pair.census['profile']
            key = next(iter(SOURCES[model]))
            last['dispatch']['sources'] = dict(SOURCES[model], **{key: 'c'*64})
            with self.assertRaisesRegex(ValueError, 'VISUAL_WITNESS'):
                check_target()
            rebind()
            legacy = check_target()
            for s in sites.values():
                s['upstream'] = dict(measured=s['dispatch'].pop('sources'))
                s['dispatch']['interface'] = INTERFACE[model]
            last['upstream']['unverified'] = [key]
            rebind()
            current = check_target()
            self.assertNotEqual(current, legacy)
            last['upstream']['measured'][key] = None
            self.assertEqual(check_target(), current)
            last['dispatch']['interface'] = 'unrelated.reader'
            rebind()
            with self.assertRaisesRegex(ValueError, 'PATCH_INTERFACE'):
                check_target()


class SwitchTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_binding_continues_until_clean(self):
        for groups in (BLUE, Q, V):
            pair = Pair(groups)
            def read():
                with torch.inference_mode():
                    result = {}
                    for i, binding in pair.modules.items():
                        image = binding.runner.model._process_image_input
                        if groups == V:
                            x = torch.linspace(-2, 2, 24).reshape(4, 6)
                            result[i] = image([x], [[2,2]])[0]
                        else:
                            x = torch.linspace(-2, 2, 4*512).reshape(4, 1, 2, 16, 16)
                            result[i] = image(x, [[1,1,2],[1,1,2]])
                    return result
            before = read()
            enable = pair.transaction()
            response = await enable.run(pair)
            self.assertEqual(response['exit_code'], 0, response)
            self.assertFalse(enable.sealed or response['qualification_granted'])
            for _ in range(2):
                self.assertTrue(all(not torch.equal(x, before[i]) for i,x in read().items()))
            for worker in pair.modules.values():
                self.assertEqual(worker.snapshot()['attempts']['hits'], 2)
                self.assertGreaterEqual(worker.snapshot()['readers'], 2)
            clean = Pair(groups, action='disable', modules=pair.modules)
            response = await clean.transaction().run(clean)
            self.assertEqual(response['exit_code'], 0, response)
            self.assertTrue(response['recovery_proven'])
            self.assertTrue(all(torch.equal(before[i], x) for i,x in read().items()))
            for w in pair.modules.values():
                self.assertTrue(w.audit()['bytes_verified'])
            for call in (pair, clean):
                self.assertEqual(call.calls, ['reserve','drained','prepare','apply','applied','renderers',
                                              'release_ready','resume','verified','reopen'])
            with self.assertRaisesRegex(ValueError, 'ALREADY_USED'):
                await enable.run(pair)

    async def test_no_write_and_partial_apply(self):
        for stage, outcome in [('prepare','no_write'), ('apply','rolled_back')]:
            for groups in (BLUE,Q,V):
                pair = Pair(groups, refusal=stage)
                tx = pair.transaction()
                response = await tx.run(pair)
                self.assertEqual(response['exit_code'], 4, response)
                self.assertTrue(response['recovery_proven'])
                self.assertEqual(response['outcome'], outcome)
                self.assertEqual(response['first_refusal']['rank'], groups[1][-1])
                self.assertFalse(tx.sealed)
                if stage == 'prepare':
                    self.assertNotIn('apply', pair.calls)
                    self.assertNotIn('renderers', pair.calls)
                else:
                    self.assertEqual(pair.calls.count('apply'), 1)
                    self.assertTrue(any(r['binding'] for r in tx.log['apply']['receipt']['workers']))
                    self.assertEqual(pair.calls.count('rolled_back'), 1)
                for w in pair.modules.values():
                    self.assertTrue(w.audit()['idle_audit'])

    async def test_each_refusal_is_scoped_and_complete(self):
        for phase, modify in [
            ('reserve', lambda r: r['events'][0].update(transition_ready=False)),
            ('reserve', lambda r: r['events'][1].update(waiting=1)),
            ('drained', lambda r: r['events'][0]['workers'][0]['encoder'].update(request_inputs=1)),
            ('drained', lambda r: r['events'][0].update(site='other')),
            ('prepare', lambda r: r['workers'].pop()),
            ('prepare', lambda r: r['workers'][0].pop('binding')),
            ('prepare', lambda r: r['workers'][1].update(permit='wrong')),
            ('prepare', lambda r: r['workers'][0].update(permit_checked_here=False)),
            ('prepare', lambda r: r['workers'][0].update(software='other')),
            ('apply', lambda r: r['workers'][1].update(target='foreign')),
            ('apply', lambda r: r['workers'][0].update(binding=('service','someone',2,PATCH_CAST))),
            ('apply', lambda r: r['workers'][0].update(permit='stale')),
            ('apply', lambda r: r['workers'][1].update(binding_verified=False)),
            ('apply', lambda r: r['workers'][1].update(generation=4)),
            ('prepare', lambda r: r['workers'][1].update(ticket='foreign')),
            ('apply', lambda r: r['workers'][1].update(boot='restarted')),
            ('apply', lambda r: r['workers'][1].update(ok=False)),
            ('applied', lambda r: r['events'][0]['prefix_reset'].update(duplicates=1)),
            ('applied', lambda r: r['events'][0]['prefix_reset'].update(aliases=False)),
            ('applied', lambda r: r['events'][0]['prefix_reset'].update(resets=2)),
            ('applied', lambda r: r['events'][0]['workers'][0]['encoder']['caches'].update(encoder_outputs=1)),
            ('applied', lambda r: r['events'][0].update(old_receiver_entries=1)),
            ('renderers', lambda r: r['receipts'].pop()),
            ('renderers', lambda r: r['receipts'][0].update(engine_broadcasts=1)),
            ('release_ready', lambda r: r['events'][0].update(same_binding_state=False)),
            ('release_ready', lambda r: r['events'][0].update(outcome='no_write')),
            ('resume', lambda r: r['events'][0]['control_sync'].update(completed=False)),
            ('verified', lambda r: r['events'][0].update(audit_matches=False)),
            ('reopen', lambda r: r['receipts'][1].update(ticket='other')),
        ]:
            with self.subTest(phase=phase):
                pair = Pair()
                pair.alter[phase] = modify
                tx = pair.transaction()
                response = await tx.run(pair)
                self.assertEqual(response['exit_code'], 5, response)
                self.assertTrue(tx.sealed and response['recovery_required'])
                self.assertEqual(pair.calls[-1], phase)
                with self.assertRaisesRegex(ValueError, 'ALREADY_USED'):
                    await tx.run(pair)
                self.assertEqual(pair.calls.count(phase), 1)

    async def test_rollback_and_clean_failure_never_release(self):
        for phase in ('rolled_back','apply'):
            if phase == 'rolled_back':
                pair = Pair(refusal='apply')
                pair.alter[phase] = lambda r: r['events'][0]['workers'][0].update(bytes_verified=False)
            else:
                original = Pair()
                self.assertEqual((await original.transaction().run(original))['exit_code'], 0)
                pair = Pair(action='disable', modules=original.modules, refusal='apply')
            tx = pair.transaction()
            response = await tx.run(pair)
            self.assertEqual(response['exit_code'], 5)
            self.assertTrue(tx.sealed)
            self.assertEqual(pair.calls[-1], phase)
            self.assertNotIn('resume', pair.calls)

    async def test_timeout_and_cancel_leave_late_peer_sealed(self):
        for stage in ('apply','resume'):
            for cancel in (False,True):
                pair = Pair()
                event = pair.block[stage] = asyncio.Event()
                tx = pair.transaction(3 if cancel else .15)
                result = asyncio.create_task(tx.run(pair))
                while stage not in pair.calls and not result.done():
                    await asyncio.sleep(.002)
                self.assertIn(stage, pair.calls)
                if cancel:
                    result.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await result
                else:
                    self.assertTrue((await result)['recovery_required'])
                self.assertTrue(tx.sealed)
                self.assertNotIn(stage, pair.done)
                event.set()
                await asyncio.gather(*tx.pending)
                self.assertIn(stage, pair.done)
                self.assertEqual(pair.calls[-1], stage)
                self.assertNotIn('reopen', pair.calls)
                self.assertTrue(tx.sealed)

    async def test_ordinary_client_cannot_write(self):
        pair = Pair()
        tx = pair.transaction()
        response = await tx.run(SimpleNamespace())
        self.assertIn('SCHEDULER_CONTROL_UNAVAILABLE', response['code'])
        self.assertFalse(tx.log)
        self.assertTrue(tx.sealed)

    async def test_missing_grant_and_changed_roster_block_before_reservation(self):
        for key in ('permit','launch','api','ep','tp','boots'):
            pair = Pair(Q)
            if key == 'permit':
                pair.permit = None
            elif key == 'launch':
                pair.census['operation'] = 'changed'
            elif key == 'api':
                pair.census['api_roster'][1]['pid'] += 1
            elif key == 'ep':
                pair.census['ep'].reverse()
            elif key == 'tp':
                pair.census['tp'][0].reverse()
            else:
                pair.census['boots'][Q[1][0]] = 'different'
            with self.assertRaises(ValueError):
                pair.transaction()
            self.assertFalse(pair.calls)

    async def test_distinct_targets_and_operands(self):
        from fault_injection.b3.service_catalogue import PATCH_NAMES
        for groups in (BLUE,Q,V):
            pair = Pair(groups)
            ids, sites = targets(pair.census, pair.modules)
            if groups != V:
                self.assertEqual(len({visual_target(pair.census, ids, sites, n, software='b'*64).digest
                                      for n in PATCH_NAMES}), 4)
            rank = groups[1][0]
            for key in ('dispatch','reader','boot','weight','site','digest','source','async','group','engine'):
                x, y = deepcopy((ids,sites))
                if key == 'dispatch':
                    y[rank]['dispatch']['group'] = list(groups[0])
                elif key == 'reader':
                    y[rank]['dispatch']['reader'] = 'wrong'
                elif key == 'boot':
                    x[rank]['boot'] = 'restarted'
                elif key == 'weight':
                    y[rank]['operands']['weight'] = 'different'
                elif key == 'site':
                    y[rank]['site'] = 'other'
                elif key == 'digest':
                    y[rank]['witness'] = y[groups[0][0]]['witness']
                elif key == 'source':
                    y[rank]['dispatch']['sources'] = {}
                elif key == 'async':
                    x[rank]['runtime']['asynchronous'] = False
                elif key == 'group':
                    x[rank]['replica']['dp'].reverse()
                else:
                    x[rank]['replica']['engine'] = 0
                with self.subTest(key=key), self.assertRaises((ValueError,RuntimeError)):
                    visual_target(pair.census, x, y, PATCH_CAST, software='b'*64)
