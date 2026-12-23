"""CPU replay of paired saturation through the dedicated control plane.

Collect the local sessions serially because the NPU substitutes are process
global.  Only the RPC transport is simulated when replaying their receipts.
"""
import base64
from copy import deepcopy
from io import BytesIO
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import zlib

from dcatpfi_tools import service_dedicated as control
from dcatpfi_tools import service_ep_wire as wire
from dcatpfi_tools.service_combined import Pair
from dcatpfi_tools.service_dedicated_worker import COMBINED_SITE
from dcatpfi_tools.service_discovery import snapshot
from dcatpfi_tools.service_replicas import ReplicaDiscovery, merge_views
from dcatpfi_tools.service_socket import MAX_RESPONSE
from fault_injection.b3 import service_combined_scope as scope
from fault_injection.b3.service_admission import permit
from fault_injection.b3.service_expert_layers import PREFIX_SOURCE, decode_frame
from fault_injection.b3.service_expert_pages import partition
import test_combined_session as local_session
from test_dedicated_wide import TwoEngines, in_process
from test_projection_manifest import release
from test_service_replicas import MockCore


OWNER = 'dcat-' + 'd' * 32
ON, OFF = 'a' * 32, 'b' * 32
NAME = local_session.NAME


def receipts(engine, local, fused=(), *, joint=False, steps=1):
    worker = local_session.Combined()
    try:
        from dcatpfi_tools import service_combined as bridge
        worker.both_sources=bridge.CONTRACTS[NAME].mode=='previous_scale'
        worker.build(engine,local,declared=True,fused=fused,joint=joint)
        worker.stamp['owner'] = worker.off['owner'] = worker.hold['key'][1] = OWNER
        worker.hold['operation'] = ON
        edge=worker.both_sources
        pair = bridge.bind(worker.e.target.inventory) if edge else Pair(worker.linear,worker.e.target.inventory)
        worker.hold['key'][3]=NAME
        site = pair.receipt(NAME)
        result = NS(identity=pair.linear.identity, site=site, key=worker.hold['key'])
        if edge:
            result.startup=bridge.startup(NS(_dcat_producers=worker.e.target.inventory))

        def step(obj, phase, active=True):
            return obj.worker_step(phase, worker.stamp if active else worker.off,
                                   NAME, operation=ON if active else OFF)

        # The refusing Worker remains prepared. Peers have already installed
        # both branches. Neither can have served business before rollback.
        previous = pair.session(site)
        step(previous, 'drained')
        if not (engine and local):
            step(previous, 'applied')
        result.rollback = step(previous, 'rolled_back')
        result.idle = previous.audit()

        session = pair.session(site) if edge else worker.pair
        result.prepare = step(session, 'drained')
        result.commit = step(session, 'applied')
        try:
            result.start = session.worker_status()
            batch = (NS(length=1, total_num_scheduled_tokens=1, num_scheduled_tokens={'idle': 1})
                     if engine else worker.schedule)
            if edge:
                from test_combined_modes import scale_forward
                scale_forward(worker,False)
            else:
                for _ in range(steps):
                    worker.runner.execute_model(batch, dummy_run=bool(engine))
            result.read = session.worker_status()
        finally:
            result.stop = step(session, 'drained', False)
            result.clean = step(session, 'applied', False)
        result.audit = session.audit()
        return result
    finally:
        worker.doCleanups()


class Engines(TwoEngines):
    def __init__(self, items, fault):
        MockCore.__init__(self, len(items[0].identity['tp']))
        self.args.api_server_count = 1
        self.items = {item.identity['rank']: item for item in items}
        self.groups = tuple(dict.fromkeys(tuple(i.identity['tp']) for i in items))
        self.last = self.groups[1][-1]
        self.fault = fault
        self.paused = self.executed = False
        self.barriers = 0
        self.active = set()

    def worker(self, engine, local, stage, data):
        rank = self.groups[engine][local]
        item = self.items[rank]
        x = item.identity
        row = dict(stage=stage, rank=rank, boot=x['boot'], run=x['replica']['run'], engine=engine, ok=True)
        if stage == 'identity':
            return dict(row, identity=x, combined_startup=getattr(item,'startup',item.site))
        assert data['boots'][str(rank)] == x['boot']
        if stage == 'resolve':
            site = dict(item.site, site=COMBINED_SITE, witness=item.site['binding'])
            try:
                site['permit'] = permit(NAME, site['witness'], rank, self.items, data['boots'])
            except ValueError as exc:
                site['reason'] = str(exc)
            return dict(row, sites={NAME: site})
        assert stage == 'status'
        binding, report = None, dict(idle=True, pins=0)
        if rank in self.active:
            binding, report = item.key, deepcopy(item.read if self.executed else item.start)
            if rank == self.last and self.executed and self.fault == 'stale':
                report['branches']['expert']['epoch'] = '0' * 64
        return dict(row, trace=None, synchronized=True, encoder=self.encoder(), binding=binding, report=report)

    def step(self, engine, rank, phase, data):
        item = self.items[rank]
        stamp = data['stamp']
        enabling = stamp['action'] == 'enable'
        assert self.paused and data['name'] == NAME and data['site'] == COMBINED_SITE
        assert [stamp['service'], stamp['owner'], stamp['generation'], NAME] == item.key
        assert data['operation'] == (ON if enabling else OFF)
        row = dict(stamp, operation=data['operation'], stage=phase, engine=engine, rank=rank,
                   boot=item.identity['boot'], name=NAME, site=COMBINED_SITE, synchronized=True,
                   encoder=self.encoder(), ok=True)
        if enabling and phase in ('drained', 'applied'):
            witness = item.site['binding']
            assert data['witnesses'][str(rank)] == witness
            grant = permit(NAME, witness, rank, self.items, data['boots'])
            assert grant == data['permit']
            row.update(permit=grant, witness=witness)
        if rank == self.last and phase == self.fault:
            row.update(ok=False, refused=True, error='SECOND_DECLINED')
        elif phase == 'drained':
            row.update(deepcopy(item.prepare if enabling else item.stop))
            if rank == self.last and self.fault == 'different_copy':
                row['branches']['qsa']['unmodified']['index_sha256'] = '0' * 64
        elif phase == 'applied' and enabling:
            self.active.add(rank)
            row.update(deepcopy(item.commit))
        elif phase == 'applied':
            self.active.remove(rank)
            row.update(deepcopy(item.clean))
            if rank == self.last and self.fault == 'audit':
                row['branches']['expert']['bytes_verified'] = False
        elif phase == 'rolled_back':
            self.active.discard(rank)
            row.update(deepcopy(item.rollback))
        elif phase == 'no_write':
            row.update(no_write_proven=True)
        else:
            assert phase == 'verify'
            if rank in self.active:
                row.update(binding_verified=True)
            else:
                row.update(deepcopy(item.idle if enabling else item.audit))
        if rank == self.last and self.fault in ('omit_apply','omit_rollback','omit_audit'):
            if phase=='applied' and enabling:
                del row['branches']['expert']
            if (phase=='rolled_back' and self.fault=='omit_rollback'
                    or phase=='verify' and self.fault=='omit_audit'):
                del row['branches']['expert']
        row['binding'] = item.key if rank in self.active else None
        return row


class CombinedControl(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(scope, 'installed', side_effect=release):
            cls.items = [receipts(e, i) for e in range(2) for i in range(2)]

    async def start(self, fault=None):
        self.sim = sim = Engines(self.items, fault)
        self.root = root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.grant = root / 'permit.json'
        self.enterContext(patch.dict(os.environ, DCAT_SERVICE_PROFILE='q4', DCAT_DISCOVERY_RUN_ID=self.items[0].key[0],
                                     DCAT_DEDICATED_TASK='q4-combined', DCAT_DEDICATED_DP='isolated-q4-2x2',
                                     DCAT_SERVICE_TRIAL_FILE=str(self.grant)))
        if hasattr(self.items[0],'startup'):
            os.environ.pop('DCAT_DEDICATED_TASK')
        self.enterContext(patch.object(scope, 'installed', side_effect=release))
        self.enterContext(patch.object(control, 'lease', in_process))
        self.enterContext(patch('fault_injection.b3.service_worker.software', return_value=self.items[0].identity['software']))
        local = ReplicaDiscovery(sim, sim.args)
        await local.start()
        census = merge_views(json.loads(json.dumps([await snapshot(local, [NAME], phase='startup')])))
        control.save(root / 'open', dict(run=census['run']))
        self.gate = gate = NS(root=root, local=local, index=0, confirm=sim.confirm, quarantined=False, inflight=0)
        gate.abort = lambda error: setattr(gate, 'quarantined', True)
        self.ctrl = control.PairedControl(gate, census)
        self.assertEqual(self.ctrl.groups, sim.groups)
        self.assertIn('binding', self.ctrl.combined_startup)
        witnesses = {str(r): obj.site['binding'] for r, obj in sim.items.items()}
        self.statement = dict(scope='isolated-development', boots=local.boots, expires=int(time.time()) + 120,
                              targets={NAME: witnesses})

    async def issue(self, action, **payload):
        # Replay the exact activation epoch that generated the EP frames.
        with patch.object(control, 'secrets', NS(token_hex=lambda n: ON if action == 'enable' else OFF)):
            result = await self.ctrl.command(action, payload)
        return json.loads(json.dumps(result))

    async def enable(self):
        self.grant.write_text(json.dumps(self.statement), encoding='utf-8')
        self.grant.chmod(0o400)
        try:
            return await self.issue('enable', name=NAME, owner=OWNER)
        finally:
            self.grant.chmod(0o600)
            self.grant.unlink()

    async def test_previous_scale_two_tp_groups(self):
        from test_declared_service import Declared
        from dcatpfi_tools import service_combined as bridge
        from fault_injection.b3.service_catalogue import SCALE_PREDECESSOR
        case=Declared()
        case.setUp()
        self.addCleanup(case.doCleanups)
        case.select(case.doc)
        self.enterContext(patch.object(sys.modules[__name__],'NAME',SCALE_PREDECESSOR))
        self.enterContext(patch.object(sys.modules[__name__],'COMBINED_SITE',bridge.site(NAME)))
        self.enterContext(patch.object(scope,'installed',side_effect=release))
        self.items=[receipts(e,i) for e in range(2) for i in range(2)]
        await self.start()
        self.assertEqual((await self.issue('enable',name=NAME,owner=OWNER))['exit_code'],4)
        opened=await self.enable()
        self.assertEqual(opened['exit_code'],0,str(opened)[:400])
        self.assertEqual(self.ctrl._active_plan.roles,('qsa',))
        self.assertNotIn('expert',opened['evidence']['readers'])
        self.sim.executed=True
        status=await self.issue('status')
        self.assertEqual(status['exit_code'],0,str(status)[:400])
        self.assertEqual(status['combined']['effective_tokens'],12)
        self.assertNotIn('ep_status_samples',status)
        for r in status['ranks']:
            self.assertEqual(r['value']['recipe']['execution_scope'],'bound_shared_scale_edges')
            self.assertEqual(r['value']['report']['branches']['qsa']['events']['cross_changed'],10)
        active=opened['active_key']
        wrong=deepcopy(active)
        wrong['key'][2]+=1
        self.assertEqual((await self.issue('clean',expected=wrong))['exit_code'],4)
        closed=await self.issue('clean',expected=active)
        self.assertEqual(closed['exit_code'],0,str(closed)[:400])
        self.assertEqual(closed['evidence']['combined'],status['combined'])
        self.assertTrue(closed['recovery_proven'])
        self.assertFalse(self.sim.active or self.gate.quarantined)

    async def test_one_grant_one_generation_two_consumers_and_one_clean(self):
        await self.start()
        denied = await self.issue('enable', name=NAME, owner=OWNER)
        self.assertEqual(denied['exit_code'], 4)
        self.assertEqual(self.sim.barriers, 0)
        opened = await self.enable()
        self.assertEqual(opened['exit_code'], 0, opened.get('code'))
        self.assertEqual(opened['evidence']['combined']['effective_tokens'], 0)
        active = opened['active_key']
        self.assertEqual(active['key'], self.items[0].key)
        self.assertEqual(self.sim.active, set(self.ctrl.members))
        self.sim.executed = True
        status = await self.issue('status')
        self.assertEqual(status['exit_code'], 0, status.get('code'))
        summary = status['combined']
        self.assertEqual(summary['effective_tokens'], 3)
        self.assertEqual([v['rank'] for v in summary['members']], list(self.ctrl.members))
        for row in summary['members']:
            self.assertGreater(row['expert_changed_calls'], 0)
            if row['rank'] in self.sim.groups[1]:
                self.assertGreater(row['remote_to_idle'], 0)
                self.assertEqual(row['qsa_reads'], 0)
            else:
                self.assertGreater(row['qsa_changed_reads'], 0)
        old = deepcopy(active)
        old['key'][2] += 1
        self.assertEqual((await self.issue('clean', expected=old))['exit_code'], 4)
        self.assertEqual(self.sim.active, set(self.ctrl.members))
        closed = await self.issue('clean', expected=active)
        self.assertEqual(closed['exit_code'], 0, closed.get('code'))
        self.assertEqual(closed['evidence']['combined'], summary)
        self.assertTrue(closed['recovery_proven'])
        self.assertFalse(self.sim.active or self.gate.quarantined)
        self.assertEqual(self.sim.log.count('resume_scheduler'), 2)

    async def test_fused_pairs_excluded_before_the_grant(self):
        _,doc=release()
        layers=next(f['layers'] for f in doc['models']['q4']['families'] if f['role']=='qkv')
        for excluded in (layers[:1],layers):
            with patch.object(scope,'installed',side_effect=release):
                self.items=[receipts(e,i,excluded) for e in range(2) for i in range(2)]
            await self.start()
            opened=await self.enable()
            self.assertEqual(opened['exit_code'],0,opened.get('code'))
            self.sim.executed=True
            status=await self.issue('status')
            self.assertEqual(status['exit_code'],0,status.get('code'))
            summary=status['combined']
            self.assertEqual(summary['missing'][0]['layers'],excluded)
            self.assertEqual(sum(r['qsa_reads'] for r in summary['members']),4*(len(layers)-len(excluded)))
            self.assertTrue(all(r['expert_reads']>0 for r in summary['members']))
            closed=await self.issue('clean',expected=opened['active_key'])
            self.assertEqual(closed['exit_code'],0,closed.get('code'))
            self.assertTrue(closed['recovery_proven'])
            self.assertFalse(self.sim.active or self.gate.quarantined)

    async def test_idle_member_missing_joint_counters_cannot_prove_clean(self):
        _, doc = release()
        layers = next(f['layers'] for f in doc['models']['q4']['families'] if f['role'] == 'qkv')
        with patch.object(scope, 'installed', side_effect=release):
            self.items = [receipts(e, i, layers[:1], joint=True) for e in range(2) for i in range(2)]
        await self.start()
        opened = await self.enable()
        self.assertEqual(opened['exit_code'], 0, opened.get('code'))
        self.sim.executed = True
        status = await self.issue('status')
        self.assertEqual(status['exit_code'], 0, status.get('code'))
        idle = self.sim.items[self.sim.last].clean['final']['branches']['qsa']
        self.assertEqual(list(idle['joint_reads'].values()), [0])
        del idle['joint_reads']
        closed = await self.issue('clean', expected=opened['active_key'])
        self.assertEqual(closed['exit_code'], 5)
        self.assertTrue(closed['recovery_required'] and self.gate.quarantined)
        self.assertFalse((self.root / 'open').exists())

    async def test_changed_deployment_plan_rejected_before_cleanup_release(self):
        from dataclasses import replace
        await self.start()
        opened = await self.enable()
        plan = self.ctrl._active_plan
        self.assertEqual(tuple(r for r, _ in plan.members), self.ctrl.members)
        self.ctrl._active_plan = replace(plan, targets=plan.targets[:-1] + ('wrong',))
        closed = await self.issue('clean', expected=opened['active_key'])
        self.assertEqual(closed['exit_code'], 5)
        self.assertIn('COMBINED_PLAN_DRIFT', closed['code'])
        self.assertTrue(self.gate.quarantined and closed['recovery_required'])
        self.assertFalse((self.root / 'open').exists())
        self.assertEqual(self.sim.log.count('resume_scheduler'), 1)

    async def test_only_one_branch_permitted(self):
        await self.start()
        item = self.items[-1]
        self.statement['targets'][NAME][str(item.identity['rank'])] = item.site['expert']['ticket']
        self.assertEqual((await self.enable())['exit_code'], 4)
        self.assertFalse(self.sim.active or self.sim.barriers)

    async def test_reject_partial_scope_even_with_combined_binding(self):
        await self.start()
        result = await self.issue('enable', name=NAME, owner=OWNER, target_filter={'module_glob': '*'})
        self.assertEqual(result['code'], 'COMBINED_PARTIAL_SELECTION')
        self.assertFalse(self.sim.active or self.sim.barriers)

    async def test_second_group_index_copy_drift_is_rejected_before_commit(self):
        await self.start('different_copy')
        result = await self.enable()
        self.assertEqual(result['outcome'], 'no_write')
        self.assertIn('QSA_REPLICA_CONTENT', result['evidence']['first_refusal']['error'])
        self.assertTrue(result['recovery_proven'])
        self.assertNotIn('applied', self.sim.log)
        self.assertFalse(self.sim.active or self.gate.quarantined)

    async def test_explicit_second_refusal_rolls_back_same_generation(self):
        await self.start('applied')
        reply = await self.enable()
        self.assertEqual(reply['exit_code'], 4, reply.get('code'))
        self.assertEqual(reply['outcome'], 'rolled_back')
        self.assertEqual(reply['evidence']['first_refusal']['rank'], self.sim.last)
        self.assertEqual(self.sim.log.count('rolled_back'), 1)
        self.assertTrue(reply['recovery_proven'])
        self.assertFalse(self.sim.active or self.gate.quarantined or self.ctrl.current)

    async def test_missing_install_branch_never_redefines_expected_roles(self):
        await self.start('omit_apply')
        reply = await self.enable()
        self.assertEqual(reply['outcome'], 'rolled_back')
        self.assertTrue(reply['recovery_proven'])
        self.assertFalse(self.sim.active or self.ctrl.current)
        self.assertIn('COMBINED_INSTALL_BRANCHES', reply['evidence']['first_refusal']['error'])

    async def test_missing_rollback_branch_keeps_traffic_closed(self):
        await self.start('omit_rollback')
        reply = await self.enable()
        self.assertTrue(reply['recovery_required'] and self.gate.quarantined)
        self.assertNotIn('resume_scheduler', self.sim.log)

    async def test_missing_audit_branch_keeps_traffic_closed(self):
        await self.start('omit_audit')
        reply = await self.enable()
        self.assertTrue(reply['recovery_required'] and self.gate.quarantined)
        self.assertNotIn('resume_scheduler', self.sim.log)

    async def test_second_engine_missing_result_keeps_gate_closed(self):
        await self.start('missing')
        reply = await self.enable()
        self.assertEqual(reply['exit_code'], 5, reply.get('code'))
        self.assertEqual(reply['evidence']['unverified_replies']['stage'], 'applied')
        self.assertTrue(self.gate.quarantined and reply['recovery_required'])
        self.assertFalse((self.root / 'open').exists())
        self.assertNotIn('rolled_back', self.sim.log)
        self.assertNotIn('resume_scheduler', self.sim.log)

    async def test_stop_requires_both_audits(self):
        await self.start('audit')
        opened = await self.enable()
        self.assertEqual(opened['exit_code'], 0, opened.get('code'))
        self.sim.executed = True
        closed = await self.issue('clean', expected=opened['active_key'])
        self.assertEqual(closed['exit_code'], 5)
        self.assertTrue(closed['recovery_required'] and self.gate.quarantined)
        self.assertFalse((self.root / 'open').exists())

    async def test_mixed_epoch_rejected_by_real_join(self):
        await self.start('stale')
        opened = await self.enable()
        self.assertEqual(opened['exit_code'], 0, opened.get('code'))
        self.sim.executed = True
        status = await self.issue('status')
        self.assertEqual(status['exit_code'], 5)
        self.assertNotIn('combined', status)
        self.assertTrue(status['status_unknown'] and self.gate.quarantined)

    def assert_pages(self, action, receipt):
        raw = wire._json(receipt)
        self.assertGreater(len(raw), MAX_RESPONSE)
        head, *pages = wire.segments(action, raw, MAX_RESPONSE)
        self.assertTrue(all(len(chunk) <= MAX_RESPONSE for chunk in (head, *pages)))
        body = b''.join(pages)
        self.assertEqual(wire.read_pages(BytesIO(body), action, json.loads(head), MAX_RESPONSE), receipt)
        with self.assertRaisesRegex(ValueError, 'SERVICE_INCOMPLETE_REPLY_CHECK_STATUS'):
            wire.read_pages(BytesIO(body[:-1]), action, json.loads(head), MAX_RESPONSE)

    async def test_large_expert_only_after_reviewed_exclusions(self):
        _,doc=release()
        layers=next(f['layers'] for f in doc['models']['q4']['families'] if f['role']=='qkv')
        with patch.object(scope,'installed',side_effect=release):
            self.items=[receipts(e,i,layers) for e in range(2) for i in range(2)]
        await self._large_cycle(reduced=True)

    async def test_one_large_status_and_one_compacted_clean_including_short_reads(self):
        await self._large_cycle(reduced=False)

    async def _large_cycle(self, *, reduced):
        await self.start()
        opened = await self.enable()
        self.assertEqual(opened['exit_code'], 0, opened.get('code'))
        self.sim.items = deepcopy(self.sim.items)
        for item in self.sim.items.values():
            # Stress the actual 8 MiB limit by flushing zlib more frequently.
            # This changes only the wire length. Keep all raw layer bytes,
            # SHA values, scheduler steps, paths and readers identical.
            ep = item.read['branches']['expert']
            for frame in ep['frames']:
                raw = decode_frame(frame)
                z = zlib.compressobj(0)
                chunks = (z.compress(raw[i:i+2]) + z.flush(zlib.Z_SYNC_FLUSH) for i in range(0, len(raw), 2))
                frame['data'] = base64.b64encode(b''.join(chunks) + z.flush()).decode('ascii')
                self.assertEqual(decode_frame(frame), raw)
            pages = partition(ep['frames'])
            if len(pages) > 1:
                ep['column_pages'] = pages
            final = item.clean['final']['branches']['expert']
            final.update(frames=deepcopy(ep['frames']))
            if len(pages) > 1:
                final['column_pages'] = pages
        self.sim.executed = True
        status = await self.issue('status')
        self.assertEqual(status['exit_code'], 0, status.get('code'))
        self.assert_pages('status', status)
        if reduced:
            summary = status['combined']
            self.assertEqual(summary['planned_roles'], ['expert'])
            for change in (dict(planned_roles=['qsa','expert']), dict(missing=[])):
                with self.assertRaisesRegex(ValueError, 'SERVICE_INCOMPLETE_REPLY_CHECK_STATUS'):
                    wire._reports('status', dict(status,combined=dict(summary,**change)))
        else:
            del status['ranks'][0]['value']['report']['branches']['qsa']
            with self.assertRaisesRegex(ValueError, 'SERVICE_INCOMPLETE_REPLY_CHECK_STATUS'):
                wire._reports('status', status)
        closed = await self.issue('clean', expected=opened['active_key'])
        self.assertEqual(closed['exit_code'], 0, closed.get('code'))
        self.assertEqual(closed['evidence']['combined'], status['combined'])
        for row in closed['evidence']['prepared_workers']:
            ep = row['report']['branches']['expert']
            self.assertEqual(ep['frame_source'], PREFIX_SOURCE)
            self.assertTrue(all('data' not in f for f in ep['frames']))
        self.assert_pages('clean', closed)
        self.assertEqual(self.sim.log.count('applied'), 2)
