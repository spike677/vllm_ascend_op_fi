"""CPU tests for the installed combined Worker RPC. No controller or device approval."""
import inspect
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import test_combined_session as cs
from test_service_replicas import group, parallel
from dcatpfi_tools import service_dedicated_worker as worker


class WorkerRPC(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = cs.four_worker_cycle()

    def prepare(self, engine=0, local=0, *, default=False, fused=()):
        self.rig = rig = cs.Combined()
        self.addCleanup(rig.doCleanups)
        rig.build(engine,local,declared=True,fused=fused)
        self.member = rpc = worker.DedicatedWorker()
        inv = rig.e.target.inventory
        rpc.model_runner = runner = rig.runner
        rpc._dcat_service_identity = x = inv.identity
        self.rank = x['rank']
        groups = x['replica']
        rpc.rank = groups['worker_rank']
        runner.vllm_config.parallel_config = parallel(len(groups['tp']),engine)
        runner.reset_encoder_cache = lambda:None
        runner.encoder_cache = NS(encoder_outputs={},mm_features={})
        self.path = Path(self.enterContext(TemporaryDirectory())).resolve() / 'permit.json'
        self.enterContext(patch.dict(os.environ,DCAT_DEDICATED_TASK='q4-combined',
            DCAT_DISCOVERY_RUN_ID=groups['run'], DCAT_SERVICE_PROFILE='q4',
            DCAT_DEDICATED_DP='isolated-q4-2x2', DCAT_SERVICE_TRIAL_FILE=str(self.path)))
        if default:
            os.environ.pop('DCAT_DEDICATED_TASK', None)
        state = sys.modules['vllm.distributed.parallel_state']
        for label in ('world','tp','dp','ep'):
            seen=getattr(state,'get_'+label+'_group')()
            expected=group(groups[label],self.rank)
            self.assertEqual(seen.ranks,expected.ranks)
            self.assertEqual(seen.rank_in_group,expected.rank_in_group)
        rpc._dcat_projection_cache=(inv.cache,None)
        self.enterContext(patch.object(cs.scope,'installed',side_effect=cs.release))
        with patch('dcatpfi_tools.service_discovery.projection_start'):
            identity=rpc.dcat_service('identity',{})
        self.startup=identity['combined_startup']
        if default:
            self.startup_by_name = self.startup
            self.assertEqual(set(self.startup), set(worker.scope()))
            self.startup = self.startup[cs.NAME]
        self.assertNotIn('reason',self.startup)
        self.assertEqual(rpc._dcat_combined[0].linear.signature,inspect.signature(runner.execute_model))
        self.assertEqual(self.startup, rpc._dcat_combined[0].receipt())
        self.boots={str(x['rank']):x['boot'] for x in self.reference.identities}
        self.witnesses={str(s['rank']):s['binding'] for s in self.reference.sites}
        self.witnesses[str(self.rank)] = self.startup['binding']

    def resolve(self):
        return self.member.dcat_service('resolve',dict(names=[cs.NAME],boots=self.boots))['sites'][cs.NAME]

    def grant(self, **changes):
        grant=dict(scope='isolated-development',boots=self.boots,
                   targets={cs.NAME:self.witnesses},expires=int(time.time())+500)
        grant.update(changes)
        if self.path.exists():
            self.path.chmod(0o600)
        self.path.write_text(json.dumps(grant),encoding='utf-8')
        if os.name!='nt':
            self.path.chmod(0o400)
        return self.resolve()

    def step(self,stage,*,disable=False,**changes):
        stamp = self.rig.off if disable else self.rig.stamp
        data = dict(stamp=stamp,boots=self.boots,name=cs.NAME,site=worker.COMBINED_SITE,
                    operation='off' if disable else 'op',outcome='disable' if disable else 'enable')
        if not disable:
            data.update(witnesses=self.witnesses,permit=self.site['permit'])
        data.update(changes)
        self.rig.hold.update(stage=stage,action=stamp['action'],operation=data['operation'])
        return self.member.dcat_visual_step(stage,data)

    def test_service_with_fully_merged_projections(self):
        _,doc=cs.release()
        layers=next(f['layers'] for f in doc['models']['q4']['families'] if f['role']=='qkv')
        self.prepare(default=True,fused=layers)
        for name,facts in self.startup_by_name.items():
            self.assertNotIn('qsa',facts)
            self.assertEqual([r['layer'] for r in facts['excluded_pairs']],layers)
            self.assertIn('expert',facts)
        self.site=self.grant()
        self.assertIn('permit',self.site)
        for stage in ('drained','applied'):
            receipt=self.step(stage)
            self.assertTrue(receipt['ok'],receipt.get('error'))
        self.assertTrue(self.step('verify')['binding_verified'])
        self.rig.runner.execute_model(self.rig.schedule)
        status=self.member.dcat_service('status',dict(boots=self.boots))['report']
        self.assertEqual(set(status['branches']),{'expert'})
        self.assertEqual(status['branches']['expert']['completed_steps'],1)
        self.assertTrue(self.step('drained',disable=True)['ready'])
        self.assertEqual(self.step('applied',disable=True)['final'],status)
        self.assertTrue(self.step('verify',disable=True)['idle_audit'])

    def test_changed_fusion_after_discovery(self):
        _,doc=cs.release()
        i=next(f['layers'][0] for f in doc['models']['q4']['families'] if f['role']=='qkv')
        self.prepare(default=True,fused=[i])
        layout=self.member._dcat_combined[0].linear.cache
        self.assertEqual(len(self.startup['qsa']['dispatch']['readers']),9)
        self.assertIn('SERVICE_READ_ONLY',self.resolve()['reason'])
        layout.pins['qkv',i].parents[0].main_qkv_size+=1
        result=self.resolve()
        self.assertNotIn('permit',result)
        self.assertIn('FUSION_CHANGED',result['reason'])
        self.assertFalse(hasattr(self.member,'_dcat_binding'))

    def test_union_grant_and_clean_without_renewal(self):
        self.prepare()
        facts = self.resolve()
        self.assertIn('SERVICE_READ_ONLY',facts['reason'])
        self.assertEqual(facts['witness'],self.startup['binding'])
        self.site = self.grant()
        self.assertIn('permit',self.site)
        start=self.step('drained')
        self.assertTrue(start['ok'], start.get('error'))
        self.assertIsNone(start['binding'])
        armed=self.step('applied')
        self.assertTrue(armed['ok'], armed.get('error'))
        self.assertEqual(armed['binding'],self.reference.key)
        self.assertTrue(self.step('verify')['binding_verified'])
        self.rig.runner.execute_model(self.rig.schedule)
        status=self.member.dcat_service('status',dict(boots=self.boots))['report']
        self.assertGreater(status['pins'],0)
        self.assertFalse(status['idle'])
        self.assertEqual(status['branches']['qsa']['readers'],20)
        self.assertEqual(status['branches']['expert']['completed_steps'],1)
        self.path.unlink()
        self.assertTrue(self.step('drained',disable=True)['ready'])
        end=self.step('applied',disable=True)
        self.assertEqual(end['operation'],'off')
        self.assertEqual(end['final'],status)
        for label,item in end['branches'].items():
            self.assertNotIn('final',item)
            self.assertEqual(item['operands'],start['branches'][label]['unmodified'])
        final=self.step('verify',disable=True)
        self.assertTrue(final['idle_audit'])
        self.assertEqual(final['report'],dict(idle=True,pins=0))
        self.assertIs(self.rig.runner.execute_model,self.rig.base)

    def test_branch_only_and_between_phase_revocation(self):
        self.prepare()
        partial={str(s['rank']):s['expert']['witness'] for s in self.reference.sites}
        partial[str(self.rank)] = self.startup['expert']['witness']
        self.assertIn('TRIAL_TARGET',self.grant(targets={cs.NAME:partial})['reason'])
        self.site=self.grant()
        self.assertTrue(self.step('drained')['ready'])
        self.path.unlink()
        self.assertTrue(self.step('applied')['refused'])
        undo=self.step('rolled_back')
        self.assertTrue(undo['idle_audit'])
        self.assertTrue(undo['final']['idle'])
        self.assertEqual(undo['final']['pins'],0)
        self.assertTrue(self.step('verify')['report']['idle'])
        self.assertIs(self.rig.runner.execute_model,self.rig.base)

    def test_rollback_after_partial_second_install(self):
        self.prepare()
        self.site=self.grant()
        self.assertTrue(self.step('drained')['ready'])
        self.rig.fixture.dp.reduce_scatter=None
        failed=self.step('applied')
        self.assertTrue(failed['refused'])
        self.assertIn('D032_BUSY',failed['error'])
        self.assertIs(self.rig.runner.execute_model,self.rig.base)
        self.path.unlink()
        undo=self.step('rolled_back')
        self.assertTrue(undo['idle_audit'])
        self.assertEqual(undo['final']['operation'],'op')
        self.assertGreater(undo['final']['branches']['qsa']['pins'],0)
        self.assertEqual(undo['final']['branches']['expert']['pins'],0)
        self.assertTrue(self.step('verify',outcome='rolled_back')['report']['idle'])
        with self.assertRaisesRegex(ValueError,'DUPLICATE_OR_STALE_STEP'):
            self.step('rolled_back')

    def test_other_member_refuses_and_later_reopen(self):
        self.prepare()
        self.site=self.grant()
        for generation in (1,2):
            self.rig.stamp['generation']=generation
            self.rig.hold['key'][2]=generation
            self.assertTrue(self.step('drained')['ready'])
            self.assertTrue(self.step('applied')['armed'])
            self.assertTrue(self.step('rolled_back')['idle_audit'])
            observed=self.step('verify',outcome='rolled_back')
            self.assertIsNone(observed['binding'])
            self.assertTrue(observed['report']['idle'])

    def test_no_write_after_group_preparation(self):
        self.prepare()
        self.site=self.grant()
        self.assertTrue(self.step('drained')['ready'])
        undo=self.step('no_write')
        self.assertTrue(undo['no_write_proven'] and undo['idle_audit'])
        self.assertIsNone(self.step('verify',outcome='no_write')['binding'])
        self.assertIs(self.rig.runner.execute_model,self.rig.base)

    def test_terminal_receipt_missing_after_both_detach(self):
        self.prepare()
        self.site=self.grant()
        self.assertTrue(self.step('drained')['ready'])
        self.assertTrue(self.step('applied')['armed'])
        self.assertTrue(self.step('verify')['binding_verified'])
        self.assertTrue(self.step('drained',disable=True)['ready'])
        session=self.member._dcat_binding
        b=session.branches['expert']
        actual=b.step
        def drop_last(*args,**kwargs):
            result=actual(*args,**kwargs)
            result.pop('final')
            return result
        with patch.object(b,'step',side_effect=drop_last):
            with self.assertRaisesRegex(ValueError,'COMBINED_LAST_READ'):
                self.step('applied',disable=True)
        self.assertTrue(session.isolated)
        self.assertIs(self.rig.runner.execute_model,self.rig.base)
        with self.assertRaisesRegex(ValueError,'COMBINED_NOT_BOUND'):
            self.member.dcat_service('status',dict(boots=self.boots))

    def test_no_original_activation_cannot_borrow_disable_operation(self):
        self.prepare()
        self.site=self.grant()
        self.assertTrue(self.step('drained')['ready'])
        self.assertTrue(self.step('applied')['armed'])
        self.assertTrue(self.step('verify')['binding_verified'])
        self.assertTrue(self.step('drained',disable=True)['ready'])
        session=self.member._dcat_binding
        with patch.object(session,'_activation',None):
            with self.assertRaisesRegex(ValueError,'COMBINED_ACTIVATION'):
                self.step('applied',disable=True)
        self.assertTrue(session.matches())
        # Tear down the private fixture only. The controller gets no success.
        session.step('applied',self.rig.off,cs.NAME,operation='off')
        self.assertIs(self.rig.runner.execute_model,self.rig.base)

    def test_wrong_witness_and_no_write(self):
        self.prepare()
        self.site=self.grant()
        wrong=dict(self.witnesses)
        wrong[str(self.rank)]=self.site['qsa']['witness']
        self.assertTrue(self.step('drained',witnesses=wrong)['refused'])
        self.assertTrue(self.step('no_write')['no_write_proven'])
        self.assertIsNone(self.step('verify',outcome='no_write')['binding'])
        self.assertIs(self.rig.runner.execute_model,self.rig.base)
        with patch.dict(os.environ,DCAT_DEDICATED_TASK='q4-ep-stack'):
            with self.assertRaisesRegex(ValueError,'COMBINED_MODE_DRIFT'):
                self.resolve()

    def test_default_requires_declared_deployment_and_union_permission(self):
        self.prepare(default=True)
        self.assertIn(cs.NAME, worker.scope())
        with patch.dict(os.environ, DCAT_DEDICATED_TASK='q4-combined'):
            with self.assertRaisesRegex(ValueError, 'COMBINED_MODE_DRIFT'):
                self.resolve()
        visual=worker.PATCH_NAMES[0]
        denied=self.grant(targets={visual:self.witnesses})
        self.assertIn('SERVICE_TRIAL_TARGET',denied['reason'])
        self.assertNotIn('permit',denied)
        with self.assertRaisesRegex(ValueError,'EP_CATALOGUE'):
            self.member.dcat_service('resolve',dict(names=[visual],boots=self.boots))
        self.site=self.grant()
        self.assertTrue(self.step('drained')['ready'])
        self.assertTrue(self.step('applied')['armed'])
        self.assertTrue(self.step('verify')['binding_verified'])
        self.assertTrue(self.step('drained',disable=True)['ready'])
        self.assertTrue(self.step('applied',disable=True)['idle_audit'])
        self.assertTrue(self.step('verify',disable=True)['report']['idle'])

    def test_one_boot_switches_approved_bindings_without_a_task(self):
        from dcatpfi_tools.service_combined import site
        self.prepare(default=True)
        pair = self.member._dcat_combined[0]
        choices = worker.scope()
        first = self.member.dcat_service('resolve', dict(names=list(choices),boots=self.boots))
        self.assertEqual(set(first['sites']),set(choices))
        self.assertTrue(all('permit' not in rec for rec in first['sites'].values()))
        for generation,name in enumerate((*choices,cs.NAME), 1):
            receipt = self.startup_by_name[name]
            self.assertEqual(receipt, pair.receipt(name))
            self.witnesses[str(self.rank)] = receipt['binding']
            self.grant(targets={name:self.witnesses})
            sites = self.member.dcat_service('resolve',dict(names=list(choices),boots=self.boots))['sites']
            self.assertEqual([k for k,v in sites.items() if v.get('permit')],[name])
            self.site = sites[name]
            self.rig.stamp['generation']=self.rig.off['generation']=generation
            self.rig.hold['key'][2:] = [generation,name]
            for disable in (False,True):
                for stage in ('drained','applied','verify'):
                    args = dict(name=name,site=site(name),
                                operation=('off' if disable else 'on')+str(generation))
                    result = self.step(stage,disable=disable,**args)
                    self.assertTrue(result['ok'],result.get('error'))
                session = self.member._dcat_binding
                self.assertEqual(session.generation,generation)
                if not disable:
                    self.assertIsNotNone(session.key)
                    self.assertEqual(session.key[-1],name)
                    self.rig.runner.execute_model(self.rig.schedule)
                    packet = self.member.dcat_service('status',dict(boots=self.boots))['report']
                    self.assertEqual(packet['key'],self.rig.hold['key'])
                    self.assertEqual(packet['branches']['qsa']['readers'],20)
                    self.assertEqual(packet['branches']['expert']['completed_steps'],1)
                    self.path.unlink()
                else:
                    self.assertTrue(result['idle_audit'])
                    self.assertIsNone(session.key)
                    self.assertIs(self.rig.runner.execute_model,self.rig.base)
        with self.assertRaisesRegex(ValueError,'COMPOSITE_HANDOFF'):
            session.transfer_idle(pair.session(self.startup_by_name[choices[1]]),generation)

    def test_default_and_explicit_tasks(self):
        with patch.dict(os.environ,DCAT_DEDICATED_DP='isolated-q4-2x2'):
            os.environ.pop('DCAT_DEDICATED_TASK',None)
            os.environ.pop('DCAT_SERVICE_PROFILE',None)
            self.assertEqual(worker.scope(),worker.PATCH_NAMES)
            os.environ['DCAT_SERVICE_PROFILE']='q4'
            expected = (cs.NAME, 'b3.row20.input_buffer_swap', 'b3.row11.activation_requant')
            self.assertEqual(worker.scope(), expected)
            with patch.dict(os.environ,DCAT_DEDICATED_DP='isolated-q4-2x1'):
                self.assertEqual(worker.scope(), expected)
            with patch.dict(os.environ,DCAT_DEDICATED_DP='isolated-v41-2x8',DCAT_SERVICE_PROFILE='v41'):
                self.assertEqual(worker.scope(),worker.PATCH_NAMES)
            with patch.dict(os.environ,DCAT_DEDICATED_TASK='visual'):
                self.assertEqual(worker.scope(),worker.PATCH_NAMES)
                self.assertFalse(worker.combined())
            os.environ['DCAT_DEDICATED_TASK']='q4-combined'
            self.assertTrue(worker.ep_layers())
            self.assertEqual(worker.scope(),(cs.NAME,))
            with patch.dict(os.environ,DCAT_QUANT_SAMPLE='other'):
                with self.assertRaisesRegex(ValueError,'MEASUREMENT_SCOPE'):
                    worker.scope()
            with patch.dict(os.environ,DCAT_DEDICATED_DP='isolated-v41-2x8'):
                with self.assertRaisesRegex(ValueError,'COMBINED_LAYOUT'):
                    worker.scope()
            with patch.dict(os.environ,DCAT_DEDICATED_DP='isolated-q4-2x1'):
                self.assertEqual(worker.scope(),(cs.NAME,))
