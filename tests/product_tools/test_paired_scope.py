"""Logical coverage, actual grants and negative pairs. No real service is used."""
from copy import deepcopy
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from dcatpfi_tools.service_replicas import merge_views
from fault_injection.b3 import service_quant_roles as roles
from tools.service_validation import paired_scope as audit, paired_images, paired_commands
from test_paired_commands import bound, environment
import test_dedicated_qsa_tp as replica


def record(task,mode):
    with patch.dict(os.environ,environment(task),clear=True):
        row,=[r for r in bound(task) if r['operation']['mode']==mode]
    return row


class Installed:
    def read(self,name):
        import fault_injection
        return (Path(fault_injection.__file__).parent.parent/name).read_bytes()


class StaticScope(unittest.TestCase):
    def setUp(self):
        self.mapping=audit.model_map(Installed())

    def scope(self,row):
        return audit.projection(roles.semantics(row['internal']),row,self.mapping)

    def test_joint_contract_keeps_both_logical_roles_and_the_reader(self):
        import json
        raw=Installed().read(audit.TARGET_PATH)
        group,=[g for g in json.loads(raw)['models']['q4']['binding_groups'] if 'joint' in g]
        self.assertEqual(group['roles'],['qkv','qsa_index'])
        self.assertEqual(group['joint'],dict(modes=['saturation','requant'],
                         operator='triton_split_qkv_indexer_qk_rmsnorm_mrope_with_gate_out',
                         reader='joint_qkv_indexer.1'))
        self.assertIn(self.mapping['sha256'],(audit.JOINT_DIGEST,audit.PREVIOUS_SCALE_DIGEST,audit.AUGUST_DIGEST,audit.TILING_DIGEST,
                            audit.NATIVE_PROJECTION_DIGEST))
        with patch.object(Installed,'read',return_value=raw.replace(b'joint_qkv_indexer.1',b'other')):
            with self.assertRaisesRegex(ValueError,'REVIEW_PREBOUND_MAP'):
                audit.model_map(Installed())

    def test_weight_and_scale_ranges(self):
        self.assertEqual(self.mapping['keys'],30760)
        weight=record('q4-dp-persistent','weight')
        self.assertEqual(self.scope(weight)['selected_keys'],4)
        chosen=dict(weight,target_filter=dict(weight['target_filter'],layers='3,11,19,27,39'))
        result=self.scope(chosen)
        self.assertEqual((result['excluded_keys'],result['selected_keys']),(20,20))
        self.assertEqual(result['excluded_layers'],[7,15,23,31,35])
        self.assertEqual(self.scope(record('q4-dp-persistent','weight_scale'))['selected_keys'],40)
        for layers in ('03','3,3','7,3','0','3,40'):
            with self.assertRaisesRegex(ValueError,'SELECTED_LAYERS'):
                self.scope(dict(weight,target_filter=dict(weight['target_filter'],layers=layers)))
        with self.assertRaisesRegex(ValueError,'PACKING_DOMAIN'):
            self.scope(dict(weight,task='q4-ep-resident-codes',target_filter={
                'module_glob':'*.mlp.experts.routed_experts'}))

    def test_opaque_operands_do_not_count_as_producers(self):
        for mode in ('shared_int8','saturation','floor_fixed','requant','requant_scale','transfer','previous'):
            linear=self.scope(record('q4-dp-queries',mode))
            expert=self.scope(record('q4-ep-stack',mode))
            self.assertEqual(linear['boundary_keys'],40)
            hidden=mode not in ('transfer','previous')
            self.assertEqual(expert['opaque_down_projection_keys'],10240 if hidden else 0)
            self.assertEqual(expert['boundaries'],['w13'] if hidden else ['w13','w2'])
            self.assertIsNone(expert['live_authority'])
            self.assertIsNone(linear['actual_84'])
        for task,mode in (('q4-ep-resident-codes','weight'),('q4-ep-resident-scales','weight_scale')):
            self.assertEqual(self.scope(record(task,mode))['boundary_keys'],30720)

    def test_observation_requires_reader_and_two_entries(self):
        row=record('q4-ep-stack','shared_int8')
        plan=self.scope(row)
        ref={'archive':'a','wheel':'w'}
        cycle=dict(variant=row['internal'],public=row['public'],version=row['operation']['semantic_version'],
                   admitted_roles=['w13'],paths=['m.layers.%d.mlp.experts'%i for i in range(40)],
                   hits=[1,1],readers=[2,2],changed=[False],change_on_all_paths=True,states_restored=True,
                   restored_equal=[True],generation=1,all_experts_observed=False,qualification_granted=False,
                   source_tokens=[1,0],remote_to_idle=3,stack_cross_engine=3,
                   waves=[dict(hits=[0,0],readers=[1,1]),dict(hits=[1,1],readers=[1,1])])
        doc=dict(ref,scope=row['target_filter'],cycles=[dict(cycle,program=program)
                 for program in ('dcat','dcatpfi-registry')],qualification_granted=False)
        self.assertFalse(audit.observed(doc,ref,row,plan)['dcat']['all_experts_observed'])
        self.assertEqual(audit.observed(doc,ref,row,plan)['dcat']['hit_waves'],[1])
        with self.assertRaisesRegex(ValueError,'WAVE_INCREMENTS'):
            audit.observed(dict(doc,cycles=[doc['cycles'][0],
                  dict(cycle,program='dcatpfi-registry',readers=[3,3])]),ref,row,plan)
        for bad in (dict(cycle,admitted_roles=['w13','w2']),dict(cycle,paths=cycle['paths'][:-1])):
            with self.assertRaisesRegex(ValueError,'OBSERVED_EXPERT_PATHS'):
                audit.observed(dict(doc,cycles=[doc['cycles'][0],
                               dict(bad,program='dcatpfi-registry')]),ref,row,plan)
        with self.assertRaisesRegex(ValueError,'DUAL_OBSERVATION'):
            audit.observed(dict(doc,cycles=doc['cycles'][:1]),ref,row,plan)


class BindingIdentity(unittest.IsolatedAsyncioTestCase):
    async def test_one_export_for_two_entries_and_one_permission(self):
        replay=replica.FourWorkers.replay
        seen=[]
        async def inspect(fixture,shown,apis,control,sim,opened,grant,layers,criteria,idle):
            name=opened['active_key']['name']
            task=os.environ['DCAT_DEDICATED_TASK']
            records=bound(task)
            row,=[r for r in records if r['internal']==name]
            literal=paired_commands.commands.render(records)
            parsed=paired_commands.actions(literal,records)
            view=apis[0]
            owners=control.owners
            wire=Path(os.environ['DCAT_SERVICE_TRIAL_FILE']).read_bytes()
            def bind(item=row,v=view):
                return paired_images.bind(v,merge_views(apis),owners,item,grant,wire=wire)
            binding=bind()
            self.assertEqual(binding.ticket,shown['sites'][name]['target'])
            self.assertEqual(len(owners.boots),4)
            self.assertEqual(binding.layers,layers)
            for program,expected in (('dcat',row['dcat']),('dcatpfi-registry',parsed[row['public']])):
                _,commands=binding.commands(program)
                self.assertEqual([commands[k] for k in ('open','query','clean')],
                                 [expected[k] for k in ('enable','status','disable')])
            for bad in (dict(row,task='q4-ep-resident-codes'),dict(row,recovery='RESTART_REQUIRED'),
                        dict(row,target_filter=dict(criteria,module_glob='*')),
                        dict(row,target_filter=dict(criteria,layers='3,7'))):
                with self.assertRaises(ValueError):
                    bind(bad)
            # A different actual reader in the second engine, same permit and layer.
            wrong=deepcopy(view)
            site=wrong['sites'][-1]['sites'][name]
            site['dispatch']['readers'][0]['index']=site['dispatch']['readers'][0]['qkv']
            with self.assertRaises(ValueError):
                bind(v=wrong)
            seen.append(task)
            await replay(fixture,shown,apis,control,sim,opened,grant,layers,criteria,idle)
        with patch.object(replica.FourWorkers,'replay',inspect):
            for weight in (True,False):
                await replica.FourWorkers().run_cycle(weight,commands=True,idle=not weight)
        self.assertEqual(seen,['q4-dp-persistent','q4-dp-scales'])

class CommandEvidence(unittest.TestCase):
    def test_five_layer_pair_does_not_expand(self):
        import asyncio
        from dcatpfi_tools import service_dedicated as dedicated, service_socket
        import test_paired_commands as cli
        rig=cli.Commands('test_all_actions')
        self.addCleanup(rig.doCleanups)
        rig.setUp()
        task='q4-dp-persistent'
        env=environment(task)
        env['DCAT_DP_WEIGHT_LAYERS']='3,11,19,27,39'
        seen=[]
        async def stop(ctl,action,payload):
            self.assertEqual(action,'enable')
            seen.append(payload['target_filter'])
            return dict(exit_code=4,code='STOP_BEFORE_ADMISSION',state_unchanged=True)
        def request(action,payload):
            return asyncio.run(ctl.command(action,payload))
        with patch.dict(os.environ,env),patch.object(dedicated.Controller,'command',stop),patch.object(
                service_socket,'call',request):
            ctl=cli.point(rig.view)
            rows=bound(task)
            signed=paired_commands.actions(cli.commands.render(rows),rows)
            for row in rows:
                for actions in (row['dcat'],signed[row['public']]):
                    args=actions['enable']
                    self.assertEqual(cli.call(args)['code'],'STOP_BEFORE_ADMISSION')
                    self.assertEqual(seen[-1],row['target_filter'])
                    count=len(seen)
                    for layers in ('3','3,7,11,19,27,39'):
                        bad=args[:3]+['--module-glob','*.self_attn.*','--layers',layers]
                        self.assertEqual(cli.call(bad)['exit_code'],4)
                    self.assertEqual(cli.call(args[:3])['exit_code'],4)
                    self.assertEqual(len(seen),count)
            self.assertEqual(len(seen),4)

    def test_same_public_scale_requires_the_declared_task(self):
        import test_paired_commands as cli
        scopes=('q4-dp-scales','q4-dp-persistent','q4-ep-resident-scales')
        commands=[record(task,'weight_scale') for task in scopes]
        self.assertEqual(len({r['alias'] for r in commands}),1)
        self.assertEqual(commands[0]['dcat'],commands[1]['dcat'])
        self.assertNotEqual(commands[1]['recovery'],commands[2]['recovery'])
        self.assertNotEqual(commands[0]['registry'],commands[2]['registry'])
        rig=cli.Commands('test_all_actions')
        self.addCleanup(rig.doCleanups)
        rig.setUp()
        with patch.dict(os.environ,environment(scopes[0])):
            dest=rig.root/'one-task'
            result,_=cli.invoke(['dcatpfi-registry','export-cfe','--paired-field','--output',str(dest)])
            self.assertEqual(result,0)
            self.assertTrue(paired_commands.read(dest,installed='b'*64,records=[commands[0]]))
            for wrong in commands[1:]:
                with self.assertRaisesRegex(ValueError,'FIELD_CFE_IDENTITY'):
                    paired_commands.read(dest,installed='b'*64,records=[wrong])
