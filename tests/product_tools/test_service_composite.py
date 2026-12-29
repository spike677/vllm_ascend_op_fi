"""General plan resolution, lifecycle order, and installed command scopes."""
import os
from unittest import TestCase
from unittest.mock import patch

from fault_injection.b3.service_composite import BranchSpec, CompositePlan, CompositeSession
from dcatpfi_tools import service_paired_commands
from dcatpfi_tools.b3_public_names import service_export_names


class Binding:
    def __init__(self, label, calls, fail):
        self.label, self.calls, self.fail = label, calls, fail
        self.generation, self.key = 0, None

    def step(self, stage, stamp, name):
        self.calls.append((stage, self.label))
        if stage == 'applied' and stamp['action']=='enable':
            self.key = (stamp['service'],stamp['owner'],stamp['generation'],name)
            if self.fail:
                raise ValueError('partial')
        elif stage in ('rolled_back','applied'):
            self.key = None
        return self.audit()

    def owns_target(self, runner):
        return runner is self.calls

    def audit(self):
        return dict(idle=self.key is None)

    snapshot = audit

    def matches(self):
        return self.key is not None


class Policy:
    method = 'test'

    def check_entry(self, session):
        assert all(not b.key for b in session.branches.values())

    def installed(self, session, key, operation):
        assert all(b.key == key for b in session.branches.values())

    def live(self, session):
        return all(b.matches() for b in session.branches.values())

    def audit(self, session, results):
        return dict(restored=all(x['idle'] for x in results.values()), branches=results)

    finish = audit


class Plans(TestCase):
    identity = dict(replica=dict(run='instance'), rank=7, boot='boot')
    stamp = dict(service='instance',owner='tester',generation=1,action='enable')

    def make(self, count, fail=None):
        calls=[]
        specs=[BranchSpec(str(i), Binding(i,calls,i==fail), (i,), (str(i),)) for i in range(count)]
        extra=BranchSpec('0',specs[0].binding,(0,),('other',))
        plan=CompositePlan.resolve('example',self.identity,[*specs,extra],Policy())
        self.assertEqual(plan.branches[0].readers, ('0','other'))
        return CompositeSession(plan,calls)

    def test_third_profile_aliases_share_a_single_transaction(self):
        # This synthetic declaration has no installable model registration.
        from copy import deepcopy
        from types import SimpleNamespace as NS
        import json
        from test_projection_manifest import release
        from fault_injection.b3 import service_combined_scope as scope
        from fault_injection.b3.service_projection_plan import branch_axes
        from fault_injection.b3.environment import fingerprint
        _,base=release()
        profile='synthetic'
        name=next(c['name'] for c in base['contracts'] if c['mode']=='saturation')
        groups=[dict(adapter=k,roles=roles,formats=['fixture'])
                for k,roles in [('stem',['east','west']),('middle',['hidden']),('exit',['head'])]]
        families=[dict(role=role,layers=[layer],format='fixture',readers=[reader])
                  for role,layer,reader in [('east',0,'reader1'),('west',0,'reader2'),
                                            ('hidden',1,'reader3'),('head',2,'reader4')]]
        model=dict(model=profile,geometry=dict(num_hidden_layers=3),families=families,binding_groups=groups)
        doc=json.loads(json.dumps(dict(base,models={profile:model})))
        axes=branch_axes(doc['models'][profile])
        # Two logical inputs share the same already bound physical hook.
        paths={('east',0):'layers.0.shared', ('west',0):'layers.0.shared',
               ('hidden',1):'layers.1.mid', ('head',2):'layers.2.out'}
        modules={p:object() for p in paths.values()}
        cache=NS(declaration=model,profile=profile,prefix='layers',binding_groups=groups,
                 logical=paths,revoked=False,
                 pins={k:NS(role=k[0],layer=k[1],path=p,split=None,methods=(modules[p],))
                       for k,p in paths.items()},
                 aliases={k:{x for x,y in paths.items() if y==p} for k,p in paths.items()})
        owners=NS(members=(7,2),boots=('boot','other'),service='instance')
        sites=[]
        for rank,boot in zip(owners.members,owners.boots,strict=True):
            row=dict(name=name,rank=rank,boot=boot,prefix='layers',binding=fingerprint([boot,model]))
            for key,targets in axes.items():
                row[key]=dict(ticket=fingerprint([row['binding'],targets]))
            sites.append(row)
        def compile_service(rows):
            with patch.object(scope,'installed',return_value=(fingerprint(doc),doc)):
                return scope.service_plan(name,owners,rows,profile=profile)
        service=compile_service(sites)
        self.assertEqual(service.roles,('stem','middle','exit'))
        sessions=[]
        for row in sites:
            calls=[]
            adapters={k:Binding(k,calls,False) for k in axes}
            specs=scope.physical_branches(cache,dict(reversed(list(adapters.items()))))
            self.assertEqual(tuple(s.label for s in specs),service.roles)
            with self.assertRaisesRegex(ValueError,'COMBINED_ADAPTERS'):
                scope.physical_branches(cache,dict(adapters,exit=adapters['middle']))
            with patch.dict(cache.aliases,{('east',0):{('east',0)}}):
                with self.assertRaisesRegex(ValueError,'COMBINED_SHARED_OR_FUSED_STORAGE'):
                    scope.physical_branches(cache,adapters)
            with patch.object(cache.pins['west',0],'methods',(object(),)):
                with self.assertRaisesRegex(ValueError,'COMBINED_SHARED_OR_FUSED_STORAGE'):
                    scope.physical_branches(cache,adapters)
            with patch.object(cache,'revoked',True), self.assertRaisesRegex(ValueError,'COMBINED_GENERATION'):
                scope.physical_branches(cache,adapters)
            policy=Policy()
            policy.roles,policy.method=service.roles,service.policy
            identity=dict(self.identity,rank=row['rank'],boot=row['boot'])
            plan=CompositePlan.resolve(name,identity,specs,policy)
            self.assertEqual(plan.branches[0].writers,(('dispatch','layers.0.shared'),))
            self.assertEqual(plan.branches[0].readers,(('east',0,'reader1'),('west',0,'reader2')))
            sessions.append(CompositeSession(plan,calls))
        for action in ('enable','disable'):
            for stage in ('drained','applied'):
                for obj in sessions:
                    obj.step(stage,dict(self.stamp,action=action),name,operation=action)
            if action=='enable':
                reports=json.loads(json.dumps([s.status() for s in sessions]))
                replay=compile_service(json.loads(json.dumps(sites)))
                self.assertEqual(replay,service)
                replay.check(reports,'CPU_REPLAY')
                reports[0]['branches'].pop('middle')
                with self.assertRaisesRegex(ValueError,'CPU_REPLAY'):
                    replay.check(reports,'CPU_REPLAY')
        for obj in sessions:
            self.assertTrue(obj.audit()['restored'])
            self.assertEqual([k for stage,k in obj.runner if stage=='applied'],
                             [*service.roles,*reversed(service.roles)])
        wrong=deepcopy(sites)
        wrong[0]['exit'],wrong[1]['exit']=wrong[1]['exit'],wrong[0]['exit']
        self.assertNotEqual(compile_service(wrong),service)
        with self.assertRaisesRegex(ValueError,'GROUP_ADAPTERS'):
            branch_axes(dict(model,binding_groups=[groups[0],groups[0]]))

    def test_one_or_many_one_order(self):
        for n in (1,3,5):
            obj=self.make(n)
            for action in ('enable','disable'):
                stamp=dict(self.stamp,action=action)
                for stage in ('drained','applied'):
                    obj.step(stage,stamp,'example',operation=action)
                if action=='enable':
                    self.assertEqual(len(obj.status()['branches']),n)
            seq=list(range(n))
            self.assertEqual([x for phase,x in obj.runner if phase=='applied'],seq+seq[::-1])
            self.assertTrue(obj.audit()['restored'])

    def test_compensate_every_prepared_adapter_once(self):
        obj=self.make(3,fail=1)
        obj.step('drained',self.stamp,'example',operation='test')
        with self.assertRaisesRegex(ValueError,'partial'):
            obj.step('applied',self.stamp,'example',operation='test')
        self.assertTrue(obj.step('rolled_back',self.stamp,'example',operation='test')['restored'])
        self.assertEqual([x for phase,x in obj.runner if phase=='rolled_back'],[2,1,0])

    def test_overlapping_owners(self):
        aa=BranchSpec('a',object(),(1,2),('a',))
        for other in (BranchSpec('b',object(),(2,),('b',)),BranchSpec('a',object(),(1,2),('a',))):
            with self.assertRaisesRegex(ValueError,'COMPOSITE_ALIAS'):
                CompositePlan.resolve('test',self.identity,[aa,other],Policy())

    def test_default_dcat_and_cfe_without_fixture_selector(self):
        with patch.dict(os.environ,dict(DCAT_SERVICE_PROFILE='q4', DCAT_DEDICATED_DP='isolated-q4-2x2'),clear=True):
            rows=service_paired_commands.records(service_export_names())
            os.environ['DCAT_DEDICATED_TASK']='q4-combined'
            fixture, = service_paired_commands.records(service_export_names())
            self.assertEqual(fixture['public'],'quant.saturation')
            self.assertEqual([row for row in rows if row['public']==fixture['public']], [fixture])
            self.assertEqual({r['public'] for r in rows},
                {'quant.saturation', 'quant.activation_requant', 'projection.input_buffer_swap'})
            for row in rows:
                self.assertEqual(row['target_filter'],{})
                self.assertEqual(row['recovery'],'ONLINE_CHECK_REQUIRED')
                for channel in ('dcat','registry'):
                    self.assertFalse(any(arg.startswith(('--layers','--module-glob'))
                                for argv in row[channel].values() for arg in argv))
