"""Regression cases for dev179 review packaging. No live service or approval."""
from copy import deepcopy
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import sys

from dcatpfi_tools.service_dedicated import STACK, scheduler_interface, verified_stack
from tools.service_validation import paired_q4
from tools.service_release import paired_kit as kit, paired_kit_check as verify
import test_paired_q4 as reference


class ModelKit(unittest.TestCase):
    def test_offline_declared_delta_is_independent_of_export(self):
        from test_declared_service import Declared,commands,service_public_names
        case=Declared()
        self.addCleanup(case.doCleanups)
        case.setUp()
        case.select(case.doc)
        rows=commands.records(set(service_public_names(model='q4')))
        history=Path(__file__).resolve().parents[2]/'docs/v1.1-20261206/entry-audit-20261207/v4-blue-20261214/service20'/'paired-binding-dev179.json'
        data=kit.loads(kit.read(history,'d741b92af613eaee24410998b75d21a1a415d70444b45fbf9df82b54fce187bf'))
        outcome=kit.declared_delta(data,rows)
        self.assertEqual((outcome['names'],len(outcome['primary_rows']),len(outcome['excluded'])),(34,29,5))
        self.assertFalse(outcome['permission'] or outcome['device_test'])
        self.assertEqual(sum(len(row['origins']) for row in outcome['entries'].values()),39)
        self.assertNotIn(21,outcome['primary_rows'])
        self.assertEqual(kit.declared_delta(data,list(reversed(rows))),outcome)
        self.assertEqual(outcome['actions'],102)
        by_row={}
        for entry in outcome['entries'].values():
            by_row.setdefault(entry['primary'],set()).add((entry['public'],entry['operation']['primitive_id'],
                             entry['operation']['semantic_version'],entry['protocol']))
        self.assertEqual({n for n,ops in by_row.items() if len(ops)==2},{7,30,31})
        self.assertEqual(len(by_row[20]),3)
        self.assertEqual(sum(map(len,by_row.values())),34)
        self.assertEqual(outcome['entries']['b3.row16.visual_compute_precision']['primary'],16)
        for mutate in (lambda v:v.pop(),lambda v:v.append(deepcopy(v[0])),
                       lambda v:v[0].update(internal='b3.row2.weight_requant'),
                       lambda v:v[0]['registry']['status'].pop(),
                       lambda v:v[0]['dcat']['enable'].append('--layers'),
                       lambda v:v[0]['operation'].update(gain=False),
                       lambda v:v[0]['operation'].update(semantic_version='999.0.0'),
                       lambda v:v[0]['operation'].update(primitive_id='borrowed'),
                       lambda v:v[0].update(alias='pfi_different'),
                       lambda v:next(r for r in v if r['public']=='vision.compute_precision').update(rows=[16]),
                       lambda v:next(r for r in v if r['public']=='quant.scale_transfer_corruption').update(public='quant.previous_token_scale'),
                       lambda v:next(r for r in v if r['public']=='quant.previous_token_scale')['operation'].update(mode='transfer'),
                       lambda v:v[0].update(recovery='RESTART_REQUIRED'),
                       lambda v:v[0].update(target_filter={'layers':'3'}),
                       lambda v:next(r for r in v if r['task']=='q4-combined').update(task='q4-ep-stack'),
                       lambda v:next(r for r in v if r['rows']==[24]).update(public='sampling.noise_bias')):
            bad=deepcopy(rows)
            mutate(bad)
            with self.assertRaisesRegex(ValueError,'DELTA_'):
                kit.declared_delta(data,bad)

    def test_current_review_scope_and_history_are_independent(self):
        import csv
        from test_declared_service import Declared,commands,service_public_names
        case=Declared()
        self.addCleanup(case.doCleanups)
        case.setUp()
        case.select(case.doc)
        rows=commands.records(set(service_public_names(model='q4')))
        service=Path(__file__).resolve().parents[2]/'docs/v1.1-20261206/entry-audit-20261207/v4-blue-20261214/service20'
        roster=kit.declared_delta(kit.loads((service/'paired-binding-dev179.json').read_bytes()),rows)
        proofs=[]
        for path in sorted(service.glob('qprod2*index.json')):
            index=kit.loads(path.read_bytes())
            if index.get('blue_device_proven') and index['window']<='qprod215v':
                proofs.append(kit.blue_evidence(roster,index,(service/(index['window']+'-review.json')).read_bytes()))
        tp1=[x['internal'] for x in rows if x['task'] not in ('q4-dp-head','q4-dp-sum')]
        names,scope,ops=kit.current_tables(service,rows,roster,proofs,tp1)
        table=list(csv.reader(scope.decode('utf-8-sig').splitlines()))
        self.assertEqual(len(table),42)
        self.assertEqual((names,scope,ops),kit.current_tables(service,list(reversed(rows)),roster,proofs,tp1))
        self.assertEqual(len(list(csv.reader(ops.decode('utf-8-sig').splitlines()))),35)
        operations=list(csv.DictReader(ops.decode('utf-8-sig').splitlines()))
        self.assertEqual({r['内部操作'] for r in operations},set(roster['entries']))
        self.assertEqual([r['全部来源行'] for r in operations if r['公开名']=='vision.compute_precision'],['16/20/32'])
        self.assertEqual([r[0] for r in table[1:] if r[-2]=='vision.compute_precision'],['20','32'])
        windows={n:kit.digest(service/(n+'-index.json'))
                 for n in ['qprod228'+suffix for suffix in ('a','t','b','c','e','f','gb','h','i','ja','ka')]}
        previous=kit.prior_r3(service,windows,rows,'0'*64)
        self.assertEqual(previous['pending'],sorted(r['public'] for r in rows if r['task']=='q4-dp-head' or r['public']=='vision.operand_quant'))
        self.assertFalse(previous['current_wheel_tested'] or previous['qualification_granted'])
        with self.assertRaisesRegex(ValueError,'KIT_PRIOR_SCOPE'):
            kit.prior_r3(service,windows,rows,previous['previous_wheel'])
        with self.assertRaisesRegex(ValueError,'KIT_PRIOR_MISSING'):
            kit.prior_r3(service,{k:v for k,v in windows.items() if k!='qprod228t'},rows,'0'*64)
        self.assertIn('操作数截尾',table[16][4])
        self.assertIn('普通 Conv3d',table[17][4])
        self.assertIn('私有残差替换',table[26][4])
        self.assertIn('首四有效键',table[28][4])
        self.assertIn('同一图像段',table[20][4])
        self.assertNotIn('前幅图像',table[20][4])
        self.assertIn('31-B',table[31][-1])
        self.assertNotIn('只核固定倍率',table[31][7])
        self.assertTrue(all(t in table[31][7] for t in ('F36','31-B','跨步','历史释放')))
        self.assertEqual(table[34][2:4],['未开放','未导出'])
        self.assertIn('加数仅按实图核对',table[34][4])
        self.assertIn('11008',table[34][4])
        self.assertIn('31-C',table[31][-1])
        self.assertIn('隔离算子已复现',table[31][-1])
        self.assertIn('无运行时注入入口',table[31][-1])
        self.assertEqual([r['公开名'] for r in operations if r['主行']=='31'],['quant.scale_transfer_corruption','quant.previous_token_scale'])
        self.assertNotIn('31-C',ops.decode('utf-8-sig'))
        bad=(service/'operator-cases.json').read_bytes().replace(b'31-C',b'31-B')
        with self.assertRaisesRegex(ValueError,'KIT_OPERATOR_CASE_ARCHIVE'):
            kit.current_tables(service,rows,roster,proofs,tp1,case_data=bad)
        self.assertIn('qprod225bfix31',table[31][6])
        self.assertEqual([r['旧版双入口窗'] for r in operations if r['公开名']=='quant.previous_token_scale'],['无该序列记录'])
        self.assertEqual(sum(r[-3]=='缺少 TP 多成员边界' for r in table[1:]),5)
        self.assertEqual(sum(r[2]=='静态可导出' for r in table),29)
        self.assertEqual([int(r[0]) for r in table if r[2]=='联合只读'],[2,21])
        self.assertEqual(sum(r[2]=='未开放' for r in table),10)
        self.assertEqual(len(names),34)
        self.assertEqual(names[:4],['quant.saturation','norm.output_gain','projection.input_buffer_swap',
                                   'quant.activation_requant'])
        self.assertEqual(names[-3:],['vision.image_previous','vision.operand_quant','comm.allreduce_quant.entry'])
        self.assertEqual(names.count('quant.previous_token_scale'),1)
        with self.assertRaisesRegex(ValueError,'KIT_LAYOUT'):
            kit.current_tables(service,rows,roster,proofs,tp1[:-1])
        with self.assertRaisesRegex(ValueError,'KIT_HISTORICAL_SCOPE'):
            kit.current_tables(service,rows,roster,proofs[:-1],tp1)
        with self.assertRaisesRegex(ValueError,'KIT_HISTORY_OVERLAP'):
            kit.current_tables(service,rows,roster,proofs+proofs[:1],tp1)

    def test_template_preserves_legacy_budget_and_has_two_reviewed_profiles(self):
        from tools.service_release.paired_prepare import launch_template
        argv=['vllm',*paired_q4.arguments('@MODEL@',19789)]
        argv[argv.index('--port')+1]='@PORT@'
        old=dict(argv=argv)
        new=dict(old,batch_limits=[4096,8192])
        for limit in new['batch_limits']:
            self.assertEqual(launch_template(new,'/model',19741,limit),
                             ['vllm',*paired_q4.arguments('/model',19741,max_batched_tokens=limit)])
        for profile,limit in ((old,8192),(new,8192.0),(new,4097),(dict(new,batch_limits=[8192]),8192)):
            with self.assertRaisesRegex(ValueError,'BATCH_PROFILE'):
                launch_template(profile,'/model',19741,limit)
        with self.assertRaisesRegex(ValueError,'ARGUMENT_TEMPLATE'):
            launch_template(dict(new,argv=argv+['--max-num-batched-tokens','99']),'/model',19741,4096)

    def test_blue_evidence_never_joins_across_instances_or_counts_partial_entries(self):
        from hashlib import sha256
        spec=dict(primary=9,protocol='q4-combined',public='quant.saturation',
                  recovery='ONLINE_CHECK_REQUIRED')
        roster=dict(schema='model.1.review-delta.1',permission=False,
                    qualification_granted=False,entries={'internal':spec})
        blue=dict(api_count=1,archive='archive',boots=['a','b'],hardware='A2',
                  image='image',inputs='inputs',model='model',tp=[[0],[1]],scope='scope',
                  release=dict(completed=2,exit=0,removed=True),run='one')
        identity=dict(wheel='wheel',installed='install',software_commit='commit',
                      qualification_granted=False,yellow_elf=False)
        sides=[dict(generation=g,operation=[str(g)+'on',str(g)+'off'],variant='internal',
                    public=spec['public'],program=prog,changed=[False],restored_equal=[False],
                    continued=True,states_restored=True,qualification_granted=False)
               for g,prog in enumerate(('dcat','dcatpfi-registry'),1)]
        manifest=dict(source='external',profile='q4',digest='d',effective='d')
        raw=dict(**deepcopy(blue),**identity,cycles=sides,model_release=deepcopy(manifest))
        entries=[dict(generation=c['generation'],operation=c['operation'][:],entry=c['program'],
                      actual_reads=True,variant=c['variant'],public=c['public'],audited=True,
                      continued=True,clean_verified=True,changed=0,comparisons=1,restored_equal=0)
                 for c in sides]
        idx=dict(**identity,blue=blue,manifest=manifest,blue_device_proven=True,guard_stops=0,
                 field_device=False,persistent_write=False,published=False,cycles=entries,
                 window='trial',client='client')
        def check(i,r):
            b=kit.compact(r)
            return kit.blue_evidence(roster,dict(i,replay_sha256=sha256(b).hexdigest()),b)
        self.assertEqual(check(idx,raw)['primary'],[9])
        for mutation in (
                lambda i,r:r.update(wheel='another'),
                lambda i,r:r.update(run='other'),
                lambda i,r:r['boots'].reverse(),
                lambda i,r:r['model_release'].update(effective='different'),
                lambda i,r:i['cycles'][0].update(clean_verified=False),
                lambda i,r:r['cycles'][0].update(states_restored=False),
                lambda i,r:r['cycles'][1].update(operation=r['cycles'][0]['operation']),
                lambda i,r:i['cycles'][1].update(restored_equal=1),
                lambda i,r:r['cycles'][1].update(variant='unknown'),
                lambda i,r:i.update(qualification_granted=True)):
            i,r=deepcopy(idx),deepcopy(raw)
            mutation(i,r)
            with self.assertRaisesRegex(ValueError,'BLUE_'):
                check(i,r)
        raw['cycles'].pop()
        idx['cycles'].pop()
        blue['release']['completed']=raw['release']['completed']=1
        with self.assertRaisesRegex(ValueError,'BLUE_ENTRIES'):
            check(idx,raw)

    def test_pin_release_and_restart_in_new_directory_only(self):
        import hashlib
        from tools.service_release import paired_prepare as prepare
        with tempfile.TemporaryDirectory() as tmp:
            parent=Path(tmp)
            root=parent/('3'*32)
            data=b'{"revision": 2}'
            identity=dict(model_sha256=hashlib.sha256(data).hexdigest(),installed='a'*64)
            args=['vllm',*paired_q4.arguments('/private/model with spaces',19789)]
            with self.assertRaisesRegex(ValueError,'RELEASE_DRIFT'):
                prepare.materialize(parent,identity,root,data+b' ',args,'ascend')
            self.assertFalse(root.exists())
            prepare.materialize(parent,identity,root,data,args,'ascend')
            self.assertEqual((root/'q4.model.json').read_bytes(),data)
            self.assertEqual(json.loads((root/'serve-argv.json').read_bytes()),args)
            env=(root/'session.env').read_text()
            self.assertNotIn('DCAT_HEAD_DELIVERY_SAMPLE',env)
            with self.assertRaisesRegex(ValueError,'HEAD_DELIVERY_SCHEMA'):
                prepare.materialize(parent,dict(identity,head_delivery_sample='bad'),parent/'bad',data,args,'ascend')
            prepare.materialize(parent,dict(identity,head_delivery_sample='first_selected_v1'),
                                parent/'sampled',data,args,'ascend')
            self.assertIn('export DCAT_HEAD_DELIVERY_SAMPLE=1',(parent/'sampled'/'session.env').read_text())
            self.assertIn("unset DCAT_DEDICATED_TASK",env)
            self.assertNotIn("export DCAT_DEDICATED_TASK",env)
            self.assertIn(identity['model_sha256'],env)
            self.assertFalse((root/'permit.json').exists())
            self.assertIn("'/private/model with spaces'",env)
            with self.assertRaises(FileExistsError):
                prepare.materialize(parent,identity,root,data,args,'ascend')

    def test_framework_plugins_only(self):
        from tools.service_release import paired_prepare as prepare
        entry=SimpleNamespace(group='vllm.platform_plugins',name='ascend',module='vllm_ascend.plugin')
        old=SimpleNamespace(group='vllm.general_plugins',name='dcatpfi_service',module='dcatpfi_tools.service_native')
        dist=SimpleNamespace(entry_points=[entry,old])
        with patch.dict(prepare.os.environ,{},clear=True),patch.object(
                prepare.metadata,'distributions',return_value=[dist]):
            self.assertEqual(prepare.plugins(),'ascend')
            prepare.os.environ['VLLM_PLUGINS']='ascend,dcatpfi_service'
            with self.assertRaisesRegex(ValueError,'UNREVIEWED_PLUGIN'):
                prepare.plugins()


class NativeControl(unittest.TestCase):
    class Core:
        def collective_rpc(self, method, timeout, args, kwargs): pass
        def pause_generation(self, mode, clear_cache): pass
        def reset_prefix_cache(self, reset_running_requests, reset_connector): pass
        def reset_encoder_cache(self): pass
        def is_scheduler_paused(self): pass
        def is_running(self): pass
        def has_work(self): pass
        def resume_scheduler(self): pass

    async def call_utility_all_async(self, method, *args):
        self.fail('startup sent an RPC')

    def test_protocol_without_invocation(self):
        self.assertEqual(scheduler_interface(self.Core, self), 'q4.wait-all.1')
        with self.assertRaisesRegex(ValueError,'ALL_ENGINE_RPC'):
            scheduler_interface(self.Core, object())
        async def intercept(method,timeout=None,*args):
            self.fail('startup sent an RPC')
        for wrong in (intercept,lambda *args: []):
            with self.assertRaisesRegex(ValueError,'ALL_ENGINE_RPC_ARGUMENTS'):
                scheduler_interface(self.Core,SimpleNamespace(call_utility_all_async=wrong))
        for name, replacement, code in (
                ('pause_generation',lambda self, clear_cache, mode: None,'SCHEDULER_ARGUMENTS'),
                ('reset_encoder_cache',None,'SCHEDULER_INTERFACE'),
                ('reset_prefix_cache',lambda self: True,'SCHEDULER_INTERFACE'),
                ('resume_scheduler',lambda self, owner: None,'SCHEDULER_INTERFACE'),
                ('collective_rpc',lambda self, *args: None,'SCHEDULER_ARGUMENTS')):
            with self.subTest(name=name), patch.object(self.Core, name, replacement), \
                    self.assertRaisesRegex(ValueError,code+'_'+name):
                scheduler_interface(self.Core, self)

    def test_source_drift_and_unknown_do_not_disable_control(self):
        from dcatpfi_tools import service_native
        with tempfile.TemporaryDirectory() as work, patch.dict(sys.modules, {
                'vllm':SimpleNamespace(__file__=str(Path(work)/'__init__.py')),
                'vllm.v1.engine.core':SimpleNamespace(EngineCoreProc=self.Core)}), \
                patch.object(service_native, '_registered', None), \
                patch('dcatpfi_tools.service_dedicated.v41', return_value=False):
            path='v1/engine/core.py'
            self.assertIsNone(verified_stack()[path])
            core=Path(work)/path
            core.parent.mkdir(parents=True)
            core.write_bytes(b'pass')
            before=verified_stack()
            core.write_bytes(b'pass  # equivalent')
            self.assertNotEqual(before[path],verified_stack()[path])
            with patch.object(self.Core,'dcat_service_boundary',create=True), \
                    self.assertRaisesRegex(ValueError,'ENGINE_PATCH'):
                verified_stack()


class Preflight(reference.Deployment):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.view = self.apis[0]
        self.view['scheduler_sources'] = dict(STACK)
        self.params = dict(run=self.run_id, installed='b'*64, expected=self.expected, records=[
            dict(internal='projection', task='example', public='example.public')])

    def test_archive_roster(self):
        result = verify.census(self.view, 'example', **self.params)
        self.assertNotEqual(result['ep'], result['members'])
        self.assertEqual(result['tp'][0] + result['tp'][1], result['members'])
        self.assertEqual(len(result['dp']), 4)
        self.assertFalse(result['live_identity_checked'] or result['consumption_proven'])
        self.assertFalse(any(r['has_witness'] for r in result['candidates']['example.public']))

    def test_source_fingerprints_are_advisory(self):
        for sources in ({}, None, dict(STACK, **{'v1/engine/core.py':'a'*64})):
            view = deepcopy(self.view)
            view['scheduler_sources'] = sources
            with self.subTest(sources=sources):
                result = verify.census(view, 'example', **self.params)
                self.assertIn('v1/engine/core.py', result['scheduler_unverified'])
                self.assertIsNone(result['scheduler_protocol'])
                self.assertFalse(result['live_identity_checked'] or result['recovery_proven'])
                self.assertEqual(len(result['members']), 4)

    def test_package_version_is_per_worker_evidence(self):
        view=deepcopy(self.view)
        peer=view['identity'][-1]
        peer['versions']=dict(peer['versions'],vllm='reviewed+local')
        result=verify.census(view,'example',**self.params)
        self.assertEqual(result['versions_by_rank'][str(peer['rank'])],peer['versions'])
        self.assertFalse(result['live_identity_checked'] or result['recovery_proven'])

    def test_malformed_scheduler_evidence(self):
        for bad in (False, [], {'v1/engine/core.py':True}):
            with self.assertRaisesRegex(ValueError,'SCHEDULER_SOURCE_RECORD'):
                verify.census(dict(self.view,scheduler_sources=bad),'example',**self.params)

    def test_startup_drift(self):
        for key in ('task','member','missing','order','fake_tp4','new_boot','api','software',
                    'second_engine','wrong_dp','speculative','run','capacity','ingress'):
            view = deepcopy(self.view)
            members = view['identity']
            if key == 'task':
                view['sites'][-1]['sites'] = {}
            elif key == 'member':
                members[-1] = deepcopy(members[1])
            elif key == 'missing':
                view['status'].pop()
            elif key == 'order':
                members[2]['replica']['tp'].reverse()
            elif key == 'fake_tp4':
                view['tp_groups'] = {'0':view['members']}
            elif key == 'new_boot':
                members[2]['boot'] = 'replaced'
            elif key == 'api':
                view['frontend']['api_count'] = 2
            elif key == 'software':
                members[3]['software']['sha256'] = '0'*64
            elif key == 'second_engine':
                view['sites'][-1]['ok'] = False
            elif key == 'wrong_dp':
                members[-1]['replica']['dp'].reverse()
            elif key == 'speculative':
                members[-1]['runtime']['speculative'] = True
            elif key == 'run':
                view['frontend']['run'] = '0'*32
            elif key == 'capacity':
                members[2]['runtime']['capacity'] = 8
            else:
                view['dedicated_ingress']['outer_to_inner'].reverse()
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify.census(view, 'example', **self.params)

    def test_original_arguments(self):
        args = ['vllm', *paired_q4.arguments('/model', 19789)]
        base = dict(argv=args, config=self.expected)
        accepted = ['vllm', *paired_q4.arguments('/staged/q4', 23720)]
        self.assertEqual(verify.expected_config(accepted, base)['port'], 23720)
        for key, val in (('--port','8181'),('--port','8182'),('--port','0'),('--max-num-seqs','8'),
                         ('--data-parallel-size','1'),('--api-server-count','2'),('--middleware','changed')):
            wrong = args.copy()
            wrong[wrong.index(key)+1] = val
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify.expected_config(wrong, base)
        with self.assertRaises(ValueError):
            verify.expected_config(args+['--port','8181'], base)


    def test_parameter_equivalence(self):
        argv = ['vllm', *paired_q4.arguments('/model', 19789)]
        base = dict(argv=argv, config=self.expected)
        original = deepcopy(base)
        for case in ('order', 'fraction', 'space', 'keys', 'equals', 'combined'):
            args = argv.copy()
            if case in ('order','combined'):
                a, b = args.index('--data-parallel-size'), args.index('--tensor-parallel-size')
                args[a:a+2],args[b:b+2] = args[b:b+2],args[a:a+2]
            if case in ('fraction','combined'):
                args[args.index('0.90')] = '0.9'
            if case in ('space','keys','combined'):
                pos = args.index('--additional-config')+1
                opts = json.loads(args[pos])
                args[pos] = json.dumps(dict(reversed(list(opts.items()))) if case != 'space' else opts,indent=2)
            if case == 'equals':
                pos = args.index('--max-num-seqs')
                args[pos:pos+2] = ['--max-num-seqs=32']
            with self.subTest(case=case):
                self.assertEqual(verify.expected_config(args,base),self.expected)
                self.assertEqual(original,base)

    def test_changed_or_unreviewed(self):
        argv = ['vllm', *paired_q4.arguments('/model',19789)]
        base = dict(argv=argv, config=self.expected)
        def update(key,value):
            args=argv.copy()
            args[args.index(key)+1]=value
            return args
        other = json.loads(argv[argv.index('--additional-config')+1])
        reverse=argv.copy()
        reverse[-1],reverse[-3]=reverse[-3],reverse[-1]
        tests = [
            (reverse,'CHANGED_MIDDLEWARE'),
            (argv+['--data-parallel-size','2'],'DUPLICATE_OPTION'),
            (argv+['--config','unapproved.yaml'],'UNREVIEWED_OPTION'),
            (argv+['--trust-remote-code'],'DUPLICATE_OPTION'),
            (update('--additional-config','{"x":true,"x":true}'),'DUPLICATE_FIELD'),
            (update('--additional-config',json.dumps(dict(other,enable_shared_expert_dp=1))),'CHANGED_ADDITIONAL_CONFIG'),
            (update('--additional-config',json.dumps(dict(other,other=True))),'UNREVIEWED_ADDITIONAL_CONFIG'),
            (update('--tensor-parallel-size','4'),'CHANGED_TENSOR_PARALLEL_SIZE'),
            (update('--gpu-memory-utilization','0.91'),'CHANGED_GPU_MEMORY_UTILIZATION'),
            (update('--host','0.0.0.0'),'CHANGED_HOST'),
            ([a for a in argv if a!='--enable-prefix-caching'],'INCOMPLETE_REFERENCE')]
        for test,reason in tests:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError,reason):
                verify.expected_config(test,base)

    def test_native_parser_required(self):
        from unittest.mock import patch
        from tools.service_validation import paired_accept
        argv = ['vllm', *paired_q4.arguments('/model', 19789)]
        base = dict(argv=argv, config=self.expected)
        with patch.object(paired_accept,'launch',return_value=(self.entry,self.cfg)) as parser:
            self.assertEqual(verify.native_config(argv,base),self.expected)
            parser.assert_called_once_with(argv)
        with patch.object(paired_accept,'launch',side_effect=ModuleNotFoundError):
            with self.assertRaisesRegex(ValueError,'TARGET_STACK_REQUIRED'):
                verify.native_config(argv,base)
        with patch.object(paired_accept,'launch',side_effect=SystemExit(2)):
            with self.assertRaisesRegex(ValueError,'NATIVE_PARSE_REJECTED'):
                verify.native_config(argv,base)
        self.cfg.max_num_seqs=8
        with patch.object(paired_accept,'launch',return_value=(self.entry,self.cfg)):
            with self.assertRaisesRegex(ValueError,'PAIRED_CONFIG'):
                verify.native_config(argv,base)


class Contract(unittest.TestCase):
    def test_duplicate_field_and_nonfinite(self):
        for raw in ('{"x":0,"x":1}', '{"x":{"slot":1,"slot":2}}', '{"k":NaN}'):
            with self.assertRaises(ValueError):
                verify.loads(raw)

    def test_capture_options_are_confined_to_their_own_acceptance_tasks(self):
        rows=[dict(target_filter={},recovery='ONLINE')]
        for task in ('q4-dp-queries','q4-ep-stack','q4-ep-routes','q4-ep-resident-codes',
                     'q4-ep-resident-scales','q4-dp-text'):
            env=kit.environment(task,rows)
            self.assertEqual(env.get('DCAT_QSA_AXIS'),'acceptance' if task=='q4-dp-queries' else None)
            self.assertEqual(env.get('DCAT_EP_DETAIL'),'acceptance' if task.startswith('q4-ep-') else None)
            for k in ('DCAT_EP_DETAIL','DCAT_QSA_AXIS'):
                for value in ('other','acceptance'):
                    if env.get(k)==value:
                        continue
                    bad=dict(tasks={task:dict(environment=dict(env,**{k:value}))})
                    with self.subTest(task=task,key=k,value=value), self.assertRaisesRegex(ValueError,'DIRTY_TASK'):
                        verify.check_export(None,bad,task,{})

    def test_command_identity(self):
        record = dict(task='a', public='scale', alias='pfi_scale', internal='scope',
                      target_filter=dict(layers='3'), rows=[21], operation=dict(gain=64),
                      dcat={'enable':['dcat','inject','scale','--layers','3']},
                      registry={'enable':['dcatpfi-registry','enable','m1','--layers','3']},
                      recovery='BOUNDED_SNAPSHOT')
        claim = dict(record, field_authority=None, actual_84=None)
        verify.check_row('a', record, claim)
        for key, other in [('operation',{'gain':64.0}), ('target_filter',{}), ('alias','scale'),
                           ('target_filter',{'layers':'3,7'}), ('recovery','RESTART_REQUIRED'),
                           ('task','ep'), ('field_authority',True), ('actual_84',True),
                           ('registry',{}), ('dcat',{}), ('rows',[20])]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify.check_row('a', record, dict(claim, **{key:other}))

    def test_bounds(self):
        model = dict(unit='checkpoint_weight_key', roles={'experts':dict(weights=30720)})
        d = dict(ex=dict(default='all_applicable_positions', local_rule='explicit',
                         candidate_families=['experts']))
        q = dict(families=['experts'],family_keys=30720, excluded_keys=0, selected_keys=30720,
                 boundary_keys=20480,opaque_down_projection_keys=10240, actual_84=None,
                 installation=None, live_authority=None)
        row = dict(internal='ex',projection=q)
        self.assertEqual(kit.coverage(row,d,model)['default_keys'],30720)
        for key, value in [('family_keys',0),('boundary_keys',30720),('live_authority',True)]:
            with self.assertRaises(ValueError):
                kit.coverage(dict(row,projection=dict(q,**{key:value})),d,model)

    def test_reader_and_path(self):
        model = dict(sha256='h')
        base = 'language_model.model.layers.3.self_attn.'
        paths = [base+'qkv_proj',base+'indexer.index_qk_proj']
        route = dict(layer=3, qkv=paths[0], index=paths[1], branch='direct_apply', hot=False)
        detail = dict(reader_routes=[route],dispatch=dict(manifest='h',selection='s'),dispatch_sha256='d')
        row = dict(declared_binding=[detail],targets=[paths],reader_contract='npu_quant_matmul')
        item = dict(projection=dict(families=['qkv','qsa_index'],selected_layers=[3]))
        self.assertEqual(kit.historical_binding(item,row,model)[0]['paths'],2)
        for failure in ('extra','repeat','swap','reader','branch'):
            fake = deepcopy(row)
            if failure == 'extra':
                fake['targets'][0].append(base+'unbound')
            elif failure == 'repeat':
                fake['targets'][0][1] = paths[0]
            elif failure == 'swap':
                fake['declared_binding'][0]['reader_routes'][0]['index'] = paths[0]
            elif failure == 'reader':
                fake['reader_contract'] = 'grouped'
            else:
                fake['declared_binding'][0]['reader_routes'][0]['hot'] = True
            with self.subTest(failure=failure), self.assertRaises(ValueError):
                kit.historical_binding(item,fake,model)

    def test_inventory(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for name in ('q4-validation.pyz','w.whl'):
                (root/name).write_bytes(name.encode())
            (root/'index.json').write_bytes(kit.compact(dict(scope='offline_review_only',
                wheel_name='w.whl', wheel=verify.digest(root/'w.whl'), authorization=None,
                qualification_granted=False, field_elf_proven=False,client=verify.digest(root/'q4-validation.pyz'))))
            sums = ''.join(verify.digest(p)+'  '+p.name+'\n' for p in root.iterdir())
            (root/'SHA256SUMS').write_text(sums, encoding='utf-8')
            verify.inventory(root)
            extra = root/'extra'
            extra.write_bytes(b'')
            with self.assertRaises(ValueError):
                verify.inventory(root)
            extra.unlink()
            (root/'w.whl').write_bytes(b'changed')
            with self.assertRaises(ValueError):
                verify.inventory(root)
